"""Falcon fast-weight memory (Zhang et al., arXiv:2608.27763v1) for BlaGPT, T45.

Per KV head the layer keeps a state S [d_x, d_v] and reads after writing,
o_t = S_t^T q_t. With lam_t = lam_bar_t * ||x_t||^2,
eta_t = beta_t / (||x_t||^2 + lam_t + eps) and gamma_t = 1 - eta_t * lam_t:

    regression:    S_t = gamma_t S_{t-1} + eta_t x_t (v_t - S_{t-1}^T x_t)^T   (Eq. 3.3)
    inner product: S_t = gamma_t S_{t-1} + eta_t x_t v_t^T                     (Eq. 4.7)

The write feature is x_t = k_{t-1} (shifted) or x_t = k_t (unshifted). Position
0 of a stream has no write and no decay in every variant, so the two forms
differ only in the key that pairs with v_t.

Both rules give S_t = decay_t * S_in + sum_{i<=t} decay_{t,i} x_i w_i^T inside a
chunk, with w_i = eta_i v_i (inner product) or eta_i times the residual. The
residuals solve one unit-lower-triangular system per chunk:

    w_i + eta_i sum_{j<i} decay_{i-1,j} (x_i . x_j) w_j = eta_i (v_i - decay_{i-1} S_in^T x_i)

All decay factors are exponentials of non-positive chunk-local log sums, so no
value grows when the decay is strong. The chunks run in parallel; only the
d_x x d_v boundary state goes from chunk to chunk.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from attentions import Attention

# name -> (shifted write key, regression write)
FALCON_VARIANTS = {
    "delta_unshifted": (False, True),
    "falcon1": (True, True),
    "inner_unshifted": (False, False),
    "falcon1a": (True, False),
}


def falcon_causal_conv(x, conv, history=None, real=None):
    """Depthwise causal convolution, with an exact three-token cache for generation.

    x: [B, T, C]. history: (last raw projections [B, 3, C], valid count [B]).
    Padding is removed before convolution, so it creates no local context.
    The batch loop runs only with a cache; training uses one grouped convolution.
    """
    B, T, C = x.shape
    if history is None:
        return F.silu(conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2)), None
    previous, previous_count = history
    if real is None:
        real = torch.ones(B, T, dtype=torch.bool, device=x.device)
    out = torch.zeros_like(x)
    new_previous = torch.zeros_like(previous)
    new_count = torch.zeros_like(previous_count)
    for b in range(B):
        before = int(previous_count[b].item())
        full = torch.cat([previous[b, :before], x[b, real[b]]], dim=0)
        if full.shape[0]:
            y = F.silu(conv(full.T[None])[:, :, :full.shape[0]][0].T)
            out[b, real[b]] = y[before:]
            keep = min(3, full.shape[0])
            new_previous[b, 3 - keep:] = full[-keep:]
            new_count[b] = keep
    return out, (new_previous, new_count)


def falcon_scan(q, k, v, beta, lam_bar, *, shift, regression, chunk_size, state=None, real=None,
                eps=1e-6, eps_gamma=1e-4):
    """Chunk-parallel forward of one Falcon layer.

    q: [B, H_q, T, d_x]; k: [B, H, T, d_x]; v: [B, H, T, d_v]; beta, lam_bar: [B, H, T].
    H_q is a multiple of H (grouped queries share the state of their KV head).
    state: None for a fresh stream, else (S [B, H, d_x, d_v], last real key
    [B, H, d_x], seen [B] bool) from the previous call. real: [B, T] bool,
    False marks padding (no write, no decay, key not used).

    Returns (out [B, H_q, T, d_v], new state). Math runs in fp32 (fp64 for
    fp64 inputs) with autocast off.
    """
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=q.device.type, enabled=False):
        q, k, v, beta, lam_bar = (t.to(dtype) for t in (q, k, v, beta, lam_bar))
        B, H, T, d = k.shape
        H_q, d_v = q.shape[1], v.shape[-1]
        group = H_q // H
        if state is None:
            S = k.new_zeros(B, H, d, d_v)
            k_prev = k.new_zeros(B, H, d)
            seen = torch.zeros(B, dtype=torch.bool, device=k.device)
        else:
            S, k_prev, seen = state
            S, k_prev = S.to(dtype), k_prev.to(dtype)
        if real is None:
            real = torch.ones(B, T, dtype=torch.bool, device=k.device)

        # Write at t only for a real token that has an earlier real token.
        earlier = real.long().cumsum(1) - real.long()
        write = real & (seen[:, None] | (earlier > 0))

        # Index into [k_prev, k_0, ..., k_{T-1}] of the last real key before t.
        position = torch.arange(1, T + 1, device=k.device)
        real_index = torch.where(real, position, 0)
        keys = torch.cat([k_prev[:, :, None], k], dim=2)
        if shift:
            previous = torch.cat([real_index.new_zeros(B, 1), real_index[:, :-1]], dim=1).cummax(1).values
            x = keys.gather(2, previous[:, None, :, None].expand(B, H, T, d))
        else:
            x = k
        x = x * write[:, None, :, None]

        energy = (x * x).sum(-1)
        lam = lam_bar * energy
        eta = torch.where(write[:, None] & (energy > 0), beta / (energy + lam + eps), 0.0)
        log_gamma = torch.log1p(-(eta * lam).clamp(max=1 - eps_gamma))

        chunk = min(chunk_size, T)
        pad = -T % chunk
        M = (T + pad) // chunk

        def split(t):  # [B, H, T, n] -> [B, H, M, chunk, n]
            return F.pad(t, (0, 0, 0, pad)).reshape(B, H, M, chunk, t.shape[-1])

        xc, vc = split(x), split(v)
        eta_c = split(eta[..., None])[..., 0]
        lg = split(log_gamma[..., None])[..., 0]
        u = lg.cumsum(-1)  # chunk-local log decay, u_{-1} = 0
        decay = (u[..., :, None] - u[..., None, :]).clamp(max=0).exp().tril()  # [.., t, i]
        chunk_decay = u[..., -1].exp()  # [B, H, M]
        end_decay = (u[..., -1:] - u).exp()  # [B, H, M, chunk]

        if regression:
            u_before = u - lg
            # Only the strict lower triangle of this matrix is used (unit diagonal).
            lower = (u_before[..., :, None] - u[..., None, :]).clamp(max=0).exp() * (xc @ xc.mT)
            lower = eta_c[..., None] * lower
            rhs = eta_c[..., None] * torch.cat([vc, u_before.exp()[..., None] * xc], dim=-1)
            solved = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
            w_free, w_state = solved[..., :d_v], solved[..., d_v:]  # w = w_free - w_state @ S_in
            x_end = (xc * end_decay[..., None]).mT
            eye = torch.eye(d, dtype=dtype, device=k.device)
            transition = chunk_decay[..., None, None] * eye - x_end @ w_state
            inject = x_end @ w_free
        else:
            w = eta_c[..., None] * vc
            inject = (xc * end_decay[..., None]).mT @ w

        boundary = []
        for m in range(M):  # one step per chunk, not per token
            boundary.append(S)
            carried = transition[:, :, m] @ S if regression else chunk_decay[:, :, m, None, None] * S
            S = carried + inject[:, :, m]
        S_in = torch.stack(boundary, dim=2)  # [B, H, M, d_x, d_v]
        if regression:
            w = w_free - w_state @ S_in

        qc = F.pad(q, (0, 0, 0, pad)).reshape(B, H, group, M, chunk, d)
        history = (qc @ S_in[:, :, None]) * u.exp()[:, :, None, :, :, None]
        intra = ((qc @ xc[:, :, None].mT) * decay[:, :, None]) @ w[:, :, None]
        out = (history + intra).reshape(B, H_q, T + pad, d_v)[:, :, :T]

        last = real_index.amax(1)
        k_last = keys.gather(2, last[:, None, None, None].expand(B, H, 1, d))[:, :, 0]
        return out, (S, k_last, seen | real.any(1))


class FalconAttention(Attention):
    """Recurrent replacement for softmax attention with the same q/kv/c projections.

    Q and K get the QK RMSNorm of the base layer. There is no rotary embedding.
    A depthwise causal convolution (kernel 4) and SiLU follow each Q/K/V projection.
    beta in (0, 2) and lam_bar in (0, 1) come from the layer input, one pair per KV head.
    """

    def __init__(self, config):
        if not config.rmsnorm_before_qk:
            raise ValueError("Falcon attention needs rmsnorm_before_qk=True (QK RMSNorm)")
        unsupported = [name for name in ("rove", "hisa", "use_softpick", "use_soft_logit_capping",
                                         "use_hybrid_norm", "use_goat_sink_prior") if getattr(config, name, False)]
        if unsupported or config.dropout:
            raise ValueError(f"Falcon attention does not support: {unsupported or 'dropout'}")
        if config.falcon_chunk_size < 1:
            raise ValueError("falcon_chunk_size must be >= 1")
        if not 2 < config.falcon_horizon_min <= config.falcon_horizon_max:
            raise ValueError("need 2 < falcon_horizon_min <= falcon_horizon_max")
        super().__init__(config)
        self.shift, self.regression = FALCON_VARIANTS[config.attention]
        self.chunk_size = int(config.falcon_chunk_size)
        self.checkpoint = bool(config.falcon_checkpoint)
        self.horizon = (float(config.falcon_horizon_min), float(config.falcon_horizon_max))

    def set_layers(self, config):
        super().set_layers(config)
        self.gate_proj = nn.Linear(config.n_embd, 2 * config.n_kv_head)  # [beta logits, lam_bar logits]
        kv_width = config.n_kv_head * self.head_dim
        self.q_conv = nn.Conv1d(config.n_embd, config.n_embd, 4, padding=3, groups=config.n_embd)
        self.k_conv = nn.Conv1d(kv_width, kv_width, 4, padding=3, groups=kv_width)
        self.v_conv = nn.Conv1d(kv_width, kv_width, 4, padding=3, groups=kv_width)

    @torch.no_grad()
    def reset_falcon_parameters(self):
        """beta = 1 and a memory horizon (1 + lam_bar) / lam_bar log-spaced over the KV heads."""
        nn.init.zeros_(self.gate_proj.weight)
        low, high = (math.log(h) for h in self.horizon)
        step = (high - low) / max(self.n_kv_head - 1, 1)
        horizons = [math.exp(low + step * i) for i in range(self.n_kv_head)]
        lam_logits = [math.log(1 / (h - 2)) for h in horizons]  # sigmoid = 1 / (h - 1)
        bias = self.gate_proj.bias
        bias.copy_(torch.tensor([0.0] * self.n_kv_head + lam_logits, device=bias.device))

    def forward(self, x, q=None, mask=None, x_k=None, x_v=None, kv_cache=None, layer_idx=None, step_ctx=None):
        if any(arg is not None for arg in (q, mask, x_k, x_v)):
            raise ValueError("Falcon attention supports self-attention only")
    def _convolve_and_scan(self, raw_q, raw_k, raw_v, beta, lam_bar, *,
                           state=None, real=None, history=None, shift, regression, chunk_size):
        B, T, C = raw_q.shape
        q, q_history = falcon_causal_conv(raw_q, self.q_conv, history=history[0] if history else None, real=real)
        k, k_history = falcon_causal_conv(raw_k, self.k_conv, history=history[1] if history else None, real=real)
        v, v_history = falcon_causal_conv(raw_v, self.v_conv, history=history[2] if history else None, real=real)
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_kv_head, self.head_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim)
        q, k = self._apply_norm(q, k)
        q, k, v = (part.transpose(1, 2) for part in (q, k, v))
        y, recurrent_state = falcon_scan(
            q, k, v, beta, lam_bar, state=state, real=real,
            shift=shift, regression=regression, chunk_size=chunk_size,
        )
        return y, recurrent_state, (q_history, k_history, v_history)

    def forward(self, x, q=None, mask=None, x_k=None, x_v=None, kv_cache=None, layer_idx=None, step_ctx=None):
        if any(arg is not None for arg in (q, mask, x_k, x_v)):
            raise ValueError("Falcon attention supports self-attention only")
        B, T, C = x.size()
        raw_q = self._project_query(x, B, T).flatten(2)
        raw_k, raw_v = (part.flatten(2) for part in self._project_kv(x, B, T))
        gates = self.gate_proj(x).float().transpose(1, 2)
        beta = 2 * torch.sigmoid(gates[:, : self.n_kv_head])
        lam_bar = torch.sigmoid(gates[:, self.n_kv_head :])

        state = real = history = None
        if kv_cache is not None:
            cached = kv_cache.falcon_states.get(layer_idx)
            state = cached[:3] if cached is not None else None
            history = cached[3] if cached is not None else None
            real = step_ctx.step_mask
            if history is None:
                count = torch.zeros(B, dtype=torch.long, device=x.device)
                width = self.n_kv_head * self.head_dim
                history = tuple(
                    (torch.zeros(B, 3, size, dtype=x.dtype, device=x.device), count)
                    for size in (C, width, width)
                )
        options = dict(
            state=state, real=real, history=history,
            shift=self.shift, regression=self.regression, chunk_size=self.chunk_size,
        )
        if self.checkpoint and kv_cache is None and torch.is_grad_enabled():
            # Keep only the raw projections for backward; recompute convolutions and scan there.
            y, recurrent_state, _ = checkpoint(
                self._convolve_and_scan, raw_q, raw_k, raw_v, beta, lam_bar,
                use_reentrant=False, **options
            )
        else:
            y, recurrent_state, conv_history = self._convolve_and_scan(
                raw_q, raw_k, raw_v, beta, lam_bar, **options
            )
            if kv_cache is not None:
                kv_cache.falcon_states[layer_idx] = (*recurrent_state, conv_history)
        return self._project_output(y.to(raw_v.dtype), B, T, C)
