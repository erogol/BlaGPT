import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import functional as F

from modules.pattention import Pattention

try:
    from flash_attn import flash_attn_func
except ImportError:
    print("FlashAttention not available")
    flash_attn_func = None

try:
    from apex.normalization import FusedRMSNorm as RMSNorm
except ModuleNotFoundError:
    from norms import RMSNorm


#
# Attention Modules
#


def softpick(x, dim=-1, eps=1e-8):
    # from https://github.com/zaydzuhri/softpick-attention
    x_m = torch.max(x, dim=dim, keepdim=True).values
    x_m_e_m = torch.exp(-x_m)
    x_e_1 = torch.exp(x - x_m) - x_m_e_m
    r_x_e_1 = F.relu(x_e_1)
    a_x_e_1 = torch.where(x.isfinite(), torch.abs(x_e_1), 0)
    return r_x_e_1 / (
        torch.sum(a_x_e_1, dim=dim, keepdim=True) + eps
    )  # epsilon is only useful if all inputs are EXACTLY 0. we might not even need it


def soft_cap(x, cap):
    return x.div_(cap).tanh_().mul_(cap)


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4  # multihead attention
    with torch.autocast(device_type=x.device.type, enabled=False):
        d = x.shape[3] // 2
        x1 = x[..., :d].float()
        x2 = x[..., d:].float()
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3).type_as(x)


def apply_simplified_rotary_emb(x, cos, sin):
    """Apply simplified RoPE: concat(x[:d/2]·cos, x[:d/2]·sin)

    Takes first half of input dimensions, applies element-wise multiplication
    with cos and sin, then concatenates to produce full head_dim output.

    Note: Only first half of x receives positional encoding. This is by design.
    """
    assert x.ndim == 4  # multihead attention
    # Use same autocast context as standard RoPE for fair comparison
    with torch.autocast(device_type=x.device.type, enabled=False):
        d = x.shape[3] // 2
        x_half = x[..., :d].float()  # Take first half
        x_cos = x_half * cos
        x_sin = x_half * sin
    return torch.cat([x_cos, x_sin], dim=-1).type_as(x)


class Rotary(torch.nn.Module):
    def __init__(self, dim, base=10000, seq_len=1024):
        super().__init__()
        self.inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos", freqs.cos().float(), persistent=False)
        self.register_buffer("sin", freqs.sin().float(), persistent=False)

    def forward(self, x, position_ids=None):
        if position_ids is None:
            return self.cos[None, : x.size(-3), None, :], self.sin[
                None, : x.size(-3), None, :
            ]
        return self.cos[position_ids][:, :, None, :], self.sin[position_ids][:, :, None, :]


def hisa_thresholds(base, head_dim, angle_deg):
    """F110 HiSA (arXiv 2611.26363) integer windows L_l = ceil(Phi / theta_l), theta_l = base^(-2l/d)
    (float64), so for an integer distance D: D < L_l <=> D * theta_l < Phi. int32 [d/2]."""
    l = torch.arange(head_dim // 2, dtype=torch.float64)
    theta = float(base) ** (-2.0 * l / head_dim)
    if not math.isfinite(angle_deg):
        return torch.full(theta.shape, 1 << 30, dtype=torch.int32)
    return torch.ceil(math.radians(angle_deg) / theta).clamp(max=1 << 30).to(torch.int32)


def hisa_rho(T, base, head_dim=64, angle_deg=90.0):
    """Kept fraction of the causal dot product (paper eq. 5)."""
    L = hisa_thresholds(base, head_dim, angle_deg).double().clamp(max=T)
    kept = (L * T - L * (L - 1) / 2).sum()  # sum_{D<L} (T - D)
    return float(kept / (head_dim // 2) / (T * (T + 1) / 2))


def hisa_reference(q, k, v, L, sink=None):
    """Readable HiSA (eq. 3) on rotated q, k [B, H, T, d] (half-split pairs l, l + d/2), v [B, H, T, d].
    sink: optional per-head logit added at key 0 (GOAT). Returns softmax(s) v."""
    B, H, T, d = q.shape
    P = d // 2
    D = torch.arange(T, device=q.device)
    D = D[:, None] - D[None, :]
    s = torch.zeros(B, H, T, T, device=q.device, dtype=torch.float32)
    for l in range(P):
        idx = [l, l + P]
        part = q[..., idx].float() @ k[..., idx].float().transpose(-2, -1)
        s = s + part * ((D >= 0) & (D < int(L[l]))).to(s.dtype)
    s = s / math.sqrt(d)
    if sink is not None:
        s[:, :, :, 0] = s[:, :, :, 0] + sink.float()[None, :, None]
    keep = (D >= 0) & (D < int(L.max()))
    s = s.masked_fill(~keep, float("-inf"))
    return (torch.softmax(s, dim=-1) @ v.float()).to(v.dtype)


def hisa_attention(q, k, v, L, Lmax, sink=None):
    """HiSA attention: exact-rule Triton kernel on CUDA (head_dim 64), reference otherwise.
    L: int32 thresholds [d/2] (on q's device), Lmax = max(L) as a Python int (the reach).
    The GOAT sink logit u on key 0 is applied as a correction of the kernel's output:
    with p0 = exp(s_i0 - lse_i), o' = (o + (e^u - 1) p0 v0) / (1 + (e^u - 1) p0)."""
    if not q.is_cuda:
        return hisa_reference(q, k, v, L, sink)
    from kernels.hisa_triton import hisa_triton_exact

    o, lse2 = hisa_triton_exact(q, k, v, L)
    if sink is None:
        return o
    T, d = q.size(2), q.size(-1)
    P = d // 2
    i = torch.arange(T, device=q.device)
    pm = (i[:, None] < L[None, :]).float()  # [T, P] pairs kept at distance i to key 0
    qf, k0 = q.float(), k[:, :, :1, :].float()
    prod = qf * k0  # [B, H, T, d]
    s0 = ((prod[..., :P] + prod[..., P:]) * pm).sum(-1) / math.sqrt(d)  # [B, H, T]
    live = i < Lmax  # key 0 still in reach (always true when T <= Lmax)
    lse = torch.where(live, lse2 * math.log(2.0), s0)  # finite exponent on dead rows (no inf * 0 grads)
    p0 = torch.where(live, torch.exp(s0 - lse), torch.zeros_like(s0))
    a = (torch.exp(sink.float())[None, :, None] - 1.0) * p0
    y = (o.float() + a[..., None] * v[:, :, :1, :].float()) / (1.0 + a[..., None])
    return y.to(o.dtype)


def hisa_attention_cached(
    q,
    k,
    v,
    L,
    Lmax,
    pos_q,
    pos_k,
    sink=None,
    key_padding_mask=None,
    sink_indices=None,
):
    """Exact HiSA attention supporting KV cache (T_q <= T_k), RoPE offsets, GOAT sink, and left-padding."""
    B, H, T_q, d = q.shape
    T_k = k.size(2)
    # Fast path: unpadded prefill on CUDA uses the existing Triton kernel
    if (
        q.is_cuda
        and key_padding_mask is None
        and sink_indices is None
        and T_q == T_k
        and T_q > 1
        and int(pos_q[0, 0].item()) == 0
    ):
        return hisa_attention(q, k, v, L, Lmax, sink=sink)

    P = d // 2
    # Distance matrix D: [B_pos, T_q, T_k]
    D = pos_q[:, :, None] - pos_k[:, None, :]

    if T_q == 1:
        # Fast vectorized single-token decode: O(T_k * d) with zero Python loop over P
        q1 = q[..., :P].float()  # [B, H, 1, P]
        q2 = q[..., P:].float()
        k1 = k[..., :P].float()  # [B, H, T_k, P]
        k2 = k[..., P:].float()
        prod = q1 * k1 + q2 * k2  # [B, H, T_k, P]
        D_1 = D[:, 0, :]  # [B_pos, T_k]
        pair_mask = (D_1[..., None] >= 0) & (D_1[..., None] < L)  # [B_pos, T_k, P]
        s = (prod * pair_mask[:, None, :, :].to(prod.dtype)).sum(dim=-1) / math.sqrt(d)
        s = s.unsqueeze(2)  # [B, H, 1, T_k]
    else:
        # Multi-token prefill / chunked decode:
        # Group all low-frequency pairs whose threshold exceeds max_D into one matmul,
        # and loop only over the high-frequency pairs with active distance cutoffs.
        s = torch.zeros(B, H, T_q, T_k, device=q.device, dtype=torch.float32)
        max_d = int(D.max().item()) if D.numel() > 0 else 0
        causal_mask = (D >= 0).unsqueeze(1)  # [B_pos, 1, T_q, T_k]
        qf = q.float()
        kf = k.float()
        L_cpu = L.tolist()
        full_pairs = [l for l, lim in enumerate(L_cpu) if lim > max_d]
        if full_pairs:
            idx_full = full_pairs + [l + P for l in full_pairs]
            part_full = qf[..., idx_full] @ kf[..., idx_full].transpose(-2, -1)
            s = s + part_full * causal_mask.to(s.dtype)
        for l, lim in enumerate(L_cpu):
            if lim <= max_d:
                idx = [l, l + P]
                part = qf[..., idx] @ kf[..., idx].transpose(-2, -1)
                pair_keep = ((D >= 0) & (D < lim)).unsqueeze(1)
                s = s + part * pair_keep.to(s.dtype)
        s = s / math.sqrt(d)

    if sink is not None:
        if sink_indices is None:
            s[:, :, :, 0] = s[:, :, :, 0] + sink.float()[None, :, None]
        else:
            b_idx = torch.arange(B, device=s.device)
            s[b_idx, :, :, sink_indices] = (
                s[b_idx, :, :, sink_indices] + sink.float()[None, :, None]
            )

    keep = ((D >= 0) & (D < Lmax)).unsqueeze(1)  # [B_pos, 1, T_q, T_k]
    if key_padding_mask is not None:
        keep = keep & key_padding_mask[:, None, None, :]

    all_masked = ~keep.any(dim=-1, keepdim=True)
    s = s.masked_fill(~keep, float("-inf"))
    s = torch.where(all_masked, torch.zeros_like(s), s)
    attn = torch.softmax(s, dim=-1)
    attn = attn * (~all_masked).to(attn.dtype)
    return (attn @ v.float()).to(v.dtype)


class SimplifiedRotary(torch.nn.Module):
    """Simplified RoPE using concatenation instead of 2D rotations.

    Instead of rotating dimension pairs, this applies element-wise cos/sin
    multiplication and concatenates: q' = concat(q·cos(θ), q·sin(θ))

    Args:
        dim: Half of head_dim (since concat doubles the dimension)
        base: Frequency base (default 10000)
        seq_len: Maximum sequence length for precomputation
    """
    def __init__(self, dim, base=10000, seq_len=1024):
        super().__init__()
        # No longer need even dimension check since we use all dims

        # FIXED: Creates dim frequencies (one per dimension, no stepping)
        # This matches the apply_simplified_rotary_emb expectation
        self.inv_freq = 1.0 / (base ** (torch.arange(0, dim).float() / dim))
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)

        # Register buffers (non-persistent, same as standard RoPE)
        self.register_buffer("cos", freqs.cos().float(), persistent=False)
        self.register_buffer("sin", freqs.sin().float(), persistent=False)

    def forward(self, x, position_ids=None):
        # Slice to sequence length (same indexing as standard Rotary)
        if position_ids is None:
            return self.cos[None, : x.size(-3), None, :], self.sin[None, : x.size(-3), None, :]
        return self.cos[position_ids][:, :, None, :], self.sin[position_ids][:, :, None, :]


#
# GRAPE-A query-gated additive position bias
# "Group Representational Position Encoding" (Zhang, Chen, Liu, Qin, Yuan,
# Xu, Gu & Yao, 2025, arXiv:2512.07805). Additive GRAPE, query-gated special
# case (reference: model-architectures/GRAPE, llama-mha-grape-a-querygated.py):
#   b_h(i, j) = -(i - j) * softplus(omega_h) * slope_h * softplus(v_h^T q_i / sqrt(D))
# Replaces RoPE entirely (no rotation applied when enabled). Exact instance of
# a unipotent GL action, so attention logits depend only on the relative
# offset; the query gate makes the decay rate content-adaptive (FoX-like).
#


def _softplus_inverse(y: float) -> float:
    # inverse of softplus for y > 0: x = log(exp(y) - 1)
    return math.log(math.expm1(y))


def _get_alibi_slopes(n_heads: int):
    """Head-wise geometric slopes as in ALiBi (Press et al., 2022)."""

    def get_slopes_power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * (start**i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return get_slopes_power_of_2(n_heads)
    closest_power_of_2 = 2 ** math.floor(math.log2(n_heads))
    slopes = get_slopes_power_of_2(closest_power_of_2)
    extra = _get_alibi_slopes(2 * closest_power_of_2)
    slopes += extra[0::2][: n_heads - closest_power_of_2]
    return slopes


class GrapeQueryGatedBias(nn.Module):
    """Query-gated Additive GRAPE bias, shaped (B, H, T_q, T).

    Expects q in (B, H, T, D) layout (post `_prepare_qkv`). Distance and
    causal masks are precomputed at `block_size` for torch.compile safety.
    """

    def __init__(
        self,
        n_heads: int,
        head_dim: int,
        block_size: int,
        *,
        omega_init: float = 1.0,
        v_init_std: float | None = None,
        v_l2_norm: bool = True,
        v_l2_eps: float = 1e-6,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.v_l2_norm = bool(v_l2_norm)
        self.v_l2_eps = float(v_l2_eps)

        slopes = torch.tensor(_get_alibi_slopes(n_heads), dtype=torch.float32).view(
            1, n_heads, 1, 1
        )
        self.register_buffer("slopes", slopes, persistent=False)

        arange = torch.arange(block_size)
        dist = (arange.view(-1, 1) - arange.view(1, -1)).clamp_min(0).float()
        self.register_buffer("dist", dist.view(1, 1, block_size, block_size), persistent=False)

        self.omega = nn.Parameter(torch.empty(n_heads, dtype=torch.float32))
        self.v = nn.Parameter(torch.empty(n_heads, head_dim, dtype=torch.float32))

        omega_init = max(float(omega_init), 1e-8)
        with torch.no_grad():
            # omega parameterized via softplus so omega_h >= 0 (monotonic penalty)
            self.omega.fill_(_softplus_inverse(omega_init))
            if v_init_std is None:
                v_init_std = 1.0 / math.sqrt(head_dim)
            self.v.normal_(mean=0.0, std=float(v_init_std))

    def forward(self, q):
        # q: (B, H, T_q, D); returns float32 bias (B, H, T_q, T_q)
        B, H, T, D = q.shape
        dist = self.dist[:, :, :T, :T]  # (1, 1, T, T)
        omega = F.softplus(self.omega).view(1, H, 1, 1) * self.slopes  # (1, H, 1, 1)

        v = self.v
        if self.v_l2_norm:
            v = v / v.norm(dim=-1, keepdim=True).clamp_min(self.v_l2_eps)

        # gate[b, h, t] = softplus(v_h^T q_{b,h,t,:} / sqrt(D)) >= 0
        gate_logits = (q.float() * v.view(1, H, 1, D)).sum(dim=-1) / math.sqrt(D)
        gate = F.softplus(gate_logits)  # (B, H, T)

        return -dist * omega * gate.unsqueeze(-1)  # (B, H, T, T)


#
# Base Attention Module
#


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head  # New parameter for number of key-value heads
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.soft_cap = 50.0 if config.use_soft_logit_capping else 0.0
        self.use_softpick = getattr(config, "use_softpick", False)
        self.causal = True

        # RMSNorm before q and k projections
        if config.rmsnorm_before_qk:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        # HybridNorm: also normalize V (arXiv:2503.04598 Eq.7)
        if getattr(config, "use_hybrid_norm", False):
            self.v_norm = RMSNorm(self.head_dim)

        # Rotary embeddings
        if config.pos_encoding == "rotary":
            # Get rope_variant with backward compatibility
            rope_variant = getattr(config, 'rope_variant', 'standard')

            max_seq_len = max(1024, int(getattr(config, 'block_size', 1024)))
            if rope_variant == 'standard':
                self.rotary = Rotary(self.head_dim, base=config.rope_theta, seq_len=max_seq_len)
                self.apply_rope_fn = apply_rotary_emb
            elif rope_variant == 'simplified':
                # SimplifiedRotary takes head_dim/2 (will be doubled by concat)
                self.rotary = SimplifiedRotary(self.head_dim // 2, base=config.rope_theta, seq_len=max_seq_len)
                self.apply_rope_fn = apply_simplified_rotary_emb
            else:
                raise ValueError(f"Unknown rope_variant: {rope_variant}")

        elif config.pos_encoding == "relative":
            self.rel_pos_emb = nn.Parameter(
                torch.zeros(2 * config.block_size - 1, self.head_dim)
            )
            nn.init.normal_(self.rel_pos_emb, std=0.02)
        elif config.pos_encoding == "grape_a_qgate":
            # GRAPE-A query-gated additive bias (arXiv:2512.07805); replaces RoPE
            self.grape_bias = GrapeQueryGatedBias(
                self.n_head,
                self.head_dim,
                config.block_size,
                omega_init=getattr(config, "grape_omega_init", 1.0),
                v_init_std=getattr(config, "grape_v_init_std", None),
                v_l2_norm=getattr(config, "grape_v_l2_norm", True),
            )
        elif config.pos_encoding == "none" or config.pos_encoding is None:
            pass
        else:
            raise ValueError(f"Unknown positional encoding: {config.pos_encoding}")

        # RoVE (rotary value embeddings, arXiv:2606.11275): rotates each
        # value by its own source-position rotation before aggregation, and
        # applies the inverse query-position rotation to the attention
        # output before the output projection. Off by default; off gives the
        # exact prior behavior. Uses its own Rotary module so it also works
        # with pos_encoding="grape_a_qgate" (hybrid: GRAPE keeps the QK
        # attention bias, RoVE adds a rotated OV pathway on top).
        self.rove = bool(getattr(config, "rove", False))
        if self.rove:
            if config.pos_encoding == "rotary":
                if getattr(config, "rope_variant", "standard") != "standard":
                    raise ValueError(
                        "rove=True requires rope_variant='standard' (RoVE needs "
                        "an invertible 2D rotation); got "
                        f"{getattr(config, 'rope_variant', None)!r}."
                    )
            elif config.pos_encoding != "grape_a_qgate":
                raise ValueError(
                    "rove=True is only supported with pos_encoding='rotary' "
                    "(rope_variant='standard') or pos_encoding='grape_a_qgate'; "
                    f"got {config.pos_encoding!r}."
                )
            self.rove_rotary = Rotary(
                self.head_dim,
                base=config.rope_theta,
                seq_len=max(1024, int(getattr(config, "block_size", 1024))),
            )

        # F110 HiSA (arXiv 2611.26363): exact per-pair rule on the QK dot product. Off by default;
        # off adds no buffer and no code path (bit-identical to the base).
        self.hisa = bool(getattr(config, "hisa", False))
        if self.hisa:
            if not (config.pos_encoding == "rotary" and getattr(config, "rope_variant", "standard") == "standard"):
                raise ValueError("hisa=True requires pos_encoding='rotary', rope_variant='standard'")
            with torch.device("cpu"):
                L = hisa_thresholds(config.rope_theta, self.head_dim, getattr(config, "hisa_angle_deg", 90.0))
            self.hisa_Lmax = int(L.max())
            if torch.empty(0).device.type == "meta":
                L = L.to("meta")
            self.register_buffer("hisa_L", L, persistent=False)

        # Regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout

        # Flash attention support
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")

        # Causal mask
        self.mask = None

        self.set_layers(config)

    def set_layers(self, config):
        # Projections for query, key, and value
        self.q_proj = nn.Linear(
            config.n_embd, config.n_embd, bias=config.bias or config.use_qkv_bias
        )
        self.kv_proj = nn.Linear(
            config.n_embd,
            2 * config.n_embd // (config.n_head // config.n_kv_head),
            bias=config.bias or config.use_qkv_bias,
        )
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    def forward(
        self,
        x,
        q=None,
        mask=None,
        x_k=None,
        x_v=None,
        kv_cache=None,
        layer_idx=None,
        step_ctx=None,
    ):
        B, T, C = x.size()
        T_q = q.size(1) if q is not None else T

        # Update mask if provided
        if mask is not None:
            self.mask = mask
        # else:
        #     self.mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

        # Project inputs
        q = self._project_query(q if q is not None else x, B, T_q)
        if x_k is None and x_v is None:
            k, v = self._project_kv(x, B, T)
        else:
            k, v = self._project_kv_split(
                x_k if x_k is not None else x,
                x_v if x_v is not None else x,
                B,
                T,
            )

        # Apply normalization and rotary embeddings if configured
        if hasattr(self, "q_norm"):
            q, k = self._apply_norm(q, k)

        pos_ids = step_ctx.pos_q if step_ctx is not None else None
        if hasattr(self, "rotary"):
            q, k = self._apply_rotary(q, k, T_q, T, position_ids=pos_ids)
        elif hasattr(self, "rel_pos_emb"):
            q, k = self._apply_relative_pos(q, k, T_q, T)

        if kv_cache is not None:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            v = self._apply_v_norm(v)
            if self.rove:
                v = self._apply_rove_value(v, T, position_ids=pos_ids)
            v_curr = v
            k, v = kv_cache.update_kv(layer_idx, k, v, step_ctx)
            n_rep = self.n_head // self.n_kv_head
            if n_rep > 1:
                k = k.repeat_interleave(n_rep, dim=1)
                v = v.repeat_interleave(n_rep, dim=1)
                v_curr = v_curr.repeat_interleave(n_rep, dim=1)
            y = self._cached_attention(q, k, v, step_ctx, v_curr=v_curr)
            if self.rove:
                y = self._apply_rove_output_inverse(y, T_q, position_ids=pos_ids)
            return self._project_output(y, B, T_q, C)

        # Prepare attention inputs
        q, k, v = self._prepare_qkv(q, k, v)
        # HybridNorm: normalize V before attention (arXiv:2503.04598 Eq.7)
        v = self._apply_v_norm(v)

        # RoVE: rotate each value by its own (key/source) position before
        # aggregation. No-op unless config.rove=True.
        if self.rove:
            v = self._apply_rove_value(v, T)

        # Compute attention
        if self.flash and self.soft_cap == 0 and not self.use_softpick:
            y = self._flash_attention(q, k, v)
        else:
            y = self._manual_attention(q, k, v, T_q, T)

        # RoVE: undo the query-position rotation on the attention output,
        # before the output projection. No-op unless config.rove=True.
        if self.rove:
            y = self._apply_rove_output_inverse(y, T_q)

        # Project output
        return self._project_output(y, B, T_q, C)

    def _project_query(self, x, B, T):
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim)
        return self._lattice_film("q", q)

    def _lattice_film(self, which, x, post=False):
        # F107 Lattice FiLM on the projected q/k/v, before norm/RoPE.
        # F107b fix 1: with film_after_qknorm, q/k FiLM runs after the QK
        # norm (post=True call in _apply_norm); v FiLM never moves.
        mod = getattr(self, "_lattice_mod", None)
        if mod is None:
            return x
        if which != "v" and mod.film_after_qknorm != post:
            return x
        return mod.film(which, x, self._lattice_holder[self._lattice_key])

    def _project_kv(self, x, B, T):
        kv = self.kv_proj(x).view(B, T, 2, self.n_kv_head, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = self._lattice_film("k", k)
        v = self._lattice_film("v", v)
        v = self._apply_embed_value_residual(v, B, T)
        v = self._apply_value_residual(v)
        return k, v

    def _project_kv_split(self, x_k, x_v, B, T):
        half = self.kv_proj.out_features // 2
        b_k = None if self.kv_proj.bias is None else self.kv_proj.bias[:half]
        b_v = None if self.kv_proj.bias is None else self.kv_proj.bias[half:]
        k = F.linear(x_k, self.kv_proj.weight[:half], b_k).view(B, T, self.n_kv_head, self.head_dim)
        v = F.linear(x_v, self.kv_proj.weight[half:], b_v).view(B, T, self.n_kv_head, self.head_dim)
        k = self._lattice_film("k", k)
        v = self._lattice_film("v", v)
        v = self._apply_embed_value_residual(v, B, T)
        v = self._apply_value_residual(v)
        return k, v

    def _apply_embed_value_residual(self, v, B, T):
        # Embedding value residual (F103, Ripple-65B "valres"): V is projected
        # from lerp(e, h, sigmoid(lam)), e = RMS-normed token embedding, h =
        # this block's normed input. kv_proj is linear, so this equals
        # lerp(W_v e + b_v, W_v h + b_v, s). Holder/lambda attached by
        # GPT._init_embed_value_residual; absent => no-op.
        holder = getattr(self, "ev_res_holder", None)
        if holder is None:
            return v
        half = self.kv_proj.out_features // 2
        b_v = None if self.kv_proj.bias is None else self.kv_proj.bias[half:]
        v_e = F.linear(holder["e"], self.kv_proj.weight[half:], b_v)
        v_e = v_e.view(B, T, self.n_kv_head, self.head_dim).to(v.dtype)
        s = torch.sigmoid(self.ev_res_lambda).to(v.dtype)
        return v_e + s * (v - v_e)

    def _apply_value_residual(self, v):
        # Value Residual Learning (arXiv:2410.17897, learnable-plus), composable
        # via config gate `use_value_residual`. Holder/depth attached by
        # GPT._init_value_residual; absent => no-op.
        holder = getattr(self, "v_res_holder", None)
        if holder is None:
            return v
        if self.v_res_depth == 0:
            holder["v1"] = v
            return v
        v1 = holder.get("v1")
        if v1 is None:
            return v
        i = self.v_res_depth - 1
        return holder["lam1"][i] * v1 + holder["lam2"][i] * v

    def _apply_norm(self, q, k):
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self._lattice_film("q", q, post=True)
        k = self._lattice_film("k", k, post=True)
        return q, k

    def _apply_v_norm(self, v):
        if hasattr(self, "v_norm"):
            v = self.v_norm(v)
        return v

    def _apply_rotary(self, q, k, T_q, T, position_ids=None):
        cos, sin = self.rotary(q, position_ids=position_ids)
        q = self.apply_rope_fn(q, cos, sin)
        # Recompute cos/sin for k only if sequence lengths differ
        cos, sin = self.rotary(k, position_ids=position_ids) if T_q != T else (cos, sin)
        k = self.apply_rope_fn(k, cos, sin)
        return q, k

    def _rove_cos_sin(self, T, device, position_ids=None):
        # RoVE cos/sin shaped for (B, n_head, T, head_dim) layout, i.e. after
        # _prepare_qkv has moved the head axis to dim 1 and the sequence axis
        # to dim 2. self.rove_rotary stores plain (max_seq_len, head_dim/2)
        # buffers; reshape here instead of calling the module's own forward
        # (which assumes the pre-transpose (B, T, H, D) layout).
        if position_ids is None:
            cos = self.rove_rotary.cos[:T].to(device)
            sin = self.rove_rotary.sin[:T].to(device)
            return cos[None, None, :, :], sin[None, None, :, :]
        cos = self.rove_rotary.cos.to(device)[position_ids]
        sin = self.rove_rotary.sin.to(device)[position_ids]
        return cos[:, None, :, :], sin[:, None, :, :]

    def _apply_rove_value(self, v, T, position_ids=None):
        # Rotate each value by its own (source/key) position, using the
        # standard RoPE 2D-rotation convention.
        cos, sin = self._rove_cos_sin(T, v.device, position_ids=position_ids)
        return apply_rotary_emb(v, cos, sin)

    def _apply_rove_output_inverse(self, y, T_q, position_ids=None):
        # Apply the inverse of the query-position rotation to the attention
        # output. The RoPE rotation R(theta) is orthogonal, so
        # R(theta)^-1 == R(theta)^T == apply_rotary_emb(..., cos, -sin).
        cos, sin = self._rove_cos_sin(T_q, y.device, position_ids=position_ids)
        return apply_rotary_emb(y, cos, -sin)

    def _apply_relative_pos(self, q, k, T_q, T):
        # Get relative position embeddings
        pos_emb = self._get_rel_pos_emb(T_q, T)

        # Apply relative position embeddings
        q = q + pos_emb[:T_q].unsqueeze(0).unsqueeze(0)
        k = k + pos_emb[:T].unsqueeze(0).unsqueeze(0)

        return q, k

    def _get_rel_pos_emb(self, T_q, T):
        # Get relative position embeddings centered around each position
        seq_length = max(T_q, T)
        positions = torch.arange(seq_length, device=self.rel_pos_emb.device)
        relative_positions = positions.unsqueeze(1) - positions.unsqueeze(0)
        relative_positions = (
            relative_positions + seq_length - 1
        )  # shift to all positive
        return self.rel_pos_emb[relative_positions]

    def _prepare_qkv(self, q, k, v):
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Repeat k,v for multi-query attention
        k = k.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
        v = v.repeat_interleave(self.n_head // self.n_kv_head, dim=1)

        return q, k, v

    def _grape_attn_mask(self, q, T_q, T):
        """Combined causal + GRAPE-A additive float mask for SDPA."""
        bias = self.grape_bias(q).to(q.dtype)  # (B, H, T_q, T)
        causal = torch.triu(
            torch.ones(T_q, T, dtype=torch.bool, device=q.device), diagonal=1
        )
        return bias.masked_fill(causal[None, None], float("-inf"))

    def _flash_attention(self, q, k, v):
        if self.hisa:
            return hisa_attention(q, k, v, self.hisa_L, self.hisa_Lmax)
        if hasattr(self, "grape_bias"):
            T_q, T = q.size(2), k.size(2)
            return torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=self._grape_attn_mask(q, T_q, T),
                dropout_p=self.dropout if self.training else 0,
                is_causal=False,
            )
        return torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=self.mask,
            dropout_p=self.dropout if self.training else 0,
            is_causal=self.causal if self.mask is None else False,
        )

    def _manual_attention(self, q, k, v, T_q, T):
        if self.causal and self.mask is None:
            self.mask = torch.tril(
                torch.ones(T_q, T, dtype=torch.bool, device=q.device)
            ).view(1, 1, T_q, T)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if hasattr(self, "grape_bias"):
            att = att + self.grape_bias(q).to(att.dtype)
        if self.soft_cap > 0:
            att = soft_cap(att, self.soft_cap)

        att = att.masked_fill(self.mask[:, :, :T_q, :T] == 0, float("-inf"))
        if self.use_softpick:
            att = softpick(att, dim=-1)
        else:
            att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        return att @ v

    def _cached_attention(self, q, k, v, step_ctx, v_curr=None):
        if self.hisa:
            return hisa_attention_cached(
                q,
                k,
                v,
                self.hisa_L,
                self.hisa_Lmax,
                step_ctx.pos_q,
                step_ctx.pos_k,
                sink=None,
                key_padding_mask=step_ctx.key_padding_mask,
                sink_indices=step_ctx.sink_indices,
            )
        T_q = q.size(2)
        if (
            self.flash
            and self.soft_cap == 0
            and not self.use_softpick
            and not hasattr(self, "grape_bias")
            and step_ctx.key_padding_mask is None
            and T_q == 1
        ):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        D = step_ctx.pos_q[:, :, None] - step_ctx.pos_k[:, None, :]
        keep = (D >= 0).unsqueeze(1)
        if step_ctx.key_padding_mask is not None:
            keep = keep & step_ctx.key_padding_mask[:, None, None, :]
        all_masked = ~keep.any(dim=-1, keepdim=True)
        if (
            self.flash
            and self.soft_cap == 0
            and not self.use_softpick
            and not hasattr(self, "grape_bias")
        ):
            safe_keep = keep | all_masked
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=safe_keep, dropout_p=0.0, is_causal=False
            )
            return y * (~all_masked).to(y.dtype)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if self.soft_cap > 0:
            att = soft_cap(att, self.soft_cap)
        att = att.masked_fill(~keep, float("-inf"))
        att = torch.where(all_masked, torch.zeros_like(att), att)
        att = softpick(att, dim=-1) if self.use_softpick else F.softmax(att, dim=-1)
        att = att * (~all_masked).to(att.dtype)
        return att @ v

    def _project_output(self, y, B, T_q, C):
        y = y.transpose(1, 2).contiguous().view(B, T_q, C)
        return self.resid_dropout(self.c_proj(y))


#
# Specialized Attention Modules
#


class ExclusiveSelfAttention(Attention):
    """Exclusive Self Attention.

    Removes the component of each attention output that lies in the
    corresponding value-vector direction before the output projection.
    """

    def _apply_exclusion(self, y, v):
        v_norm = F.normalize(v, p=2, dim=-1, eps=1e-6)
        return y - (y * v_norm).sum(dim=-1, keepdim=True) * v_norm

    def _flash_attention(self, q, k, v):
        y = super()._flash_attention(q, k, v)
        return self._apply_exclusion(y, v)

    def _manual_attention(self, q, k, v, T_q, T):
        y = super()._manual_attention(q, k, v, T_q, T)
        return self._apply_exclusion(y, v)

    def _cached_attention(self, q, k, v, step_ctx, v_curr=None):
        y = super()._cached_attention(q, k, v, step_ctx, v_curr=v_curr)
        return self._apply_exclusion(y, v if v_curr is None else v_curr)



class GOATSinkAttention(ExclusiveSelfAttention):
    """XSA + GOAT key-only sink prior (arXiv:2601.15380, Litman & Guo, 2026).

    Adds a trainable per-head log-prior u at key position 0 (the attention
    sink) to the raw attention logits before softmax. Initialized to zero
    so the model is byte-identical to XSA at the start of training.
    """

    def __init__(self, config):
        super().__init__(config)
        self.sink_prior = nn.Parameter(torch.zeros(self.n_head))

    def _flash_attention(self, q, k, v):
        if self.hisa:
            if hasattr(self, "grape_bias"):
                raise ValueError("hisa=True does not support grape_bias")
            y = hisa_attention(q, k, v, self.hisa_L, self.hisa_Lmax, sink=self.sink_prior)
            return self._apply_exclusion(y, v)
        T_q, T = q.size(2), k.size(2)
        # Combined causal + sink-prior additive mask
        mask = torch.zeros(1, self.n_head, T_q, T, device=q.device, dtype=q.dtype)
        causal = torch.triu(torch.ones(T_q, T, dtype=torch.bool, device=q.device), diagonal=1)
        mask.masked_fill_(causal[None, None], float("-inf"))
        mask[:, :, :, 0] = mask[:, :, :, 0] + self.sink_prior[None, :, None]
        if hasattr(self, "grape_bias"):
            # GRAPE-A query-gated additive bias composes with the sink prior
            mask = mask + self.grape_bias(q).to(q.dtype)
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0,
            is_causal=False,
        )
        return self._apply_exclusion(y, v)

    def _manual_attention(self, q, k, v, T_q, T):
        if self.causal and self.mask is None:
            self.mask = torch.tril(
                torch.ones(T_q, T, dtype=torch.bool, device=q.device)
            ).view(1, 1, T_q, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if hasattr(self, "grape_bias"):
            att = att + self.grape_bias(q).to(att.dtype)
        if self.soft_cap > 0:
            att = soft_cap(att, self.soft_cap)
        att[:, :, :, 0] = att[:, :, :, 0] + self.sink_prior[None, :, None]
        att = att.masked_fill(self.mask[:, :, :T_q, :T] == 0, float("-inf"))
        if self.use_softpick:
            att = softpick(att, dim=-1)
        else:
            att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        return self._apply_exclusion(y, v)

    def _cached_attention(self, q, k, v, step_ctx, v_curr=None):
        if self.hisa:
            if hasattr(self, "grape_bias"):
                raise ValueError("hisa=True does not support grape_bias")
            y = hisa_attention_cached(
                q,
                k,
                v,
                self.hisa_L,
                self.hisa_Lmax,
                step_ctx.pos_q,
                step_ctx.pos_k,
                sink=self.sink_prior,
                key_padding_mask=step_ctx.key_padding_mask,
                sink_indices=step_ctx.sink_indices,
            )
            return self._apply_exclusion(y, v if v_curr is None else v_curr)
        B, H, T_q, _ = q.shape
        T_k = k.size(2)
        D = step_ctx.pos_q[:, :, None] - step_ctx.pos_k[:, None, :]
        keep = (D >= 0).unsqueeze(1)
        if step_ctx.key_padding_mask is not None:
            keep = keep & step_ctx.key_padding_mask[:, None, None, :]
        all_masked = ~keep.any(dim=-1, keepdim=True)
        B_m = (
            B
            if (step_ctx.sink_indices is not None or step_ctx.key_padding_mask is not None)
            else 1
        )
        mask = torch.zeros(B_m, H, T_q, T_k, device=q.device, dtype=q.dtype)
        mask.masked_fill_(~keep, float("-inf"))
        if step_ctx.sink_indices is None:
            mask[:, :, :, 0] = mask[:, :, :, 0] + self.sink_prior[None, :, None].to(q.dtype)
        else:
            b_idx = torch.arange(B, device=q.device)
            mask[b_idx, :, :, step_ctx.sink_indices] = (
                mask[b_idx, :, :, step_ctx.sink_indices]
                + self.sink_prior[None, :, None].to(q.dtype)
            )
        mask = torch.where(all_masked, torch.zeros_like(mask), mask)
        if self.flash and self.soft_cap == 0 and not self.use_softpick:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
            )
            y = y * (~all_masked).to(y.dtype)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if self.soft_cap > 0:
                att = soft_cap(att, self.soft_cap)
            att = att + mask
            att = softpick(att, dim=-1) if self.use_softpick else F.softmax(att, dim=-1)
            att = att * (~all_masked).to(att.dtype)
            y = att @ v
        return self._apply_exclusion(y, v if v_curr is None else v_curr)

class MultiHeadLatentAttention(Attention):
    def __init__(self, config):
        assert config.n_latentd > 0, "Must provide number of latent dimensions"
        self.n_latentd = config.n_latentd
        super().__init__(config)

    def set_layers(self, config):
        # Projections for query, key, and value
        self.q_proj = nn.Linear(
            config.n_embd, config.n_embd, bias=config.bias or config.use_qkv_bias
        )
        self.kv_latent = nn.Linear(
            config.n_embd,
            self.n_latentd,
            bias=config.bias or config.use_qkv_bias,
        )
        self.kv_proj = nn.Linear(
            self.n_latentd,
            2 * config.n_embd // (config.n_head // config.n_kv_head),
            bias=config.bias or config.use_qkv_bias,
        )
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    def _project_kv(self, x, B, T):
        kv = self.kv_latent(x)
        kv = self.kv_proj(kv).view(B, T, 2, self.n_kv_head, self.head_dim)
        return kv.unbind(dim=2)


class PattentionSelfAttention(Attention):
    """
    TokenFormer: https://arxiv.org/abs/2410.23168
    """

    def __init__(self, config):
        super().__init__(config)

    def set_layers(self, config):
        self.q_proj = Pattention(config)
        self.k_proj = Pattention(config)
        self.v_proj = Pattention(config)
        self.c_proj = Pattention(config)

    def _project_kv(self, x, B, T):
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim)
        return k, v


class KVShiftingAttention(Attention):
    def __init__(self, config):
        super().__init__(config)

        # Initialize KV shifting parameters
        # Following paper's initialization: randomly initialize from U(0,1)
        # and make them sum to 1
        self.alpha1 = nn.Parameter(torch.rand(self.n_kv_head))
        self.alpha2 = nn.Parameter(torch.ones(self.n_kv_head) - self.alpha1)
        self.beta1 = nn.Parameter(torch.rand(self.n_kv_head))
        self.beta2 = nn.Parameter(torch.ones(self.n_kv_head) - self.beta1)

    def _shift_kv(self, x):
        """Perform shifting operation on key/value tensors.
        Shifts the sequence by padding a zero at the beginning and dropping last element.

        Args:
            x: Input tensor of shape (batch_size, seq_len, n_kv_head, head_dim)

        Returns:
            Shifted tensor of same shape
        """
        # Get shifted version by padding front and removing last element
        # Keep same dimensions by dropping last element after padding
        x_shifted = F.pad(x[:, :-1], (0, 0, 0, 0, 1, 0))
        return x_shifted

    def _project_kv(self, x, B, T):
        """Override parent's _project_kv to add KV shifting.

        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_dim)
            B: Batch size
            T: Sequence length

        Returns:
            Tuple of processed key and value tensors
        """
        # Get initial K,V projections using parent method
        kv = self.kv_proj(x).view(B, T, 2, self.n_kv_head, self.head_dim)
        k, v = kv.unbind(dim=2)

        # Get shifted versions
        k_shifted = self._shift_kv(k)
        v_shifted = self._shift_kv(v)

        # Combine original and shifted versions with learned parameters
        k = (
            self.alpha1.view(1, 1, -1, 1) * k
            + self.alpha2.view(1, 1, -1, 1) * k_shifted
        )
        v = self.beta1.view(1, 1, -1, 1) * v + self.beta2.view(1, 1, -1, 1) * v_shifted

        return k, v


class PoPEAttention(Attention):
    """
    Polar Coordinate Position Embedding (PoPE), Gopalakrishnan et al., ICML 2026
    (arXiv:2509.10534). Decouples content ("what") from position ("where"):
    q/k magnitudes come from softplus (non-negative content), phases carry
    position. Score = sum_c mu_q mu_k cos((s-t)*theta_c + delta_c), computed
    as a plain dot product of doubled vectors [mu*cos, mu*sin] -> flash-SDPA
    compatible with 2x qk head_dim (v unchanged).
    """

    def __init__(self, config):
        super().__init__(config)
        d = self.head_dim
        # frequencies over ALL d components: theta_c = theta^(-(c-1)/d)
        freqs = config.rope_theta ** (-torch.arange(0, d, dtype=torch.float32) / d)
        self.register_buffer("pope_freqs", freqs, persistent=False)
        # learnable per-component phase shift on keys (per kv-head)
        self.pope_delta = nn.Parameter(torch.zeros(self.n_kv_head, d))

    def _apply_rotary(self, q, k, T_q, T):
        # q: (B, T_q, n_head, d), k: (B, T, n_kv_head, d)
        dev, dt = q.device, q.dtype
        pos_q = torch.arange(T_q, device=dev, dtype=torch.float32)
        pos_k = torch.arange(T, device=dev, dtype=torch.float32) if T_q != T else pos_q
        ang_q = pos_q[:, None] * self.pope_freqs[None, :]        # (T_q, d)
        ang_k = pos_k[:, None] * self.pope_freqs[None, :]        # (T, d)
        ang_k = ang_k[None, :, :, None].permute(0, 1, 3, 2) if False else ang_k
        mu_q = F.softplus(q.float())
        mu_k = F.softplus(k.float())
        cq, sq = torch.cos(ang_q)[None, :, None, :], torch.sin(ang_q)[None, :, None, :]
        # keys get learnable phase shift delta (broadcast over batch, time)
        ang_k_shifted = ang_k[None, :, None, :] + self.pope_delta[None, None, :, :]
        ck, sk = torch.cos(ang_k_shifted), torch.sin(ang_k_shifted)
        q2 = torch.cat([mu_q * cq, mu_q * sq], dim=-1).to(dt)
        k2 = torch.cat([mu_k * ck, mu_k * sk], dim=-1).to(dt)
        return q2, k2


class ForgettingAttention(Attention):
    """
    Forgetting Transformer Attention: https://openreview.net/pdf?id=q2Lnyegkr8
    """

    def __init__(self, config):
        super().__init__(config)
        # Add parameters for the forget gate (one for each attention head)
        self.wf = nn.Linear(config.n_embd, self.n_head, bias=True)
        # Causal mask buffer (fix: was referenced in forward but never defined)
        if hasattr(self, "mask"):
            del self.mask
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
            persistent=False,
        )

    def forward(self, x, q=None, mask=None):
        B, T, C = x.size()
        T_q = q.size(1) if q is not None else T

        # Update mask if provided
        if mask is not None:
            self.mask = mask

        # Project inputs
        q = self._project_query(q if q is not None else x, B, T_q)
        k, v = self._project_kv(x, B, T)

        # Apply normalization and rotary embeddings if configured
        if hasattr(self, "q_norm"):
            q, k = self._apply_norm(q, k)

        if hasattr(self, "rotary"):
            q, k = self._apply_rotary(q, k, T_q, T)
        elif hasattr(self, "rel_pos_emb"):
            q, k = self._apply_relative_pos(q, k, T_q, T)

        # Compute forget gates for each position and head: ft = σ(wf^T * xt + bf)
        forget_gates = torch.sigmoid(self.wf(x))  # [B, T, n_head]

        # Prepare attention inputs
        q, k, v = self._prepare_qkv(q, k, v)

        # Compute attention with forget gates
        y = self._forgetting_attention(q, k, v, forget_gates, T)

        # Project output
        return self._project_output(y, B, T_q, C)

    def _forgetting_attention(self, q, k, v, forget_gates, T):
        # Compute attention logits
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))

        # Apply soft cap if configured
        if self.soft_cap > 0:
            att = soft_cap(att, self.soft_cap)

        # Arrange forget gates to match attention dimensions
        forget_gates = forget_gates.transpose(1, 2)  # [B, n_head, T]

        # Create the logit bias matrix D based on forget gates
        # Compute log of forget gates
        log_forget = torch.log(forget_gates + 1e-10)  # [B, n_head, T]

        # Compute cumulative sums c[t] = Σ_i=1^t log(f_i)
        # This is used to efficiently compute dij = Σ_l=j+1^i log(f_l)
        cum_log_forget = torch.zeros_like(log_forget)
        cum_log_forget[..., 1:] = torch.cumsum(log_forget[..., :-1], dim=-1)

        # Compute D[i,j] = c[i] - c[j]
        # This gives us the sum of log forget gates from j+1 to i
        c_i = cum_log_forget.unsqueeze(-1)  # [B, n_head, T, 1]
        c_j = cum_log_forget.unsqueeze(-2)  # [B, n_head, 1, T]
        D = c_i - c_j  # [B, n_head, T, T]

        # Add logit bias to attention scores (applying the forget gate effect)
        att = att + D

        # Apply causal mask (this enforces attention only to previous tokens)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))

        # Apply softmax and dropout
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Compute weighted sum of values
        return att @ v


class MultiTokenAttention(Attention):
    """
    Multi-Token Attention (MTA) allows LLMs to condition their attention weights
    on multiple query and key vectors simultaneously through convolution operations.

    Key components:
    1. Key-query convolution: Combines information from multiple query-key pairs
    2. Head mixing convolution: Shares information between attention heads
    3. Group normalization with depth scaling: Improves gradient flow
    """

    def __init__(self, config):
        super().__init__(config)

        # MTA specific parameters
        self.use_key_query_conv = getattr(config, "use_key_query_conv", True)
        self.use_head_conv = getattr(config, "use_head_conv", True)
        self.use_group_norm = getattr(config, "use_group_norm", True)

        # Convolution kernel dimensions
        self.cq = getattr(config, "mta_query_kernel_size", 6)  # Query dimension
        self.ck = getattr(config, "mta_key_kernel_size", 11)  # Key dimension
        self.ch = getattr(config, "mta_head_kernel_size", 2)  # Head dimension

        # Whether to apply convolution pre or post softmax
        self.pre_softmax_key_query = getattr(config, "pre_softmax_key_query", True)
        self.pre_softmax_head = getattr(config, "pre_softmax_head", False)

        # Ensure head count is divisible by head kernel size
        assert self.n_head % self.ch == 0, (
            f"Head count {self.n_head} must be divisible by head kernel size {self.ch}"
        )

        # Initialize convolution kernels
        if self.use_key_query_conv:
            # One convolution kernel per head
            self.key_query_conv = nn.Conv2d(
                in_channels=1,
                out_channels=1,
                kernel_size=(self.cq, self.ck),
                padding=((self.cq - 1) // 2, (self.ck - 1) // 2),
                bias=False,
                groups=1,
            )

            # Initialize identity kernel (only central value is 1.0)
            with torch.no_grad():
                kernel = torch.zeros(1, 1, self.cq, self.ck)
                kernel[0, 0, self.cq // 2, self.ck // 2] = 1.0
                self.key_query_conv.weight.copy_(kernel)

        if self.use_head_conv:
            # Convolution across groups of heads
            self.head_groups = self.n_head // self.ch

            # Create separate convolution kernel for each group
            # Note: This is a simplified implementation using Parameter instead of Conv1d
            # to avoid dimension issues with standard Conv1d application
            self.head_kernel = nn.Parameter(
                torch.zeros(self.head_groups, self.ch, self.ch)
            )

            # Initialize identity mapping (diagonal elements = 1)
            with torch.no_grad():
                for g in range(self.head_groups):
                    self.head_kernel[g] = torch.eye(self.ch)

        # Group normalization for heads
        if self.use_group_norm:
            self.group_norm = nn.GroupNorm(self.n_head, self.n_head)

    def _manual_attention(self, q, k, v, T):
        # Get actual sequence lengths
        B, H, T_q, _ = q.shape
        _, _, T_k, _ = k.shape

        # Calculate attention logits (B, n_head, T_q, T_k)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))

        # Create fresh causal mask every time, expanded for batch and head dimensions
        causal_mask = torch.tril(torch.ones(T_q, T_k, device=q.device)).view(
            1, 1, T_q, T_k
        )

        # Apply key-query convolution if enabled
        if self.use_key_query_conv and self.pre_softmax_key_query:
            # Causal masking
            att_masked_for_conv = att * causal_mask

            # Process each head separately with the same convolution
            B, H, T_q, T_k = att_masked_for_conv.shape
            att_reshaped = att_masked_for_conv.view(B * H, 1, T_q, T_k)

            # Apply convolution
            att_conv = self.key_query_conv(att_reshaped)

            # Reshape back
            att = att_conv.view(B, H, T_q, T_k)

            # Re-apply causal masking to ensure convolution didn't leak information
            att = att * causal_mask

            # Now apply softmax masking with -inf
            att = att.masked_fill((1 - causal_mask).bool(), float("-inf"))
        else:
            # Standard masking for softmax
            att = att.masked_fill((1 - causal_mask).bool(), float("-inf"))

        # Apply head convolution if enabled and set to pre-softmax
        if self.use_head_conv and self.pre_softmax_head:
            # Reshape to group heads (B, head_groups, ch, T_q, T_k)
            B, H, T_q, T_k = att.shape
            att = att.view(B, self.head_groups, self.ch, T_q, T_k)

            # Apply head mixing for each batch and position
            mixed_att = torch.zeros_like(att)
            for g in range(self.head_groups):
                # For each group, mix the heads using the kernel
                mixed_att[:, g] = torch.einsum(
                    "bhtk,hj->bjtk", att[:, g], self.head_kernel[g]
                )

            att = mixed_att
            # Reshape back to original shape
            att = att.view(B, H, T_q, T_k)

            # Re-apply causal masking to ensure no information leakage
            att = att.masked_fill((1 - causal_mask).bool(), float("-inf"))

        # Apply softmax to get attention weights
        att = F.softmax(att, dim=-1)

        # Apply dropout
        att = self.attn_dropout(att)

        # Apply key-query convolution if enabled and post-softmax
        if self.use_key_query_conv and not self.pre_softmax_key_query:
            # Apply strict causal masking before convolution
            att_masked_for_conv = att * causal_mask

            # Process each head separately
            B, H, T_q, T_k = att_masked_for_conv.shape
            att_reshaped = att_masked_for_conv.view(B * H, 1, T_q, T_k)

            # Apply convolution
            att_conv = self.key_query_conv(att_reshaped)

            # Reshape back
            att = att_conv.view(B, H, T_q, T_k)

            # Re-apply causal masking
            att = att * causal_mask

            # Renormalize attention weights to sum to 1 after masking
            att_sum = att.sum(dim=-1, keepdim=True)
            att = att / (att_sum + 1e-8)  # Add small epsilon to avoid division by zero

        # Apply head convolution if enabled and set to post-softmax
        if self.use_head_conv and not self.pre_softmax_head:
            # Reshape to group heads (B, head_groups, ch, T_q, T_k)
            B, H, T_q, T_k = att.shape
            att = att.view(B, self.head_groups, self.ch, T_q, T_k)

            # Apply head mixing for each batch and position
            mixed_att = torch.zeros_like(att)
            for g in range(self.head_groups):
                # For each group, mix the heads using the kernel
                mixed_att[:, g] = torch.einsum(
                    "bhtk,hj->bjtk", att[:, g], self.head_kernel[g]
                )

            att = mixed_att
            # Reshape back to original shape
            att = att.view(B, H, T_q, T_k)

            # Re-apply causal masking
            att = att * causal_mask

            # Renormalize attention weights after masking
            att_sum = att.sum(dim=-1, keepdim=True)
            att = att / (att_sum + 1e-8)  # Add small epsilon to avoid division by zero

        # Apply attention to values
        y = att @ v

        return y

    def _flash_attention(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,  # Flash attention handles causal masking internally with is_causal
            dropout_p=self.dropout if self.training else 0,
            is_causal=True,  # Always use causal masking
        )

    def _project_output(self, y, B, T_q, C):
        # Transpose and reshape attention output
        y = y.transpose(1, 2).contiguous().view(B, T_q, C)

        # Apply group normalization if enabled
        if self.use_group_norm:
            # Reshape for group normalization
            y = y.view(B * T_q, self.n_head, self.head_dim)
            # Apply group norm (treats each head as a group)
            y = self.group_norm(y)
            # Reshape back to original dimensions
            y = y.view(B, T_q, C)

        # Apply output projection and dropout
        return self.resid_dropout(self.c_proj(y))

    def forward(self, x, q=None, mask=None):
        B, T, C = x.size()
        T_q = q.size(1) if q is not None else T

        # Always create a fresh causal mask for the correct sequence length
        causal_mask = torch.tril(torch.ones(T_q, T, device=x.device)).view(1, 1, T_q, T)

        # Use the fresh mask for this forward pass
        return super().forward(x, q, causal_mask)


class KDAAttention(Attention):
    """
    Kimi Delta Attention (KDA) - Linear attention with fine-grained gating.

    Reference: https://github.com/MoonshotAI/Kimi-Linear

    Key features:
    - Channel-wise decay gates (Diag(alpha)) instead of scalar gating
    - Delta rule with weight decay for associative memory
    - Hardware-efficient chunkwise parallel computation
    - O(T) complexity with fixed-size recurrent state
    """

    def __init__(self, config):
        # KDA-specific parameters
        self.chunk_size = getattr(config, 'kda_chunk_size', 64)
        self.use_short_conv = getattr(config, 'kda_use_short_conv', True)
        self.conv_kernel_size = 4

        # Compute decay rank before super().__init__() which calls set_layers()
        head_dim = config.n_embd // config.n_head
        self.decay_rank = getattr(config, 'kda_decay_rank', None) or head_dim

        super().__init__(config)

    def set_layers(self, config):
        """Override to add KDA-specific projections."""
        # Standard Q, K, V projections
        self.q_proj = nn.Linear(
            config.n_embd, config.n_embd, bias=config.bias or config.use_qkv_bias
        )
        self.kv_proj = nn.Linear(
            config.n_embd,
            2 * config.n_embd // (config.n_head // config.n_kv_head),
            bias=config.bias or config.use_qkv_bias,
        )

        # Short convolutions for Q, K, V (following paper)
        if self.use_short_conv:
            self.q_conv = nn.Conv1d(
                config.n_embd, config.n_embd,
                kernel_size=self.conv_kernel_size,
                padding=self.conv_kernel_size - 1,
                groups=config.n_embd
            )
            self.k_conv = nn.Conv1d(
                config.n_embd // (config.n_head // config.n_kv_head),
                config.n_embd // (config.n_head // config.n_kv_head),
                kernel_size=self.conv_kernel_size,
                padding=self.conv_kernel_size - 1,
                groups=config.n_embd // (config.n_head // config.n_kv_head)
            )
            self.v_conv = nn.Conv1d(
                config.n_embd // (config.n_head // config.n_kv_head),
                config.n_embd // (config.n_head // config.n_kv_head),
                kernel_size=self.conv_kernel_size,
                padding=self.conv_kernel_size - 1,
                groups=config.n_embd // (config.n_head // config.n_kv_head)
            )

        # Channel-wise decay parameters (low-rank for efficiency)
        self.alpha_down = nn.Linear(config.n_embd, self.decay_rank, bias=False)
        self.alpha_up = nn.Linear(self.decay_rank, config.n_embd, bias=False)

        # Learning rate beta (per head, scalar)
        self.beta_proj = nn.Linear(config.n_embd, config.n_head, bias=False)

        # L2 normalization layers for Q and K
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    def _apply_short_conv(self, x, conv_layer):
        """Apply short convolution with causal padding."""
        # x: (B, T, C)
        B, T, C = x.shape
        # Conv1d expects (B, C, T)
        x = x.transpose(1, 2)
        x = conv_layer(x)
        # Remove extra padding to maintain causality
        x = x[:, :, :T]
        return x.transpose(1, 2)

    def _project_query(self, x, B, T):
        """Override to add short conv and activation."""
        q = self.q_proj(x)
        if self.use_short_conv:
            q = self._apply_short_conv(q, self.q_conv)
        q = F.silu(q)  # Swish activation
        return q.view(B, T, self.n_head, self.head_dim)

    def _project_kv(self, x, B, T):
        """Override to add short conv and activation."""
        kv = self.kv_proj(x)
        # Split into k and v first
        kv = kv.view(B, T, 2, self.n_kv_head, self.head_dim)
        k, v = kv.unbind(dim=2)

        # Flatten back to apply conv
        k = k.reshape(B, T, -1)
        v = v.reshape(B, T, -1)

        if self.use_short_conv:
            # Apply conv separately to k and v
            k = self._apply_short_conv(k, self.k_conv)
            v = self._apply_short_conv(v, self.v_conv)

        # Apply activation
        k = F.silu(k)
        v = F.silu(v)

        # Reshape back
        k = k.view(B, T, self.n_kv_head, self.head_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim)

        return k, v

    def _apply_norm(self, q, k):
        """Apply L2 normalization to Q and K."""
        q = self.q_norm(q)
        k = self.k_norm(k)
        return q, k

    def _compute_decay_and_beta(self, x):
        """Compute channel-wise decay alpha and learning rate beta."""
        B, T, C = x.shape

        # Channel-wise decay via low-rank projection
        # alpha = sigmoid(up(down(x))) in [0, 1]^d
        alpha = self.alpha_down(x)
        alpha = self.alpha_up(alpha)
        alpha = torch.sigmoid(alpha)
        alpha = alpha.view(B, T, self.n_head, self.head_dim)

        # Learning rate beta (per head, scalar)
        beta = torch.sigmoid(self.beta_proj(x))  # (B, T, n_head)

        return alpha, beta

    def _manual_attention(self, q, k, v, T_q, T):
        """
        KDA computation using official FLA kernel.

        Uses the optimized chunk_kda kernel from flash-linear-attention library.
        This ensures correctness and performance.
        """
        from fla.ops.kda import chunk_kda

        B, H, T_seq, D = q.shape
        V = v.shape[-1]

        # Get alpha and beta from cache (computed in forward())
        # These were computed from the input x
        if hasattr(self, '_alpha_cache') and hasattr(self, '_beta_cache'):
            alpha = self._alpha_cache  # [B, T, H, D]
            beta = self._beta_cache    # [B, T, H]
        else:
            # Fallback: use random values for testing
            alpha = torch.sigmoid(torch.randn(B, T_seq, H, D, device=q.device))
            beta = torch.sigmoid(torch.randn(B, T_seq, H, device=q.device))

        # Compute g as per-timestep log decay (not cumsum!)
        # The cumsum is handled internally by chunk_kda
        g = torch.log(alpha + 1e-10)  # [B, T, H, D]

        # Transpose from [B, H, T, D] to [B, T, H, D] for FLA kernel
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

        # Call official FLA kernel
        o, _ = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=D ** -0.5,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,  # Let FLA handle normalization
        )

        # Transpose back to [B, H, T, V]
        o = o.transpose(1, 2).contiguous()

        return o

    def forward(self, x, q=None, mask=None):
        """Forward pass with KDA attention."""
        B, T, C = x.size()
        T_q = q.size(1) if q is not None else T

        # Compute decay and beta from input
        alpha, beta = self._compute_decay_and_beta(x)

        # Store for use in _manual_attention
        # (This is a workaround - ideally we'd pass these through)
        self._alpha_cache = alpha
        self._beta_cache = beta

        # Project inputs
        q_proj = self._project_query(q if q is not None else x, B, T_q)
        k, v = self._project_kv(x, B, T)

        # Skip L2 normalization - FLA kernel will handle it
        # q_proj, k = self._apply_norm(q_proj, k)

        # No rotary embeddings for KDA (uses learnable decay instead)
        # Prepare for attention computation
        q_proj, k, v = self._prepare_qkv(q_proj, k, v)

        # Compute KDA attention (always use manual, no flash attention for linear attention)
        y = self._manual_attention(q_proj, k, v, T_q, T)

        # Project output
        return self._project_output(y, B, T_q, C)


class GatedAttention(Attention):
    """
    Gated Attention with head-specific sigmoid gates applied after SDPA.

    From paper: Gated Attention for Large Language Models (arXiv:2505.06708)
    Qwen Team, Alibaba Group (May 2025)

    Applies elementwise multiplicative gating: Y' = Y ⊙ sigmoid(X·W_gate)
    where X is the pre-normalized input hidden states.

    Key features:
    - Head-specific gates (each head has own gate parameters)
    - Query-dependent gating (gates computed from input hidden states)
    - Eliminates attention sink phenomenon (46.7% → 4.8%)
    - Improves training stability and tolerates larger learning rates
    - Reduces massive activations

    Performance gains (from paper, 15B MoE model):
    - PPL: -0.265 improvement
    - MMLU: +2.03 points
    - GSM8k: +2.35 points
    """

    def __init__(self, config):
        super().__init__(config)

        # Gate projection: maps d_model → d_model (full dimensionality)
        # This will be reshaped to (n_head, head_dim) for per-head gating
        self.gate_proj = nn.Linear(
            config.n_embd,
            config.n_embd,
            bias=config.bias
        )

    def forward(self, x, q=None, mask=None):
        """
        Forward pass with gated attention.

        Stores pre-norm input for gate computation, then calls parent forward.
        """
        # Store pre-norm input for gate computation
        # This is the hidden state after layer normalization (ln_1 in Block)
        self.x_input = x  # Shape: (B, T, n_embd)

        # Call parent forward which will eventually call our overridden methods
        return super().forward(x, q, mask)

    def _flash_attention(self, q, k, v):
        """
        Flash attention with gating applied to output.

        Args:
            q: Query tensor (B, n_head, T, head_dim)
            k: Key tensor (B, n_head, T, head_dim)
            v: Value tensor (B, n_head, T, head_dim)

        Returns:
            Gated attention output (B, n_head, T, head_dim)
        """
        # Get standard SDPA output from parent
        y = super()._flash_attention(q, k, v)
        # y shape: (B, n_head, T, head_dim)

        # Apply per-head gating
        y = self._apply_gate(y)
        return y

    def _manual_attention(self, q, k, v, T_q, T):
        """
        Manual attention with gating applied to output.

        Args:
            q: Query tensor (B, n_head, T, head_dim)
            k: Key tensor (B, n_head, T, head_dim)
            v: Value tensor (B, n_head, T, head_dim)
            T_q: Query sequence length
            T: Key/Value sequence length

        Returns:
            Gated attention output (B, n_head, T, head_dim)
        """
        # Get standard SDPA output from parent
        y = super()._manual_attention(q, k, v, T_q, T)
        # y shape: (B, n_head, T, head_dim)

        # Apply per-head gating
        y = self._apply_gate(y)
        return y

    def _apply_gate(self, y):
        """
        Apply head-specific sigmoid gates to SDPA output.

        Computes gates from pre-norm input hidden states, then applies
        multiplicative gating element-wise to attention output.

        Args:
            y: SDPA output, shape (B, n_head, T, head_dim)

        Returns:
            gated_y: Gated output, same shape (B, n_head, T, head_dim)
        """
        B, n_head, T, head_dim = y.shape

        # Compute gates from pre-norm input: sigmoid(x @ W_gate)
        # x_input: (B, T, n_embd)
        # gate_proj: (n_embd, n_embd)
        gates = torch.sigmoid(self.gate_proj(self.x_input))
        # gates: (B, T, n_embd)

        # Reshape gates to match per-head structure
        # (B, T, n_embd) → (B, T, n_head, head_dim)
        gates = gates.view(B, T, n_head, head_dim)

        # Transpose to match y's shape
        # (B, T, n_head, head_dim) → (B, n_head, T, head_dim)
        gates = gates.transpose(1, 2)

        # Apply multiplicative gating element-wise
        # This creates query-dependent sparsity in the attention output
        gated_y = y * gates

        return gated_y


class ComposableGatedAttention(GOATSinkAttention):
    """XSA + GOAT sink prior + composable Gated Attention (arXiv:2505.06708).

    Composes the Gated Attention sigmoid gate on top of GOATSinkAttention,
    preserving the proven XSA + GOAT stack while adding query-dependent
    multiplicative gating on the attention output.

    Config gate: use_composable_gated_attn (bool, default False).
    """

    def __init__(self, config):
        super().__init__(config)
        self.gate_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        nn.init.zeros_(self.gate_proj.weight)
        self._x_input = None

    def forward(
        self,
        x,
        q=None,
        mask=None,
        x_k=None,
        x_v=None,
        kv_cache=None,
        layer_idx=None,
        step_ctx=None,
    ):
        self._x_input = x
        return super().forward(
            x,
            q,
            mask,
            x_k=x_k,
            x_v=x_v,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            step_ctx=step_ctx,
        )

    def _flash_attention(self, q, k, v):
        y = super()._flash_attention(q, k, v)
        return self._apply_gate(y)

    def _manual_attention(self, q, k, v, T_q, T):
        y = super()._manual_attention(q, k, v, T_q, T)
        return self._apply_gate(y)

    def _cached_attention(self, q, k, v, step_ctx, v_curr=None):
        y = super()._cached_attention(q, k, v, step_ctx, v_curr=v_curr)
        return self._apply_gate(y)

    def _apply_gate(self, y):
        B, n_head, T, head_dim = y.shape
        gates = torch.sigmoid(self.gate_proj(self._x_input))
        gates = gates.view(B, T, n_head, head_dim).transpose(1, 2)
        return y * gates


@torch.compile
def diff_attn_v2_func(attn1: torch.Tensor, attn2: torch.Tensor, lambda_val: torch.Tensor) -> torch.Tensor:
    """Differential attention v2: attn1 - sigmoid(lambda) * attn2"""
    return attn1 - torch.sigmoid(lambda_val).unsqueeze(-1) * attn2


class AffineScaledAttention(GOATSinkAttention):
    """XSA + GOAT sink prior + Affine-Scaled Attention (arXiv:2602.23057).

    Bae et al., ICML 2026, Eqs. 6-9: output = [alpha(X) * softmax(logits) + beta(X)] @ V.
    alpha = sigmoid(W_alpha x) per head/query (zero-init => 0.5); beta =
    (alpha_ma - alpha) / N with alpha_ma an EMA of alpha (momentum rho).
    beta is applied only over causally valid keys (no future leakage).
    Manual attention path (needs post-softmax weights); GOAT sink prior is
    added to the logits before softmax, mirroring GOATSinkAttention.

    Config gates: use_affine_scaled_attn (bool, default False),
    affine_attn_momentum (float, default 0.95).
    """

    def __init__(self, config):
        super().__init__(config)
        self.alpha_proj = nn.Linear(config.n_embd, self.n_head, bias=False)
        nn.init.zeros_(self.alpha_proj.weight)  # alpha = sigmoid(0) = 0.5 at init
        self.affine_momentum = getattr(config, "affine_attn_momentum", 0.95)
        self.register_buffer("alpha_ma", torch.full((self.n_head,), 0.5))
        self._x_input = None

    def forward(self, x, q=None, mask=None, x_k=None, x_v=None):
        self._x_input = x
        return super().forward(x, q, mask, x_k=x_k, x_v=x_v)

    def _flash_attention(self, q, k, v):
        # Affine scaling modifies post-softmax weights: manual path required.
        B, H, T_q, D = q.shape
        T = k.size(2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(D))
        causal = torch.triu(torch.ones(T_q, T, dtype=torch.bool, device=q.device), diagonal=1)
        att = att.masked_fill(causal[None, None], float("-inf"))
        att = torch.cat([att[:, :, :, :1] + self.sink_prior[None, :, None, None], att[:, :, :, 1:]], dim=-1)
        w = F.softmax(att, dim=-1)
        w = self.attn_dropout(w)

        alpha = torch.sigmoid(self.alpha_proj(self._x_input))  # (B, T, H)
        alpha = alpha.transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
        if self.training:
            with torch.no_grad():
                batch_mean = alpha.detach().mean(dim=(0, 2)).squeeze(-1)  # (H,)
                self.alpha_ma.mul_(self.affine_momentum).add_(
                    batch_mean * (1.0 - self.affine_momentum)
                )
        beta = (self.alpha_ma.view(1, H, 1, 1) - alpha) / T
        valid = (~causal).to(w.dtype)[None, None]  # (1, 1, T_q, T)
        w = alpha * w + beta * valid
        y = w @ v
        return self._apply_exclusion(y, v)


class MultiheadDiffAttnv2(Attention):
    """
    Differential Attention v2 (Microsoft, Jan 2025)

    Key improvements over v1:
    - Doubled query heads (2h), same KV heads (native GQA support)
    - Token-specific sigmoid lambda (vs global exponential)
    - No per-head RMSNorm (stable gradients)
    - Single FlashAttention call (efficient)

    From: https://huggingface.co/blog/microsoft/diff-attn-v2
    """

    def __init__(self, config):
        # Store doubled head count before calling super().__init__
        self._doubled_n_head = config.n_head * 2
        super().__init__(config)

        # Lambda projection: (n_embd) -> (n_head) per token
        self.lambda_proj = nn.Linear(config.n_embd, config.n_head, bias=False)

    def set_layers(self, config):
        # Query projection with DOUBLED heads
        self.q_proj = nn.Linear(
            config.n_embd,
            self._doubled_n_head * self.head_dim,
            bias=config.bias or config.use_qkv_bias
        )
        # KV projection stays the same
        self.kv_proj = nn.Linear(
            config.n_embd,
            2 * config.n_embd // (config.n_head // config.n_kv_head),
            bias=config.bias or config.use_qkv_bias,
        )
        # Output projection: back to n_embd (not doubled)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

    def _project_query(self, x, B, T):
        # Project to doubled heads
        return self.q_proj(x).view(B, T, self._doubled_n_head, self.head_dim)

    def _prepare_qkv(self, q, k, v):
        # q has doubled heads, k/v have normal heads
        q = q.transpose(1, 2)  # (B, 2*n_head, T, head_dim)
        k = k.transpose(1, 2)  # (B, n_kv_head, T, head_dim)
        v = v.transpose(1, 2)

        # Expand k,v to match doubled query heads
        # Each KV head serves 2x the query heads now
        n_rep = self._doubled_n_head // self.n_kv_head
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

        return q, k, v

    def forward(self, x, q=None, mask=None):
        # Store input for lambda computation
        self._x_input = x
        return super().forward(x, q, mask)

    def _apply_diff_attn(self, y):
        """Apply differential attention: attn1 - sigmoid(lambda) * attn2"""
        # y shape: (B, 2*n_head, T, head_dim)
        # Split into odd/even heads (same GQA group)
        attn1 = y[:, 0::2]  # (B, n_head, T, head_dim)
        attn2 = y[:, 1::2]  # (B, n_head, T, head_dim)

        # Compute token-specific lambda
        lambda_val = self.lambda_proj(self._x_input)  # (B, T, n_head)
        lambda_val = lambda_val.transpose(1, 2)  # (B, n_head, T)

        # Apply diff function
        return diff_attn_v2_func(attn1, attn2, lambda_val)

    def _flash_attention(self, q, k, v):
        y = super()._flash_attention(q, k, v)
        return self._apply_diff_attn(y)

    def _manual_attention(self, q, k, v, T_q, T):
        y = super()._manual_attention(q, k, v, T_q, T)
        return self._apply_diff_attn(y)

    def _project_output(self, y, B, T_q, C):
        # y now has n_head (not doubled), normal output projection
        y = y.transpose(1, 2).contiguous().view(B, T_q, C)
        return self.resid_dropout(self.c_proj(y))


#
# WIP Implementations
#


class ForgettingTransformerPro(ForgettingAttention):  # OOM !
    def __init__(self, config):
        super().__init__(config)

        # Output gate and normalization
        self.output_gate = nn.Linear(config.n_embd, config.n_embd, bias=True)
        self.output_norm = RMSNorm(config.n_embd)

        # KV-shift components - single projection for efficiency
        self.kv_shift_proj = nn.Linear(config.n_embd, 2 * self.n_kv_head, bias=False)

        # Remove the stateful buffers - we'll handle this differently
        self.register_buffer("zeros", torch.zeros(1), persistent=False)

    def _project_kv(self, x, B, T):
        """Override to implement KV-shift (data-dependent token shift) in a vectorized way"""
        # Original projection for K and V
        kv = self.kv_proj(x).view(B, T, 2, self.n_kv_head, self.head_dim)
        k_raw, v_raw = kv.unbind(dim=2)

        # If sequence length is 1, just return the raw projections
        if T == 1:
            return k_raw, v_raw

        # Compute shift gates for both K and V at once (more efficient)
        shift_gates = torch.sigmoid(self.kv_shift_proj(x))
        shift_gates = shift_gates.view(B, T, 2, self.n_kv_head, 1)
        key_gates, value_gates = shift_gates[:, :, 0], shift_gates[:, :, 1]

        # Vectorized computation
        k_shifted = torch.zeros_like(k_raw)
        v_shifted = torch.zeros_like(v_raw)

        # First position is unchanged
        k_shifted[:, 0] = k_raw[:, 0]
        v_shifted[:, 0] = v_raw[:, 0]

        # Use a simple recurrence relation for the rest
        # k_t = α_t * k_{t-1} + (1-α_t) * k̃_t
        for t in range(1, T):
            k_shifted[:, t] = (
                key_gates[:, t] * k_shifted[:, t - 1]
                + (1 - key_gates[:, t]) * k_raw[:, t]
            )
            v_shifted[:, t] = (
                value_gates[:, t] * v_shifted[:, t - 1]
                + (1 - value_gates[:, t]) * v_raw[:, t]
            )

        # Apply normalization to keys if needed
        if hasattr(self, "k_norm"):
            k_shifted = self.k_norm(k_shifted)

        return k_shifted, v_shifted

    def _project_output(self, y, B, T_q, C):
        """Override to add output gate and normalization"""
        y = y.transpose(1, 2).contiguous().view(B, T_q, C)

        # Apply output normalization and gating
        y = self.output_norm(y)
        y = y * torch.sigmoid(self.output_gate(y))

        # Final projection and dropout
        return self.resid_dropout(self.c_proj(y))


class DilatedAttention(Attention):  # TOOO SLOW !!
    def __init__(
        self,
        config,
    ):
        """
        Implements the dilated attention mechanism from the LongNet paper.

        Args:
            config: Configuration object with attention parameters
            segment_sizes: List of window sizes for each dilated attention
            dilation_rates: List of dilation rates corresponding to each segment size
        """
        super().__init__(config)
        assert len(config.segment_sizes) == len(config.dilation_rates), (
            "Must provide same number of segment sizes and dilation rates"
        )

        self.segment_sizes = config.segment_sizes
        self.dilation_rates = config.dilation_rates

    def _get_dilated_indices(self, seq_len, segment_size, dilation_rate, num_heads):
        """
        Generate dilated indices for all heads at once.
        Ensures output size is consistent with the input sequence length.
        """
        # Calculate how many tokens per segment after dilation
        tokens_per_segment = math.ceil(segment_size / dilation_rate)

        # Calculate number of segments
        num_segments = math.ceil(seq_len / segment_size)

        # Initialize indices for all heads
        all_indices = []
        for head in range(num_heads):
            head_indices = []
            offset = head % dilation_rate

            # Generate indices for each segment
            for seg in range(num_segments):
                start_idx = seg * segment_size
                # Generate base indices for this segment
                seg_indices = torch.arange(
                    start_idx + offset,
                    min(start_idx + segment_size, seq_len),
                    dilation_rate,
                )
                head_indices.append(seg_indices)

            # Concatenate all segment indices
            head_indices = torch.cat(head_indices)

            # Pad or truncate to match sequence length
            if len(head_indices) < seq_len:
                padding = torch.full(
                    (seq_len - len(head_indices),),
                    seq_len - 1,
                    dtype=head_indices.dtype,
                )
                head_indices = torch.cat([head_indices, padding])
            else:
                head_indices = head_indices[:seq_len]

            all_indices.append(head_indices)

        # Stack indices for all heads
        return torch.stack(all_indices)  # (num_heads, seq_len)

    def _dilate_qkv(self, qkv, segment_size, dilation_rate):
        """
        Apply dilation to query, key, or value tensor while maintaining sequence length.
        """
        batch_size, num_heads, seq_len, head_dim = qkv.shape
        indices = self._get_dilated_indices(
            seq_len, segment_size, dilation_rate, num_heads
        )
        indices = indices.to(qkv.device)

        # Expand indices for batch and head dimensions
        expanded_indices = (
            indices.unsqueeze(0).unsqueeze(-1).expand(batch_size, -1, -1, head_dim)
        )

        # Gather along sequence length dimension
        return torch.gather(qkv, 2, expanded_indices)

    def _prepare_qkv(self, q, k, v):
        """
        Prepare query, key, and value tensors for dilated attention computation.
        """
        # First apply the standard preparation from parent class
        q, k, v = super()._prepare_qkv(q, k, v)

        dilated_outputs = []

        # Process each segment size and dilation rate
        for segment_size, dilation_rate in zip(self.segment_sizes, self.dilation_rates):
            # Apply dilation to q, k, v while maintaining sequence length
            q_dilated = self._dilate_qkv(q, segment_size, dilation_rate)
            k_dilated = self._dilate_qkv(k, segment_size, dilation_rate)
            v_dilated = self._dilate_qkv(v, segment_size, dilation_rate)

            dilated_outputs.append((q_dilated, k_dilated, v_dilated))

        return dilated_outputs

    def _flash_attention(self, dilated_qkv):
        """
        Compute attention using flash attention for each dilated version.
        """
        outputs = []
        attention_weights = []

        for q, k, v in dilated_qkv:
            # Compute attention with flash attention
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0, is_causal=True
            )
            outputs.append(out)

            # Compute attention weights for dynamic weighting
            with torch.no_grad():
                attn_weights = torch.matmul(q, k.transpose(-2, -1)) * (
                    1.0 / math.sqrt(k.size(-1))
                )
                attn_weights = attn_weights.softmax(dim=-1).mean(dim=(0, 1))
                attention_weights.append(attn_weights.max().item())

        # Compute dynamic weights based on attention scores
        weights = torch.softmax(
            torch.tensor(attention_weights, device=outputs[0].device), dim=0
        )

        # Combine outputs using dynamic weights
        combined_output = sum(w * out for w, out in zip(weights, outputs))
        return combined_output

    def _manual_attention(self, dilated_qkv, T):
        """
        Compute attention manually for each dilated version.
        """
        outputs = []
        attention_weights = []

        for q, k, v in dilated_qkv:
            # Compute attention scores
            attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))

            if self.soft_cap > 0:
                attn = soft_cap(attn, self.soft_cap)

            # Create causal mask for dilated attention
            causal_mask = torch.ones_like(attn, dtype=torch.bool).triu_()
            attn = attn.masked_fill(~causal_mask, float("-inf"))

            # Compute attention weights
            attn_probs = F.softmax(attn, dim=-1)
            attn_probs = self.attn_dropout(attn_probs)

            # Compute output
            out = attn_probs @ v
            outputs.append(out)

            # Store attention weights for dynamic weighting
            with torch.no_grad():
                attention_weights.append(attn_probs.mean(dim=(0, 1)).max().item())

        # Compute dynamic weights based on attention scores
        weights = torch.softmax(
            torch.tensor(attention_weights, device=outputs[0].device), dim=0
        )

        # Combine outputs using dynamic weights
        combined_output = sum(w * out for w, out in zip(weights, outputs))
        return combined_output

    def forward(self, x, q=None, mask=None):
        """
        Forward pass for dilated attention.
        """
        B, T, C = x.size()
        T_q = q.size(1) if q is not None else T

        # Project inputs
        q = self._project_query(q if q is not None else x, B, T_q)
        k, v = self._project_kv(x, B, T)

        # Apply normalization and positional encodings if configured
        if hasattr(self, "q_norm"):
            q, k = self._apply_norm(q, k)

        if hasattr(self, "rotary"):
            q, k = self._apply_rotary(q, k, T_q, T)
        elif hasattr(self, "rel_pos_emb"):
            q, k = self._apply_relative_pos(q, k, T_q, T)

        # Prepare dilated attention inputs
        dilated_qkv = self._prepare_qkv(q, k, v)

        # Compute attention
        if self.flash and self.soft_cap == 0:
            y = self._flash_attention(dilated_qkv)
        else:
            y = self._manual_attention(dilated_qkv, T)

        # Project output
        return self._project_output(y, B, T_q, C)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=1, repeats=n_rep)"""
    bs, n_kv_heads, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, None, :, :]
        .expand(bs, n_kv_heads, n_rep, slen, head_dim)
        .reshape(bs, n_kv_heads * n_rep, slen, head_dim)
    )


def lambda_init_fn(depth):
    return 0.8 - 0.6 * math.exp(-0.3 * depth)


class MultiheadDiffAttn(nn.Module):  # OOM
    def __init__(
        self,
        config,
        depth,
    ):
        super().__init__()
        self.embed_dim = config.n_embd
        self.num_heads = config.n_head
        # num_heads set to half of Transformer's #heads
        self.num_kv_heads = (
            config.n_kv_head if config.n_kv_head is not None else self.num_heads
        )
        self.n_rep = self.num_heads // self.num_kv_heads

        self.head_dim = self.embed_dim // self.num_heads // 2
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.k_proj = nn.Linear(
            self.embed_dim, self.embed_dim // self.n_rep, bias=False
        )
        self.v_proj = nn.Linear(
            self.embed_dim, self.embed_dim // self.n_rep, bias=False
        )
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)

        self.lambda_init = lambda_init_fn(depth)
        self.lambda_q1 = nn.Parameter(
            torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1)
        )
        self.lambda_k1 = nn.Parameter(
            torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1)
        )
        self.lambda_q2 = nn.Parameter(
            torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1)
        )
        self.lambda_k2 = nn.Parameter(
            torch.zeros(self.head_dim, dtype=torch.float32).normal_(mean=0, std=0.1)
        )

        self.subln = RMSNorm(2 * self.head_dim, eps=1e-5)
        self.rotary = Rotary(self.head_dim)

        assert flash_attn_func, (
            "FlashAttention is not available. Please install it to use this module."
        )

    def forward(
        self,
        x,
        attn_mask=None,
    ):
        bsz, tgt_len, embed_dim = x.size()
        src_len = tgt_len

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(bsz, tgt_len, 2 * self.num_heads, self.head_dim)
        k = k.view(bsz, src_len, 2 * self.num_kv_heads, self.head_dim)
        v = v.view(bsz, src_len, self.num_kv_heads, 2, self.head_dim)

        cos, sin = self.rotary(q)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        q = q.reshape(bsz, tgt_len, self.num_heads, 2, self.head_dim)
        k = k.reshape(bsz, src_len, self.num_kv_heads, 2, self.head_dim)
        q1, q2 = q[:, :, :, 0], q[:, :, :, 1]
        k1, k2 = k[:, :, :, 0], k[:, :, :, 1]
        v1, v2 = v[:, :, :, 0], v[:, :, :, 1]

        attn11 = flash_attn_func(q1, k1, v1, causal=True)
        attn12 = flash_attn_func(q1, k1, v2, causal=True)
        attn1 = torch.cat([attn11, attn12], dim=-1)

        attn21 = flash_attn_func(q2, k2, v1, causal=True)
        attn22 = flash_attn_func(q2, k2, v2, causal=True)
        attn2 = torch.cat([attn21, attn22], dim=-1)

        lambda_1 = torch.exp(
            torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()
        ).type_as(q)
        lambda_2 = torch.exp(
            torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()
        ).type_as(q)
        lambda_full = lambda_1 - lambda_2 + self.lambda_init
        attn = attn1 - lambda_full * attn2

        attn = self.subln(attn)
        attn = attn * (1 - self.lambda_init)
        attn = attn.reshape(bsz, tgt_len, self.num_heads * 2 * self.head_dim)

        attn = self.out_proj(attn)
        return attn


if __name__ == "__main__":
    #
    # Testing - Forgetting Transformer Attention
    #

    # Simple configuration class for testing
    class Config:
        def __init__(self):
            # Basic model configuration
            self.n_embd = 128
            self.n_head = 4
            self.n_kv_head = 4
            self.block_size = 16
            self.dropout = 0.1
            self.bias = False
            self.use_qkv_bias = False
            self.use_soft_logit_capping = False
            self.rmsnorm_before_qk = True  # Enable for Pro version
            self.pos_encoding = None

    # Test both implementations
    config = Config()

    # Test original Forgetting Transformer
    print("\n=== Testing Forgetting Transformer ===")
    model = ForgettingAttention(config)
    batch_size, seq_length = 2, 8
    x = torch.randn(batch_size, seq_length, config.n_embd)

    with torch.no_grad():
        output = model(x)

    print(f"Output shape: {output.shape}")

    # Test Pro version
    print("\n=== Testing Forgetting Transformer Pro ===")
    pro_model = ForgettingTransformerPro(config)

    with torch.no_grad():
        pro_output = pro_model(x)

    print(f"Pro output shape: {pro_output.shape}")

    # Compare some statistics
    print("\n=== Comparison ===")
    print(f"Standard mean: {output.mean().item():.4f}, std: {output.std().item():.4f}")
    print(
        f"Pro mean: {pro_output.mean().item():.4f}, std: {pro_output.std().item():.4f}"
    )

    #
    # Testing - Multi-Token Attention
    #

    # Create a test configuration
    config = SimpleNamespace(
        n_embd=384,  # Embedding dimension
        n_head=12,  # Number of attention heads
        n_kv_head=12,  # Number of key-value heads (same as n_head for standard attention)
        block_size=1024,  # Maximum sequence length
        dropout=0.1,  # Dropout rate
        bias=False,  # Whether to include bias in linear projections
        use_qkv_bias=False,  # Whether to include bias in QKV projections
        pos_encoding="rotary",  # Position encoding type
        rope_theta=10000,  # RoPE base
        rmsnorm_before_qk=False,  # Whether to apply RMSNorm before QK projections
        use_soft_logit_capping=False,  # Soft logit capping setting
        # MTA specific parameters
        use_key_query_conv=True,  # Whether to use key-query convolution
        use_head_conv=True,  # Whether to use head convolution
        use_group_norm=True,  # Whether to use group normalization
        mta_query_kernel_size=6,  # Query dimension for convolution kernel
        mta_key_kernel_size=11,  # Key dimension for convolution kernel
        mta_head_kernel_size=2,  # Head dimension for convolution kernel
        pre_softmax_key_query=True,  # Whether to apply key-query convolution before softmax
        pre_softmax_head=False,  # Whether to apply head convolution before softmax
    )

    # Create a dummy Rotary class for testing (since it's used in parent class)
    class MockRotary(nn.Module):
        def __init__(self, dim, base=10000, seq_len=1024):
            super().__init__()
            self.base = base
            self.dim = dim
            self.inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
            t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq)
            self.register_buffer("cos", freqs.cos().float())
            self.register_buffer("sin", freqs.sin().float())

        def forward(self, x):
            return self.cos[None, : x.size(-3), None, :], self.sin[
                None, : x.size(-3), None, :
            ]

    # Create a mock apply_rotary_emb function
    def mock_apply_rotary_emb(x, cos, sin):
        # Just return x without modification for testing
        return x

    # Override the necessary methods for testing
    Attention.rotary = None
    MultiTokenAttention._apply_rotary = lambda self, q, k, T_q, T: (q, k)

    # Print test configuration
    print("Testing Multi-Token Attention with configuration:")
    for key, value in vars(config).items():
        print(f"  {key}: {value}")

    # Create model
    try:
        model = MultiTokenAttention(config)
        print("\nModel created successfully.")

        # Generate random input
        batch_size = 2
        seq_len = 16
        x = torch.randn(batch_size, seq_len, config.n_embd)

        # Forward pass
        print(f"\nRunning forward pass with input shape: {x.shape}")
        output = model(x)

        # Verify output
        print(f"Output shape: {output.shape}")
        assert output.shape == (batch_size, seq_len, config.n_embd), (
            "Output shape doesn't match input shape"
        )

        # Test with different key-query and head convolution settings
        test_configs = [
            {
                "pre_softmax_key_query": True,
                "pre_softmax_head": False,
                "label": "Pre-softmax key-query, Post-softmax head (paper's best)",
            },
            {
                "pre_softmax_key_query": False,
                "pre_softmax_head": False,
                "label": "Post-softmax key-query, Post-softmax head",
            },
            {
                "pre_softmax_key_query": True,
                "pre_softmax_head": True,
                "label": "Pre-softmax key-query, Pre-softmax head",
            },
            {
                "pre_softmax_key_query": False,
                "pre_softmax_head": True,
                "label": "Post-softmax key-query, Pre-softmax head",
            },
        ]

        print("\nTesting different convolution configurations:")
        for test_config in test_configs:
            # Update the model configuration
            model.pre_softmax_key_query = test_config["pre_softmax_key_query"]
            model.pre_softmax_head = test_config["pre_softmax_head"]

            # Forward pass
            output = model(x)
            print(f"  ✓ {test_config['label']} - Output shape: {output.shape}")

        print("\nAll tests passed successfully!")

    except Exception as e:
        print(f"\nTest failed with error: {e}")
