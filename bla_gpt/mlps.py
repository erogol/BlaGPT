import math

import torch
import torch.nn as nn
from torch.nn import functional as F


@torch.compile
def zeropower_via_newtonschulz5(G, steps):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T

    # Ensure spectral norm is at most 1
    X = X / (X.norm() + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.T
        B = (
            b * A + c * A @ A
        )  # adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X

    if G.size(0) > G.size(1):
        X = X.T
    return X


def semi_orthogonal_init(dim_in, dim_out, steps=5):
    # Support meta-device instantiation without materializing weights, and CPU fallback when CUDA is unavailable.
    if torch.empty(0).device.type == "meta":
        return torch.empty(dim_out, dim_in, device="meta")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # default pytorch linear layer init
    weight = (1 / dim_in) ** 0.5 * (
        2 * (torch.rand(dim_out, dim_in, device=device)) - 1.0
    )

    w_std = weight.std(dim=0).mean()
    weight = zeropower_via_newtonschulz5(weight, steps=steps)
    weight *= w_std / weight.std(dim=0).mean().add_(1e-8)
    return weight.float()


def tapered_mlp_dims(base_d_ff, n_layer, multiple=64):
    """Per-layer MLP intermediate widths under a cosine taper.

    Tapered Language Models (Bayat, Behrouz & Courville 2026, arXiv:2606.23670):
    earlier layers get more MLP capacity, later layers less, under a fixed total
    budget. Paper Eq. 5 cosine schedule with the default d_start/d_end = 1.5/0.5
    endpoints:

        d_ff(l) = base_d_ff * (1 + 0.5 * cos(pi * l / (L - 1)))

    Widths are snapped to the repo's width-alignment granularity (``multiple``,
    64 as used for vocab/embedding sizing) and interior layers are nudged in
    ``multiple``-sized steps so the aggregate equals n_layer * base_d_ff exactly
    (paper Eq. 7) while staying monotonically non-increasing.
    """
    L = int(n_layer)
    base_d_ff = int(base_d_ff)
    if L <= 1:
        return [base_d_ff]
    target = base_d_ff * L
    if target % multiple != 0:
        raise ValueError(
            "n_layer*base_d_ff (%d) must be a multiple of %d" % (target, multiple)
        )

    def _snap(x):
        return int(round(x / multiple)) * multiple

    raw = [base_d_ff * (1.0 + 0.5 * math.cos(math.pi * l / (L - 1))) for l in range(L)]
    dims = [_snap(r) for r in raw]
    # Pin endpoints exactly to the aligned d_start / d_end (paper fixes the ends).
    dims[0] = _snap(1.5 * base_d_ff)
    dims[-1] = _snap(0.5 * base_d_ff)
    # Cosine schedule is non-increasing; keep it so after snapping.
    for l in range(1, L):
        if dims[l] > dims[l - 1]:
            dims[l] = dims[l - 1]
    # Nudge interior widths in `multiple` steps to hit the exact budget while
    # preserving monotone non-increasing order and the pinned endpoints.
    guard = 0
    while sum(dims) != target:
        guard += 1
        if guard > 100000:
            raise RuntimeError("tapered_mlp_dims failed to converge")
        if target - sum(dims) > 0:
            cand = [l for l in range(1, L - 1) if dims[l] + multiple <= dims[l - 1]]
            if not cand:
                raise RuntimeError("tapered_mlp_dims: no feasible layer to grow")
            l = max(cand, key=lambda i: raw[i] - dims[i])
            dims[l] += multiple
        else:
            cand = [l for l in range(1, L - 1)
                    if dims[l] - multiple >= dims[l + 1] and dims[l] - multiple > 0]
            if not cand:
                raise RuntimeError("tapered_mlp_dims: no feasible layer to shrink")
            l = max(cand, key=lambda i: dims[i] - raw[i])
            dims[l] -= multiple
    return dims


class Primer_MLP(nn.Module):
    # from 🎩 https://gist.github.com/tysam-code/b3519fd58ce5c94d1016c8903e50736d
    def __init__(self, config, ff_dim=None):
        super().__init__()
        expand = getattr(config, "mlp_expand", 4)
        expand_dim = expand * config.n_embd if ff_dim is None else int(ff_dim)
        self.c_fc_scale = nn.Parameter(torch.ones(config.n_embd))
        self.c_fc = nn.Parameter(semi_orthogonal_init(config.n_embd, expand_dim))
        self.c_proj = nn.Parameter(torch.zeros(config.n_embd, expand_dim))
        self.c_proj_scale = nn.Parameter(torch.ones(config.n_embd))

    def forward(self, x, **kwargs):
        mod = getattr(self, "_lattice_mod", None)
        if mod is not None and mod.film_impl == "bf16cat":
            # F107d: shift folded into the c_fc matmul (no (B, T, ff) beta tensor).
            r_hat = self._lattice_holder[self._lattice_key]
            w = torch.cat([self.c_fc * self.c_fc_scale.unsqueeze(0), mod.mlp_beta.weight], dim=1)
            x = F.linear(torch.cat([x, r_hat.type_as(x)], dim=-1), w.type_as(x))
            mod = None
        else:
            x = F.linear(
                x, (self.c_fc * self.c_fc_scale.unsqueeze(0)).type_as(x)
            )  # fuse weight & weight_scale mults
        if mod is not None:  # F107: Lattice shift of the pre-activation
            x = mod.mlp_shift(x, self._lattice_holder[self._lattice_key])
        x = F.relu(
            x
        ).square()  # https://arxiv.org/abs/2109.08668v2; ~1-2% better than GELU; suggested by @SKYLINEZ007 and @Grad62304977
        x = F.linear(x, (self.c_proj_scale.unsqueeze(1) * self.c_proj).type_as(x))
        return x


class MLP(nn.Module):
    def __init__(self, config, ff_dim=None):
        super().__init__()
        hidden_dim = 4 * config.n_embd if ff_dim is None else int(ff_dim)
        self.c_fc = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, **kwargs):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class GeGLU_MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_gate = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, **kwargs):
        gate = self.c_gate(x)
        x = self.c_fc(x)
        x = F.gelu(gate) * x
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class SwiGLU_MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_gate = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, **kwargs):
        gate = self.c_gate(x)
        x = self.c_fc(x)
        x = F.silu(gate) * x
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Negout_MLP(nn.Module):
    def __init__(self, config):
        """Negout MLP
        I developed Negout when I was a child
        """
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_fc_neg = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, **kwargs):
        pos = self.c_fc(x)
        neg = self.c_fc_neg(x)
        x = torch.where(neg > pos, -neg, pos)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Maxout_MLP(nn.Module):
    def __init__(self, config):
        """Maxout MLP implementation
        Uses maxout activation function that takes the maximum value
        across multiple linear transformations
        """
        super().__init__()
        self.num_pieces = 2  # number of pieces for maxout

        # Create multiple linear layers for maxout
        self.c_fc = nn.ModuleList(
            [
                nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
                for _ in range(self.num_pieces)
            ]
        )

        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, **kwargs):
        # Apply each linear transformation
        pieces = [fc(x) for fc in self.c_fc]

        # Stack the pieces and take maximum along the pieces dimension
        x = torch.stack(pieces, dim=-1)
        x = torch.max(x, dim=-1)[0]

        # Project back to original dimension and apply dropout
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class PolyReLU(nn.Module):
    """PolyReLU activation function: Σᵢ aᵢ ReLU^i(x)
    
    Type I PolyCom where the function is applied first, then raised to powers:
    PolyReLU(x) = a₁*ReLU(x) + a₂*ReLU²(x) + a₃*ReLU³(x) + ...
    """
    def __init__(self, order=3):
        super().__init__()
        self.order = order
        # Initialize coefficients: aᵢ = 1/order for i=1,2,...,order and a₀ = 0
        coeffs = torch.zeros(order + 1)
        coeffs[1:] = 1.0 / order  # a₁, a₂, ..., a_order = 1/order
        coeffs[0] = 0.0  # a₀ = 0
        self.coefficients = nn.Parameter(coeffs)
    
    def forward(self, x):
        # Start with zero (a₀ term is always 0 but kept for completeness)
        result = self.coefficients[0] * torch.zeros_like(x)
        
        # Compute ReLU(x) once and reuse
        relu_x = F.relu(x)
        
        # Add terms: a₁*ReLU(x) + a₂*ReLU²(x) + ...
        power = relu_x
        for i in range(1, self.order + 1):
            result = result + self.coefficients[i] * power
            if i < self.order:  # Don't compute unnecessary power for last iteration
                power = power * relu_x
                
        return result


class PolyNorm(nn.Module):
    """PolyNorm activation function: Σᵢ aᵢ * xᵢ / ||xᵢ||₂
    
    Type II PolyCom where input is raised to powers first, then normalized:
    PolyNorm(x) = a₁*x¹/||x¹||₂ + a₂*x²/||x²||₂ + a₃*x³/||x³||₂ + ...
    """
    def __init__(self, order=3):
        super().__init__()
        self.order = order
        # Initialize coefficients: aᵢ = 1/order for i=1,2,...,order and a₀ = 0
        coeffs = torch.zeros(order + 1)
        coeffs[1:] = 1.0 / order  # a₁, a₂, ..., a_order = 1/order
        coeffs[0] = 0.0  # a₀ = 0
        self.coefficients = nn.Parameter(coeffs)
        self.eps = 1e-8  # Small epsilon to avoid division by zero
    
    def forward(self, x):
        # Start with zero (a₀ term is always 0 but kept for completeness)
        result = self.coefficients[0] * torch.zeros_like(x)
        
        # Add terms: a₁*x/||x||₂ + a₂*x²/||x²||₂ + ...
        power = x
        for i in range(1, self.order + 1):
            # Compute L2 norm along the last dimension and add epsilon for stability
            norm = torch.norm(power, p=2, dim=-1, keepdim=True) + self.eps
            normalized_power = power / norm
            result = result + self.coefficients[i] * normalized_power
            
            if i < self.order:  # Don't compute unnecessary power for last iteration
                power = power * x
                
        return result


class PolyReLU_MLP(nn.Module):
    """MLP using PolyReLU activation function"""
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.polyrelu = PolyReLU(order=getattr(config, 'polycom_order', 3))
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, **kwargs):
        x = self.c_fc(x)
        x = self.polyrelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class PolyNorm_MLP(nn.Module):
    """MLP using PolyNorm activation function"""
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.polynorm = PolyNorm(order=getattr(config, 'polycom_order', 3))
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, **kwargs):
        x = self.c_fc(x)
        x = self.polynorm(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class STEM_MLP(nn.Module):
    """STEM: Scaling Transformers with Embedding Modules

    Replaces up-projection with token-indexed embedding table while keeping
    gate and down projections. Based on https://arxiv.org/abs/2601.10639
    """
    def __init__(self, config):
        super().__init__()
        # Gate projection (context-dependent) - KEPT
        self.c_gate = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)

        # STEM embedding table - REPLACES up projection
        self.stem_embedding = nn.Embedding(config.vocab_size, 4 * config.n_embd)

        # Down projection - KEPT
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, **kwargs):
        """
        Args:
            x: [B, T, n_embd] hidden states
            **kwargs: Must contain 'token_ids' [B, T] token IDs (REQUIRED for STEM)
        """
        token_ids = kwargs.get('token_ids')
        if token_ids is None:
            raise ValueError("STEM_MLP requires token_ids in kwargs")

        # Context-dependent gate: SiLU(W_gate @ x)
        gate = F.silu(self.c_gate(x))

        # Token-dependent up: embedding lookup
        up = self.stem_embedding(token_ids)

        # Gated multiplication
        x = gate * up

        # Down projection
        x = self.c_proj(x)
        x = self.dropout(x)

        return x
