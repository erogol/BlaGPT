#!/usr/bin/env python3
"""M3: falcon_scan against a plain token loop written from the plan equations (fp64, CPU)."""
import sys

import torch

sys.path.insert(0, "/opt/worktrees/blagpt-falcon-t45/bla_gpt")
from falcon import falcon_scan  # noqa: E402


def loop(q, k, v, beta, lam_bar, shift: bool, regression: bool) -> torch.Tensor:
    B, H, T, d = k.shape
    group = q.shape[1] // H
    out = q.new_zeros(B, q.shape[1], T, v.shape[-1])
    for b in range(B):
        for h in range(H):
            S = k.new_zeros(d, v.shape[-1])
            for t in range(T):
                if t > 0:
                    x = k[b, h, t - 1] if shift else k[b, h, t]
                    e = x @ x
                    lam = lam_bar[b, h, t] * e
                    eta = beta[b, h, t] / (e + lam + 1e-6)
                    target = v[b, h, t] - (S.T @ x if regression else 0)
                    S = (1 - eta * lam) * S + eta * torch.outer(x, target)
                for g in range(group):
                    out[b, h * group + g, t] = S.T @ q[b, h * group + g, t]
    return out


torch.manual_seed(0)
B, H, T, d, dv = 2, 2, 41, 6, 5
q = torch.randn(B, 2 * H, T, d, dtype=torch.float64)
k = torch.randn(B, H, T, d, dtype=torch.float64)
v = torch.randn(B, H, T, dv, dtype=torch.float64)
beta = 2 * torch.rand(B, H, T, dtype=torch.float64)
lam = torch.rand(B, H, T, dtype=torch.float64)
for shift in (False, True):
    for regression in (False, True):
        ref = loop(q, k, v, beta, lam, shift, regression)
        for chunk in (1, 7, 128):
            out, _ = falcon_scan(q, k, v, beta, lam, shift=shift, regression=regression, chunk_size=chunk)
            print(f"shift={shift} regression={regression} chunk={chunk} maxerr={(out - ref).abs().max():.2e}")
