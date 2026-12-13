#!/usr/bin/env python3
"""WiSE-FT linear weight interpolation between a base checkpoint and an SFT checkpoint.

Computes:
    theta_alpha = (1 - alpha) * theta_base + alpha * theta_sft

Special-token exclusion:
    For token embedding tables (``transformer.wte.weight`` and ``lm_head.weight`` if
    present separately), rows listed in ``exclude_token_ids`` (default ``[1, 2]``, i.e.
    ``<|im_start|>`` and ``<|im_end|>``) are kept at 100% ``theta_sft`` so newly learned
    chat template tokens are never pulled back toward untrained base initialization.
"""
import argparse
import os
from typing import Dict, Iterable, Sequence, Tuple

import torch


DEFAULT_EXCLUDE_TOKEN_IDS: Tuple[int, ...] = (1, 2)
EMBEDDING_KEY_SUFFIXES: Tuple[str, ...] = (
    "transformer.wte.weight",
    "lm_head.weight",
)


def _strip_orig_mod(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def merge_wise_ft_state_dicts(
    base_sd: Dict[str, torch.Tensor],
    sft_sd: Dict[str, torch.Tensor],
    alpha: float,
    exclude_token_ids: Sequence[int] = DEFAULT_EXCLUDE_TOKEN_IDS,
) -> Dict[str, torch.Tensor]:
    """Linearly interpolate ``base_sd`` and ``sft_sd`` with special-token exclusion."""
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    a = float(alpha)
    base_clean = _strip_orig_mod(base_sd)
    sft_clean = _strip_orig_mod(sft_sd)

    if set(base_clean.keys()) != set(sft_clean.keys()):
        missing_in_sft = sorted(set(base_clean.keys()) - set(sft_clean.keys()))
        missing_in_base = sorted(set(sft_clean.keys()) - set(base_clean.keys()))
        raise ValueError(
            f"State dict key mismatch: missing_in_sft={missing_in_sft[:5]}, "
            f"missing_in_base={missing_in_base[:5]}"
        )

    excl = tuple(int(tid) for tid in exclude_token_ids)
    merged: Dict[str, torch.Tensor] = {}

    for key, t_sft in sft_clean.items():
        t_base = base_clean[key]
        if t_sft.shape != t_base.shape:
            raise ValueError(f"Shape mismatch on {key}: {t_base.shape} vs {t_sft.shape}")
        if not torch.is_floating_point(t_sft):
            merged[key] = t_sft.clone()
            continue

        orig_dtype = t_sft.dtype
        out = ((1.0 - a) * t_base.float() + a * t_sft.float()).to(orig_dtype)

        if excl and any(key == suf or key.endswith("." + suf) for suf in EMBEDDING_KEY_SUFFIXES):
            for tid in excl:
                if 0 <= tid < out.shape[0]:
                    out[tid] = t_sft[tid].to(orig_dtype)
        merged[key] = out

    return merged


def merge_wise_ft_checkpoints(
    base_path: str,
    sft_path: str,
    output_path: str,
    alpha: float,
    exclude_token_ids: Iterable[int] = DEFAULT_EXCLUDE_TOKEN_IDS,
) -> str:
    """Load base + SFT checkpoints on CPU, merge weights, and save a new checkpoint."""
    base_ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    sft_ckpt = torch.load(sft_path, map_location="cpu", weights_only=False)

    merged_sd = merge_wise_ft_state_dicts(
        base_ckpt["model"],
        sft_ckpt["model"],
        alpha=alpha,
        exclude_token_ids=tuple(exclude_token_ids),
    )

    out_ckpt = {
        "model": merged_sd,
        "step": sft_ckpt.get("step", 0),
        "wise_ft_alpha": float(alpha),
        "wise_ft_base": str(base_path),
        "wise_ft_sft": str(sft_path),
        "wise_ft_exclude_token_ids": [int(x) for x in exclude_token_ids],
    }
    for meta_key in ("model_config", "config", "args", "code"):
        if meta_key in sft_ckpt:
            out_ckpt[meta_key] = sft_ckpt[meta_key]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save(out_ckpt, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="WiSE-FT linear weight merge with special-token exclusion")
    parser.add_argument("--base", required=True, help="Path to base checkpoint (.pt)")
    parser.add_argument("--sft", required=True, help="Path to SFT checkpoint (.pt)")
    parser.add_argument("--alpha", type=float, required=True, help="SFT weight in [0.0, 1.0]")
    parser.add_argument("--output", required=True, help="Output merged checkpoint path (.pt)")
    parser.add_argument(
        "--exclude_token_ids",
        type=str,
        default="1,2",
        help="Comma-separated token IDs to keep at 100%% SFT in wte/lm_head (default: 1,2)",
    )
    args = parser.parse_args()
    excl = [int(x.strip()) for x in args.exclude_token_ids.split(",") if x.strip()]
    out = merge_wise_ft_checkpoints(
        base_path=args.base,
        sft_path=args.sft,
        output_path=args.output,
        alpha=args.alpha,
        exclude_token_ids=excl,
    )
    print(f"WISE_FT_SAVED: {out} (alpha={args.alpha}, exclude_token_ids={excl})")


if __name__ == "__main__":
    main()
