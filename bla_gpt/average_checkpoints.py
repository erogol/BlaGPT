#!/usr/bin/env python3
"""Recency-weighted (or uniform) checkpoint weight averaging for BlaGPT.

Averages floating-point tensors in float32 using user-specified weights (e.g.
``--weights 0.10,0.20,0.70``) that sum to 1.0, casts back to each tensor's
original dtype, and preserves non-floating-point buffers (such as int64
``engram.multipliers``) from the latest checkpoint.
"""
from __future__ import annotations

import argparse
import math
import os
from typing import Dict, List, Optional, Sequence

import torch


def _strip_orig_mod(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def parse_weights(weights_str: Optional[str], num_checkpoints: int) -> List[float]:
    """Parse and validate comma-separated averaging weights (must sum to 1.0)."""
    if num_checkpoints <= 0:
        raise ValueError(f"num_checkpoints must be positive, got {num_checkpoints}")
    if weights_str is None or not str(weights_str).strip():
        return [1.0 / num_checkpoints] * num_checkpoints

    parts = [p.strip() for p in str(weights_str).split(",") if p.strip()]
    if len(parts) != num_checkpoints:
        raise ValueError(
            f"Number of weights ({len(parts)}) must match number of checkpoints ({num_checkpoints})"
        )
    weights = [float(p) for p in parts]
    validate_weights(weights, num_checkpoints)
    return weights


def validate_weights(weights: Sequence[float], num_checkpoints: int) -> List[float]:
    """Validate that weights are finite, non-negative, match length, and sum to 1.0."""
    if len(weights) != num_checkpoints:
        raise ValueError(
            f"Number of weights ({len(weights)}) must match number of checkpoints ({num_checkpoints})"
        )
    out = [float(w) for w in weights]
    for w in out:
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"All weights must be finite and >= 0.0, got {weights}")
    total = sum(out)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0 (tol 1e-6), got sum={total:.8f} from {out}")
    return out


def average_state_dicts(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Compute a weighted average of model state dicts in float32.

    Non-floating-point buffers (e.g. int64 ``engram.multipliers``) and output
    dtypes are taken from the final (most recent) state dict.
    """
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    n = len(state_dicts)
    w_list = (
        [1.0 / n] * n if weights is None else validate_weights(weights, n)
    )
    clean_sds = [_strip_orig_mod(sd) for sd in state_dicts]
    ref_sd = clean_sds[-1]
    ref_keys = set(ref_sd.keys())

    for idx, sd in enumerate(clean_sds[:-1]):
        if set(sd.keys()) != ref_keys:
            missing = sorted(ref_keys - set(sd.keys()))
            extra = sorted(set(sd.keys()) - ref_keys)
            raise ValueError(
                f"State dict {idx} key mismatch vs final checkpoint: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )

    merged: Dict[str, torch.Tensor] = {}
    for key, ref_tensor in ref_sd.items():
        for idx, sd in enumerate(clean_sds[:-1]):
            if sd[key].shape != ref_tensor.shape:
                raise ValueError(
                    f"Shape mismatch on {key} at checkpoint {idx}: "
                    f"{sd[key].shape} vs {ref_tensor.shape}"
                )
        if not torch.is_floating_point(ref_tensor):
            merged[key] = ref_tensor.clone()
            continue

        acc = torch.zeros_like(ref_tensor, dtype=torch.float32)
        for sd, w in zip(clean_sds, w_list):
            if w != 0.0:
                acc.add_(sd[key].float(), alpha=w)
        merged[key] = acc.to(ref_tensor.dtype)

    return merged


def average_checkpoints(
    checkpoint_paths: Sequence[str],
    output_path: str,
    weights: Optional[Sequence[float]] = None,
) -> str:
    """Stream-average checkpoints on CPU in float32 and write the merged checkpoint."""
    paths = [str(p) for p in checkpoint_paths]
    if not paths:
        raise ValueError("checkpoint_paths must be non-empty")
    w_list = (
        [1.0 / len(paths)] * len(paths)
        if weights is None
        else validate_weights(weights, len(paths))
    )

    accumulators: Dict[str, torch.Tensor] = {}
    ref_dtypes: Dict[str, torch.dtype] = {}
    non_float_buffers: Dict[str, torch.Tensor] = {}
    expected_keys: Optional[set] = None
    last_ckpt_meta: Dict[str, object] = {}

    for idx, (path, w) in enumerate(zip(paths, w_list)):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = _strip_orig_mod(ckpt["model"])
        keys = set(sd.keys())
        if expected_keys is None:
            expected_keys = keys
            for k, t in sd.items():
                if torch.is_floating_point(t):
                    acc = torch.zeros_like(t, dtype=torch.float32)
                    if w != 0.0:
                        acc.add_(t.float(), alpha=w)
                    accumulators[k] = acc
                    ref_dtypes[k] = t.dtype
                else:
                    non_float_buffers[k] = t.clone()
        else:
            if keys != expected_keys:
                missing = sorted(expected_keys - keys)
                extra = sorted(keys - expected_keys)
                raise ValueError(
                    f"Checkpoint {idx} ({path}) key mismatch: missing={missing[:5]}, extra={extra[:5]}"
                )
            for k, t in sd.items():
                if k in accumulators:
                    if t.shape != accumulators[k].shape:
                        raise ValueError(
                            f"Shape mismatch on {k} at checkpoint {idx}: {t.shape} vs {accumulators[k].shape}"
                        )
                    if w != 0.0:
                        accumulators[k].add_(t.float(), alpha=w)
                    ref_dtypes[k] = t.dtype
                else:
                    if t.shape != non_float_buffers[k].shape:
                        raise ValueError(
                            f"Buffer shape mismatch on {k} at checkpoint {idx}: "
                            f"{t.shape} vs {non_float_buffers[k].shape}"
                        )
                    non_float_buffers[k] = t.clone()

        if idx == len(paths) - 1:
            last_ckpt_meta["step"] = ckpt.get("step", 0)
            for meta_key in ("model_config", "train_config", "config", "args", "code"):
                if meta_key in ckpt:
                    last_ckpt_meta[meta_key] = ckpt[meta_key]
        del ckpt, sd

    merged_sd: Dict[str, torch.Tensor] = {}
    for k, acc in accumulators.items():
        merged_sd[k] = acc.to(ref_dtypes[k])
    for k, buf in non_float_buffers.items():
        merged_sd[k] = buf

    out_ckpt = {
        "model": merged_sd,
        "averaged_checkpoints": paths,
        "averaged_weights": list(w_list),
        **last_ckpt_meta,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.save(out_ckpt, output_path)
    return output_path


def _expand_checkpoint_args(raw_args: Sequence[str]) -> List[str]:
    out: List[str] = []
    for item in raw_args:
        for part in item.split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recency-weighted (or uniform) BlaGPT checkpoint averaging"
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Ordered checkpoint paths (space- or comma-separated, oldest to newest)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Comma-separated weights summing to 1.0 (e.g. '0.10,0.20,0.70'); defaults to uniform",
    )
    parser.add_argument("--output", required=True, help="Output averaged checkpoint path (.pt)")
    args = parser.parse_args()

    ckpts = _expand_checkpoint_args(args.checkpoints)
    weights = parse_weights(args.weights, len(ckpts))
    out = average_checkpoints(ckpts, args.output, weights=weights)
    print(f"AVG_CKPT_SAVED: {out} (n={len(ckpts)}, weights={weights})")


if __name__ == "__main__":
    main()
