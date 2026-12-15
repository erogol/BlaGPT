#!/usr/bin/env python3
"""Hybrid ridge_scale + FVT BlaGPT (cosmo2) -> Qwen3 tokenizer-swap checkpoint converter.

Implements the T23-verified 151,936 x 2,048 embedding transfer:
  1. Exact byte-match tokens (39,234): exact copy from BlaGPT wte.weight.
  2. Non-shared valid UTF-8 tokens (~112k): closed-form Ridge regression (lam=10.0)
     fitted on all shared tokens with Frobenius norm rescaling (norm_ratio = 1.000).
  3. Non-UTF-8 partial byte tokens: FVT greedy longest-prefix byte-piece average.
  4. Special tokens: copy BlaGPT <|endoftext|> (0), <|im_start|> (1), <|im_end|> (2)
     to Qwen3 IDs 151643, 151644, 151645.
  5. Padded/remaining rows (e.g. 151646..151935): ridge_scale when Qwen3 row is
     non-zero, otherwise mean of BlaGPT wte.weight.
  6. Reset the 503M Engram 3-gram embedding table (245,760 x 2,048) to MinimalEngram
     standard zero-init so step-0 representations remain unperturbed and fresh Qwen3
     3-gram hashes learn cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


QWEN3_VOCAB_SIZE = 151936
DEFAULT_COSMO2_TOKENIZER = "HuggingFaceTB/cosmo2-tokenizer"
DEFAULT_QWEN3_TOKENIZER = "Qwen/Qwen3-8B"
DEFAULT_QWEN3_EMBED_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_SPECIAL_TOKEN_MAP = {
    0: 151643,  # <|endoftext|>
    1: 151644,  # <|im_start|>
    2: 151645,  # <|im_end|>
}


def gpt2_unicode_to_bytes() -> Dict[str, int]:
    """Exact inverse of GPT-2 byte-level BPE unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def vocab_to_raw_bytes(tok: Any) -> Dict[bytes, int]:
    """Map exact raw byte sequence -> token_id for all non-special BPE tokens."""
    u2b = gpt2_unicode_to_bytes()
    special = set(getattr(tok, "all_special_tokens", []) or [])
    vocab = tok.get_vocab()
    out: Dict[bytes, int] = {}
    for token_str, tid in vocab.items():
        if token_str in special:
            continue
        try:
            b = bytes(u2b[ch] for ch in token_str)
            out[b] = int(tid)
        except KeyError:
            continue
    return out


def fit_ridge(
    x_tr: np.ndarray, y_tr: np.ndarray, lam: float = 10.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered closed-form Ridge regression Y ~ (X - mu_x) W + mu_y in float64."""
    x_f64 = np.asarray(x_tr, dtype=np.float64)
    y_f64 = np.asarray(y_tr, dtype=np.float64)
    mu_x = x_f64.mean(axis=0, keepdims=True)
    mu_y = y_f64.mean(axis=0, keepdims=True)
    xc = x_f64 - mu_x
    yc = y_f64 - mu_y
    d_in = xc.shape[1]
    xtx = xc.T @ xc + float(lam) * np.eye(d_in, dtype=np.float64)
    xty = xc.T @ yc
    w = np.linalg.solve(xtx, xty)
    return w, mu_x, mu_y


def apply_ridge(
    x: np.ndarray, w: np.ndarray, mu_x: np.ndarray, mu_y: np.ndarray
) -> np.ndarray:
    """Apply fitted centered Ridge regression."""
    x_f64 = np.asarray(x, dtype=np.float64)
    return (x_f64 - mu_x) @ w + mu_y


def fvt_subword_embed(
    raw_bytes: bytes,
    cosmo_b2id: Dict[bytes, int],
    wte_blagpt: np.ndarray,
    exclude_exact: bool = False,
) -> np.ndarray:
    """Greedy longest-prefix byte-piece average in BlaGPT (cosmo2) embedding space."""
    n = len(raw_bytes)
    ids = []
    pos = 0
    while pos < n:
        matched_id = None
        max_end = n - 1 if (exclude_exact and pos == 0) else n
        for end in range(max_end, pos, -1):
            piece = raw_bytes[pos:end]
            tid = cosmo_b2id.get(piece)
            if tid is not None:
                matched_id = tid
                pos = end
                break
        if matched_id is None:
            single = raw_bytes[pos : pos + 1]
            matched_id = cosmo_b2id.get(single, 0)
            pos += 1
        ids.append(matched_id)
    return wte_blagpt[ids].mean(axis=0)


def _is_valid_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def build_hybrid_qwen3_embeddings(
    wte_blagpt: np.ndarray,
    wte_qwen3: np.ndarray,
    cosmo_b2id: Dict[bytes, int],
    qwen_b2id: Dict[bytes, int],
    target_vocab_size: int = QWEN3_VOCAB_SIZE,
    ridge_lam: float = 10.0,
    special_token_map: Optional[Dict[int, int]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build hybrid (target_vocab_size, D_blagpt) embedding matrix.

    Returns:
        ``(new_wte_float32, stats)``
    """
    if special_token_map is None:
        special_token_map = dict(DEFAULT_SPECIAL_TOKEN_MAP)

    w_bla = np.asarray(wte_blagpt, dtype=np.float64)
    w_qwen = np.asarray(wte_qwen3, dtype=np.float64)
    d_out = w_bla.shape[1]

    if w_qwen.shape[0] < target_vocab_size:
        raise ValueError(
            f"wte_qwen3 rows ({w_qwen.shape[0]}) < target_vocab_size ({target_vocab_size})"
        )

    shared_bytes = sorted(set(cosmo_b2id.keys()) & set(qwen_b2id.keys()))
    only_qwen_bytes = sorted(set(qwen_b2id.keys()) - set(cosmo_b2id.keys()))
    if not shared_bytes:
        raise ValueError("No exact byte-match tokens found between source and target vocabularies")

    cosmo_shared_ids = np.array([cosmo_b2id[b] for b in shared_bytes], dtype=np.int64)
    qwen_shared_ids = np.array([qwen_b2id[b] for b in shared_bytes], dtype=np.int64)

    x_shared = w_qwen[qwen_shared_ids]
    y_shared = w_bla[cosmo_shared_ids]

    w_ridge, mu_x, mu_y = fit_ridge(x_shared, y_shared, lam=ridge_lam)
    yhat_shared = apply_ridge(x_shared, w_ridge, mu_x, mu_y)
    frob_scale = float(
        np.linalg.norm(y_shared) / (np.linalg.norm(yhat_shared) + 1e-12)
    )

    new_wte = np.empty((target_vocab_size, d_out), dtype=np.float64)
    filled = np.zeros(target_vocab_size, dtype=bool)

    # 1. Exact byte-match copy
    new_wte[qwen_shared_ids] = y_shared
    filled[qwen_shared_ids] = True

    # 2. Non-shared Qwen3 BPE tokens: ridge_scale for valid UTF-8, FVT for partial bytes
    utf8_qids = []
    non_utf8_bytes = []
    non_utf8_qids = []
    for b in only_qwen_bytes:
        qid = qwen_b2id[b]
        if qid >= target_vocab_size:
            continue
        if _is_valid_utf8(b):
            utf8_qids.append(qid)
        else:
            non_utf8_bytes.append(b)
            non_utf8_qids.append(qid)

    if utf8_qids:
        utf8_arr = np.array(utf8_qids, dtype=np.int64)
        pred_utf8 = apply_ridge(w_qwen[utf8_arr], w_ridge, mu_x, mu_y) * frob_scale
        new_wte[utf8_arr] = pred_utf8
        filled[utf8_arr] = True

    if non_utf8_qids:
        for b, qid in zip(non_utf8_bytes, non_utf8_qids):
            new_wte[qid] = fvt_subword_embed(b, cosmo_b2id, w_bla, exclude_exact=False)
            filled[qid] = True

    # 3. Special token exact copies (e.g. <|endoftext|>, <|im_start|>, <|im_end|>)
    special_copied = 0
    for src_id, dst_id in special_token_map.items():
        if 0 <= src_id < w_bla.shape[0] and 0 <= dst_id < target_vocab_size:
            new_wte[dst_id] = w_bla[src_id]
            filled[dst_id] = True
            special_copied += 1

    # 4. Remaining/padded rows: ridge_scale if Qwen3 row is non-zero, else BlaGPT mean
    remaining_ids = np.where(~filled)[0]
    bla_mean = w_bla.mean(axis=0)
    remaining_ridge = 0
    remaining_mean = 0
    if len(remaining_ids) > 0:
        q_rem = w_qwen[remaining_ids]
        q_norms = np.linalg.norm(q_rem, axis=1)
        nonzero_mask = q_norms > 1e-8
        if np.any(nonzero_mask):
            nz_ids = remaining_ids[nonzero_mask]
            new_wte[nz_ids] = (
                apply_ridge(w_qwen[nz_ids], w_ridge, mu_x, mu_y) * frob_scale
            )
            remaining_ridge = int(len(nz_ids))
        if np.any(~nonzero_mask):
            z_ids = remaining_ids[~nonzero_mask]
            new_wte[z_ids] = bla_mean
            remaining_mean = int(len(z_ids))
        filled[remaining_ids] = True

    assert bool(np.all(filled)), "Unfilled rows remain in hybrid embedding matrix"
    assert bool(np.all(np.isfinite(new_wte))), "Non-finite values in hybrid embedding matrix"

    shared_norm_mean = float(np.mean(np.linalg.norm(y_shared, axis=1)))
    pred_shared_scaled = yhat_shared * frob_scale
    ridge_norm_ratio = float(
        np.linalg.norm(pred_shared_scaled) / (np.linalg.norm(y_shared) + 1e-12)
    )
    new_norm_mean = float(np.mean(np.linalg.norm(new_wte, axis=1)))

    stats = {
        "target_vocab_size": int(target_vocab_size),
        "embed_dim": int(d_out),
        "exact_copy_count": int(len(shared_bytes)),
        "ridge_scale_utf8_count": int(len(utf8_qids)),
        "fvt_non_utf8_count": int(len(non_utf8_qids)),
        "special_copied_count": int(special_copied),
        "remaining_ridge_count": int(remaining_ridge),
        "remaining_mean_count": int(remaining_mean),
        "ridge_lambda": float(ridge_lam),
        "frob_scale": round(frob_scale, 6),
        "shared_ridge_norm_ratio": round(ridge_norm_ratio, 6),
        "blagpt_shared_mean_row_norm": round(shared_norm_mean, 6),
        "new_wte_mean_row_norm": round(new_norm_mean, 6),
    }
    return new_wte.astype(np.float32), stats


def load_qwen3_embed_weight(model_id: str = DEFAULT_QWEN3_EMBED_MODEL) -> torch.Tensor:
    """Load ONLY model.embed_tokens.weight from a HuggingFace Qwen3 checkpoint."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    index_path = hf_hub_download(model_id, "model.safetensors.index.json")
    with open(index_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    shard_file = index["weight_map"]["model.embed_tokens.weight"]
    shard_path = hf_hub_download(model_id, shard_file)
    with safe_open(shard_path, framework="pt", device="cpu") as sf:
        return sf.get_tensor("model.embed_tokens.weight").float()


def convert_checkpoint(
    src_ckpt_path: str,
    out_ckpt_path: str,
    cosmo_tokenizer_id: str = DEFAULT_COSMO2_TOKENIZER,
    qwen_tokenizer_id: str = DEFAULT_QWEN3_TOKENIZER,
    qwen_embed_model_id: str = DEFAULT_QWEN3_EMBED_MODEL,
    target_vocab_size: int = QWEN3_VOCAB_SIZE,
    ridge_lam: float = 10.0,
    reset_engram: bool = True,
) -> Dict[str, Any]:
    """Convert a BlaGPT (cosmo2) checkpoint to Qwen3 tokenizer (151,936 vocab)."""
    from transformers import AutoTokenizer

    t0 = time.time()
    print(f"[convert] Loading source checkpoint: {src_ckpt_path}", flush=True)
    ckpt = torch.load(src_ckpt_path, map_location="cpu", weights_only=False)

    raw_sd = ckpt["model"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in raw_sd.items()}

    if "transformer.wte.weight" not in sd:
        raise KeyError("transformer.wte.weight not found in source checkpoint")
    wte_src = sd["transformer.wte.weight"]
    src_dtype = wte_src.dtype

    print(f"[convert] Loading tokenizers: {cosmo_tokenizer_id} -> {qwen_tokenizer_id}", flush=True)
    cosmo_tok = AutoTokenizer.from_pretrained(cosmo_tokenizer_id)
    qwen_tok = AutoTokenizer.from_pretrained(qwen_tokenizer_id)
    cosmo_b2id = vocab_to_raw_bytes(cosmo_tok)
    qwen_b2id = vocab_to_raw_bytes(qwen_tok)

    print(f"[convert] Loading Qwen3 embed_tokens.weight from {qwen_embed_model_id}", flush=True)
    wte_qwen3 = load_qwen3_embed_weight(qwen_embed_model_id)

    new_wte_np, stats = build_hybrid_qwen3_embeddings(
        wte_blagpt=wte_src.float().numpy(),
        wte_qwen3=wte_qwen3.float().numpy(),
        cosmo_b2id=cosmo_b2id,
        qwen_b2id=qwen_b2id,
        target_vocab_size=target_vocab_size,
        ridge_lam=ridge_lam,
    )
    new_wte_t = torch.from_numpy(new_wte_np).to(dtype=src_dtype)

    sd["transformer.wte.weight"] = new_wte_t
    if "lm_head.weight" in sd:
        sd["lm_head.weight"] = new_wte_t

    engram_table_size = 0
    engram_reset_keys = []
    if reset_engram:
        for k, v in list(sd.items()):
            if "engram" in k and ("embedding.weight" in k or "ngram_embed" in k):
                engram_table_size = int(v.shape[0])
                sd[k] = torch.zeros_like(v)
                engram_reset_keys.append(k)
    else:
        for k, v in sd.items():
            if "engram" in k and ("embedding.weight" in k or "ngram_embed" in k):
                engram_table_size = int(v.shape[0])

    model_cfg = dict(ckpt.get("model_config") or {})
    model_cfg["vocab_size"] = int(target_vocab_size)
    if engram_table_size > 0:
        model_cfg["engram_table_size"] = int(engram_table_size)
    model_cfg["tokenizer_backend"] = "huggingface"
    model_cfg["tokenizer_name"] = qwen_tokenizer_id

    train_cfg = dict(ckpt.get("train_config") or {})
    train_cfg["tokenizer_backend"] = "huggingface"
    train_cfg["tokenizer_name"] = qwen_tokenizer_id

    out_ckpt = {
        "model": sd,
        "model_config": model_cfg,
        "train_config": train_cfg,
        "step": 0,
        "source_checkpoint": str(src_ckpt_path),
        "source_step": int(ckpt.get("step", 0)),
        "tokenizer_swap_stats": {
            **stats,
            "engram_table_size": int(engram_table_size),
            "engram_reset_keys": engram_reset_keys,
            "qwen_embed_model_id": qwen_embed_model_id,
            "qwen_tokenizer_id": qwen_tokenizer_id,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt_path)), exist_ok=True)
    tmp_path = out_ckpt_path + ".tmp"
    torch.save(out_ckpt, tmp_path)
    os.replace(tmp_path, out_ckpt_path)

    elapsed = round(time.time() - t0, 2)
    out_stats = {
        **out_ckpt["tokenizer_swap_stats"],
        "output_path": out_ckpt_path,
        "elapsed_sec": elapsed,
    }
    print(f"[convert] Saved {out_ckpt_path} in {elapsed:.1f}s: {json.dumps(out_stats)}", flush=True)
    return out_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert BlaGPT cosmo2 checkpoint to Qwen3 tokenizer")
    parser.add_argument("--src", type=str, required=True, help="Path to source BlaGPT state_step*.pt")
    parser.add_argument("--out", type=str, required=True, help="Output path for converted checkpoint")
    parser.add_argument("--cosmo_tokenizer", type=str, default=DEFAULT_COSMO2_TOKENIZER)
    parser.add_argument("--qwen_tokenizer", type=str, default=DEFAULT_QWEN3_TOKENIZER)
    parser.add_argument("--qwen_embed_model", type=str, default=DEFAULT_QWEN3_EMBED_MODEL)
    parser.add_argument("--target_vocab_size", type=int, default=QWEN3_VOCAB_SIZE)
    parser.add_argument("--ridge_lam", type=float, default=10.0)
    parser.add_argument("--no_reset_engram", action="store_true")
    parser.add_argument("--stats_json", type=str, default=None)
    args = parser.parse_args()

    stats = convert_checkpoint(
        src_ckpt_path=args.src,
        out_ckpt_path=args.out,
        cosmo_tokenizer_id=args.cosmo_tokenizer,
        qwen_tokenizer_id=args.qwen_tokenizer,
        qwen_embed_model_id=args.qwen_embed_model,
        target_vocab_size=args.target_vocab_size,
        ridge_lam=args.ridge_lam,
        reset_engram=not args.no_reset_engram,
    )
    if args.stats_json:
        with open(args.stats_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
