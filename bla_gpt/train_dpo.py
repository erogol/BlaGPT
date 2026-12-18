#!/usr/bin/env python3
"""Distributed Direct Preference Optimization (DPO) trainer for BlaGPT.

Supports:
- Precomputed reference log-probabilities (fast, low VRAM) or live frozen reference model
- Optional NLL/RPO regularization on chosen responses (``--nll_weight``)
- Prompt-masked completion log-probs computed in fp32
- ``--freeze_engram_table`` and WD=0 on embeddings/Engram/norms/biases
- Checkpoints in exact ``train_flex.py`` / ``eval_lm_harness.py`` format
- Reference log-prob precomputation mode (``--precompute_ref_only``)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_lm_harness import load_blagpt_checkpoint, strip_orig_mod_prefix
from losses import compute_dpo_loss, compute_sequence_logps
from optimizers import freeze_engram_table
from utils import get_model


def build_dpo_example_tensors(
    token_ids: Sequence[int],
    prompt_len: int,
    max_seq_len: int,
    pad_token_id: int,
    ignore_index: int = -100,
) -> Tuple[List[int], List[int]]:
    """Build shifted (input_ids, labels) for one prompt+completion sequence.

    ``token_ids`` has length L >= 2. Position t in ``input_ids = token_ids[:-1]``
    predicts ``labels[t] = token_ids[t + 1]``. Positions with ``t < prompt_len - 1``
    (predicting prompt tokens) are masked with ``ignore_index``.
    """
    ids = list(token_ids[: max_seq_len + 1])
    if len(ids) < 2:
        return [pad_token_id], [ignore_index]

    inp = ids[:-1]
    tgt = ids[1:]
    # Position t predicts token_ids[t + 1]. Completion starts at index prompt_len,
    # which is predicted at t = prompt_len - 1.
    start_pred = max(0, int(prompt_len) - 1)
    labels = [
        ignore_index if t < start_pred else int(tok)
        for t, tok in enumerate(tgt)
    ]
    return inp, labels


def collate_dpo_batch(
    examples: Sequence[Dict[str, Any]],
    max_seq_len: int,
    pad_token_id: int,
    ignore_index: int = -100,
    pad_to_multiple: int = 8,
) -> Dict[str, torch.Tensor]:
    """Pad a batch of DPO pairs into aligned chosen/rejected tensors."""
    c_inps, c_lbls = [], []
    r_inps, r_lbls = [], []
    has_ref = all(
        "ref_chosen_logp" in ex and "ref_rejected_logp" in ex for ex in examples
    )

    for ex in examples:
        plen = int(ex["prompt_len"])
        ci, cl = build_dpo_example_tensors(
            ex["chosen_ids"], plen, max_seq_len, pad_token_id, ignore_index
        )
        ri, rl = build_dpo_example_tensors(
            ex["rejected_ids"], plen, max_seq_len, pad_token_id, ignore_index
        )
        c_inps.append(ci)
        c_lbls.append(cl)
        r_inps.append(ri)
        r_lbls.append(rl)

    def _pad_group(
        inps: List[List[int]], lbls: List[List[int]], target_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = len(inps)
        x = torch.full((bsz, target_len), pad_token_id, dtype=torch.long)
        y = torch.full((bsz, target_len), ignore_index, dtype=torch.long)
        for i, (inp, lbl) in enumerate(zip(inps, lbls)):
            n = min(len(inp), target_len)
            x[i, :n] = torch.tensor(inp[:n], dtype=torch.long)
            y[i, :n] = torch.tensor(lbl[:n], dtype=torch.long)
        return x, y

    max_len = max(max(len(x) for x in c_inps), max(len(x) for x in r_inps))
    if pad_to_multiple > 1:
        max_len = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
    max_len = min(max_len, max_seq_len)

    chosen_x, chosen_y = _pad_group(c_inps, c_lbls, max_len)
    rejected_x, rejected_y = _pad_group(r_inps, r_lbls, max_len)

    batch: Dict[str, torch.Tensor] = {
        "chosen_input_ids": chosen_x,
        "chosen_labels": chosen_y,
        "rejected_input_ids": rejected_x,
        "rejected_labels": rejected_y,
    }
    if has_ref:
        batch["ref_chosen_logps"] = torch.tensor(
            [float(ex["ref_chosen_logp"]) for ex in examples], dtype=torch.float32
        )
        batch["ref_rejected_logps"] = torch.tensor(
            [float(ex["ref_rejected_logp"]) for ex in examples], dtype=torch.float32
        )
    return batch


def build_adamw_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Split trainable parameters into decay (2D trunk) and no-decay (embeddings/Engram/norms/biases)."""
    decay: List[torch.nn.Parameter] = []
    no_decay: List[torch.nn.Parameter] = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        is_no_decay = (
            p.ndim < 2
            or lname.endswith(".bias")
            or "wte" in lname
            or "wpe" in lname
            or "lm_head" in lname
            or "embed" in lname
            or "engram" in lname
            or "norm" in lname
            or getattr(p, "_no_weight_decay", False)
        )
        if is_no_decay:
            no_decay.append(p)
        else:
            decay.append(p)

    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def forward_sequence_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    autocast_dtype: Optional[torch.dtype],
    ignore_index: int = -100,
    average_log_prob: bool = False,
    return_logit_norm: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """Run BlaGPT forward and compute fp32 completion log-probabilities.

    Passes ``targets=input_ids`` so BlaGPT returns full-sequence ``[B, T, V]`` logits
    rather than last-token-only logits.
    """
    if autocast_dtype is not None and input_ids.device.type == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
            out = model(input_ids, targets=input_ids)
    else:
        out = model(input_ids, targets=input_ids)
    logits = out[0] if isinstance(out, tuple) else out
    seq_logps, valid_counts = compute_sequence_logps(
        logits, labels, ignore_index=ignore_index, average_log_prob=average_log_prob
    )
    if return_logit_norm:
        logit_norm = logits.detach().float().pow(2).mean().sqrt()
        return seq_logps, valid_counts, logit_norm
    return seq_logps, valid_counts


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, schedule: str) -> float:
    """Compute learning rate with linear warmup and cosine or linear decay to 0."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= total_steps:
        return 0.0
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    if schedule == "linear":
        return max_lr * (1.0 - progress)
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_dpo_checkpoint(
    path: str,
    raw_model: torch.nn.Module,
    model_config: Any,
    train_config: Dict[str, Any],
    step: int,
    val_loss: Optional[float] = None,
) -> None:
    """Save checkpoint in exact train_flex.py / eval_lm_harness.py format."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sd = getattr(raw_model, "_orig_mod", raw_model).state_dict()
    payload: Dict[str, Any] = {
        "step": int(step),
        "model_config": model_config.to_dict() if hasattr(model_config, "to_dict") else dict(model_config),
        "train_config": dict(train_config),
        "model": sd,
    }
    if val_loss is not None:
        payload["val_loss"] = float(val_loss)
    torch.save(payload, path)


@torch.no_grad()
def precompute_ref_logps_distributed(
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    device: str,
) -> None:
    """Precompute ref_chosen_logp and ref_rejected_logp across all ranks and write JSONL."""
    model, _, tokenizer, _ = load_blagpt_checkpoint(
        args.init_checkpoint, model_name=args.model_name, device=device, dtype=torch.float32
    )
    if args.fp32_lm_head:
        model.config.fp32_lm_head = True
    model.eval()
    pad_id = tokenizer.eos_token_id

    rows = load_jsonl(args.train_file)
    shard_indices = list(range(rank, len(rows), world_size))
    local_results: List[Tuple[int, float, float, int, int]] = []

    bsz = max(1, int(args.device_batch_size))
    t0 = time.perf_counter()
    for start in range(0, len(shard_indices), bsz):
        idx_chunk = shard_indices[start : start + bsz]
        ex_chunk = [rows[i] for i in idx_chunk]
        batch = collate_dpo_batch(
            ex_chunk, max_seq_len=args.max_seq_len, pad_token_id=pad_id
        )
        cx = batch["chosen_input_ids"].to(device)
        cy = batch["chosen_labels"].to(device)
        rx = batch["rejected_input_ids"].to(device)
        ry = batch["rejected_labels"].to(device)

        c_lp, c_cnt = forward_sequence_logps(model, cx, cy, torch.bfloat16)
        r_lp, r_cnt = forward_sequence_logps(model, rx, ry, torch.bfloat16)

        for j, orig_idx in enumerate(idx_chunk):
            local_results.append(
                (
                    orig_idx,
                    float(c_lp[j].item()),
                    float(r_lp[j].item()),
                    int(c_cnt[j].item()),
                    int(r_cnt[j].item()),
                )
            )
        if rank == 0 and ((start // bsz) % 50 == 0 or start + bsz >= len(shard_indices)):
            elapsed = time.perf_counter() - t0
            print(
                f"[precompute_ref] rank0 {min(start + bsz, len(shard_indices))}/{len(shard_indices)} "
                f"({elapsed:.1f}s)",
                flush=True,
            )

    if world_size > 1:
        gathered: List[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_results)
    else:
        gathered = [local_results]

    if rank == 0:
        merged: Dict[int, Tuple[float, float, int, int]] = {}
        for part in gathered:
            for orig_idx, clp, rlp, ccnt, rcnt in part:
                merged[orig_idx] = (clp, rlp, ccnt, rcnt)
        out_path = args.precompute_out or args.train_file
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                clp, rlp, ccnt, rcnt = merged[i]
                row["ref_chosen_logp"] = clp
                row["ref_rejected_logp"] = rlp
                row["chosen_valid_tokens"] = ccnt
                row["rejected_valid_tokens"] = rcnt
                f.write(json.dumps(row) + "\n")
        print(
            f"[precompute_ref] wrote {len(rows)} rows with ref logps to {out_path} "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )


@torch.no_grad()
def evaluate_dpo(
    model: torch.nn.Module,
    ref_model: Optional[torch.nn.Module],
    val_rows: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    pad_token_id: int,
    device: str,
    rank: int,
    world_size: int,
) -> Dict[str, float]:
    """Evaluate DPO loss, reward margin, and reward accuracy on val_rows."""
    model.eval()
    shard = val_rows[rank::world_size]
    bsz = max(1, int(args.device_batch_size))

    sums = torch.zeros(7, dtype=torch.float64, device=device)
    n_examples = 0

    for start in range(0, len(shard), bsz):
        chunk = shard[start : start + bsz]
        batch = collate_dpo_batch(
            chunk, max_seq_len=args.max_seq_len, pad_token_id=pad_token_id
        )
        cx = batch["chosen_input_ids"].to(device)
        cy = batch["chosen_labels"].to(device)
        rx = batch["rejected_input_ids"].to(device)
        ry = batch["rejected_labels"].to(device)

        p_c, c_cnt = forward_sequence_logps(model, cx, cy, torch.bfloat16)
        p_r, _ = forward_sequence_logps(model, rx, ry, torch.bfloat16)

        if "ref_chosen_logps" in batch and ref_model is None:
            r_c = batch["ref_chosen_logps"].to(device)
            r_r = batch["ref_rejected_logps"].to(device)
        else:
            assert ref_model is not None, "ref_model required when ref logps are not precomputed"
            r_c, _ = forward_sequence_logps(ref_model, cx, cy, torch.bfloat16)
            r_r, _ = forward_sequence_logps(ref_model, rx, ry, torch.bfloat16)

        metrics = compute_dpo_loss(
            p_c,
            p_r,
            r_c,
            r_r,
            beta=args.beta,
            nll_weight=args.nll_weight,
            chosen_token_counts=c_cnt,
            label_smoothing=args.label_smoothing,
        )
        k = len(chunk)
        sums[0] += float(metrics["loss"].item()) * k
        sums[1] += float(metrics["dpo_loss"].item()) * k
        sums[2] += float(metrics["nll_loss"].item()) * k
        sums[3] += float(metrics["reward_margin"].item()) * k
        sums[4] += float(metrics["reward_accuracy"].item()) * k
        sums[5] += float(metrics["kl_chosen"].item()) * k
        sums[6] += float(metrics["kl_rejected"].item()) * k
        n_examples += k

    count_t = torch.tensor([n_examples], dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(count_t, op=dist.ReduceOp.SUM)

    denom = max(1.0, float(count_t.item()))
    model.train()
    return {
        "val_loss": float(sums[0].item() / denom),
        "val_dpo_loss": float(sums[1].item() / denom),
        "val_nll_loss": float(sums[2].item() / denom),
        "val_reward_margin": float(sums[3].item() / denom),
        "val_reward_accuracy": float(sums[4].item() / denom),
        "val_kl_chosen": float(sums[5].item() / denom),
        "val_kl_rejected": float(sums[6].item() / denom),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Distributed DPO trainer for BlaGPT")
    p.add_argument("--init_checkpoint", required=True, help="Starting SFT checkpoint (.pt)")
    p.add_argument("--model_name", default="best_1b")
    p.add_argument("--train_file", required=True, help="Training pairs JSONL")
    p.add_argument("--val_file", default="", help="Optional validation pairs JSONL")
    p.add_argument("--output_dir", default="", help="Output directory for checkpoints and logs")
    p.add_argument("--precompute_ref_only", action="store_true")
    p.add_argument("--precompute_out", default="", help="Output JSONL for --precompute_ref_only")
    p.add_argument("--use_live_ref_model", action="store_true")

    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--nll_weight", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--learning_rate", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--lr_schedule", choices=("cosine", "linear"), default="cosine")
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=-1)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=0, help="Override total steps if > 0")
    p.add_argument("--global_batch_size", type=int, default=64)
    p.add_argument("--device_batch_size", type=int, default=2)
    p.add_argument("--max_seq_len", type=int, default=2048)
    p.add_argument("--freeze_engram_table", action="store_true")
    p.add_argument(
        "--fp32_lm_head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run lm_head in FP32 with autocast disabled (default True, A/B verified in T42)",
    )
    p.add_argument("--eval_every", type=int, default=25)
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--save_steps", default="", help="Comma-separated steps to save checkpoints")
    p.add_argument("--save_every", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        dist.init_process_group(backend="nccl")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cpu"

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    if args.precompute_ref_only:
        precompute_ref_logps_distributed(args, rank, world_size, device)
        if world_size > 1:
            dist.destroy_process_group()
        return

    assert args.output_dir, "--output_dir is required for training"
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "dpo_config.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2)

    # Load policy model in fp32 master weights (bf16 autocast during forward/backward)
    ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    model_config, model_cls = get_model(args.model_name)
    saved_cfg = ckpt.get("model_config") or {}
    for k, v in saved_cfg.items():
        if hasattr(model_config, k):
            setattr(model_config, k, v)
    if args.fp32_lm_head:
        model_config.fp32_lm_head = True

    raw_model = model_cls(model_config)
    raw_model.load_state_dict(strip_orig_mod_prefix(ckpt["model"]), strict=True)
    raw_model = raw_model.to(device=device, dtype=torch.float32)

    # Build tokenizer directly without double-loading checkpoint weights
    from tokenizers_config import TokenizerConfig, TokenizerWrapper

    train_cfg_prev = ckpt.get("train_config") or {}
    tok_backend = train_cfg_prev.get(
        "tokenizer_backend", getattr(model_config, "tokenizer_backend", "huggingface")
    )
    tok_name = train_cfg_prev.get(
        "tokenizer_name",
        getattr(model_config, "tokenizer_name", "HuggingFaceTB/cosmo2-tokenizer"),
    )
    tokenizer = TokenizerWrapper(TokenizerConfig(backend=tok_backend, name=tok_name))
    pad_id = tokenizer.eos_token_id
    del ckpt

    frozen_engram: List[str] = []
    if args.freeze_engram_table:
        frozen_engram = freeze_engram_table(raw_model)
        if rank == 0:
            print(f"[dpo] frozen engram params: {frozen_engram}", flush=True)

    ref_model: Optional[torch.nn.Module] = None
    if args.use_live_ref_model:
        ref_model, _, _, _ = load_blagpt_checkpoint(
            args.init_checkpoint, model_name=args.model_name, device=device, dtype=torch.float32
        )
        if args.fp32_lm_head:
            ref_model.config.fp32_lm_head = True
        for p in ref_model.parameters():
            p.requires_grad = False
        ref_model.eval()

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False)
        if world_size > 1
        else raw_model
    )

    param_groups = build_adamw_param_groups(raw_model, weight_decay=args.weight_decay)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.startswith("cuda")),
    )

    train_rows = load_jsonl(args.train_file)
    val_rows = load_jsonl(args.val_file) if args.val_file else []

    if args.global_batch_size % (args.device_batch_size * world_size) != 0:
        raise ValueError(
            f"global_batch_size={args.global_batch_size} must be divisible by "
            f"device_batch_size*world_size={args.device_batch_size * world_size}"
        )
    grad_accum = args.global_batch_size // (args.device_batch_size * world_size)
    steps_per_epoch = max(1, len(train_rows) // args.global_batch_size)
    total_steps = (
        int(args.max_steps)
        if args.max_steps > 0
        else max(1, int(round(steps_per_epoch * args.epochs)))
    )
    warmup_steps = (
        int(args.warmup_steps)
        if args.warmup_steps >= 0
        else max(1, int(round(total_steps * args.warmup_ratio)))
    )

    save_step_set = {
        int(s.strip()) for s in args.save_steps.split(",") if s.strip()
    }
    save_step_set.add(total_steps)

    train_meta = {
        "tokenizer_backend": tok_backend,
        "tokenizer_name": tok_name,
        "dpo_beta": args.beta,
        "dpo_nll_weight": args.nll_weight,
        "dpo_lr": args.learning_rate,
        "freeze_engram_table": args.freeze_engram_table,
        "fp32_lm_head": bool(args.fp32_lm_head),
    }

    if rank == 0:
        print(
            f"[dpo] train_rows={len(train_rows)} val_rows={len(val_rows)} "
            f"global_bsz={args.global_batch_size} device_bsz={args.device_batch_size} "
            f"grad_accum={grad_accum} total_steps={total_steps} warmup={warmup_steps} "
            f"beta={args.beta} nll_weight={args.nll_weight} lr={args.learning_rate} "
            f"save_steps={sorted(save_step_set)}",
            flush=True,
        )

    metrics_path = os.path.join(args.output_dir, "metrics.jsonl")

    # Step 0 validation
    if val_rows:
        v0 = evaluate_dpo(model, ref_model, val_rows, args, pad_id, device, rank, world_size)
        if rank == 0:
            rec = {"step": 0, **v0}
            print(f"[val step=0] {json.dumps(rec)}", flush=True)
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

    # Build deterministic epoch-shuffled index schedule identical across ranks
    rng = random.Random(args.seed)
    order: List[int] = []
    needed_examples = total_steps * args.global_batch_size
    while len(order) < needed_examples:
        ep_idx = list(range(len(train_rows)))
        rng.shuffle(ep_idx)
        order.extend(ep_idx)

    model.train()
    t_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        t_step = time.perf_counter()
        lr_now = get_lr(step - 1, total_steps, warmup_steps, args.learning_rate, args.lr_schedule)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        step_base = (step - 1) * args.global_batch_size

        acc_loss = 0.0
        acc_dpo = 0.0
        acc_nll = 0.0
        acc_margin = 0.0
        acc_acc = 0.0
        acc_kl_c = 0.0
        acc_kl_r = 0.0
        acc_logit_norm = 0.0

        for micro in range(grad_accum):
            m_start = step_base + (micro * world_size + rank) * args.device_batch_size
            m_indices = order[m_start : m_start + args.device_batch_size]
            ex_chunk = [train_rows[i] for i in m_indices]
            batch = collate_dpo_batch(
                ex_chunk, max_seq_len=args.max_seq_len, pad_token_id=pad_id
            )
            cx = batch["chosen_input_ids"].to(device, non_blocking=True)
            cy = batch["chosen_labels"].to(device, non_blocking=True)
            rx = batch["rejected_input_ids"].to(device, non_blocking=True)
            ry = batch["rejected_labels"].to(device, non_blocking=True)

            is_last_micro = micro == grad_accum - 1
            sync_ctx = (
                model.no_sync()
                if (world_size > 1 and not is_last_micro)
                else torch.enable_grad()
            )
            with sync_ctx:
                cat_x = torch.cat([cx, rx], dim=0)
                cat_y = torch.cat([cy, ry], dim=0)
                cat_lp, cat_cnt, cat_logit_norm = forward_sequence_logps(
                    model, cat_x, cat_y, torch.bfloat16, return_logit_norm=True
                )
                bsz_m = cx.size(0)
                p_c, p_r = cat_lp[:bsz_m], cat_lp[bsz_m:]
                c_cnt = cat_cnt[:bsz_m]

                if "ref_chosen_logps" in batch and ref_model is None:
                    r_c = batch["ref_chosen_logps"].to(device, non_blocking=True)
                    r_r = batch["ref_rejected_logps"].to(device, non_blocking=True)
                else:
                    assert ref_model is not None
                    with torch.no_grad():
                        ref_lp, _ = forward_sequence_logps(ref_model, cat_x, cat_y, torch.bfloat16)
                        r_c, r_r = ref_lp[:bsz_m], ref_lp[bsz_m:]

                out = compute_dpo_loss(
                    p_c,
                    p_r,
                    r_c,
                    r_r,
                    beta=args.beta,
                    nll_weight=args.nll_weight,
                    chosen_token_counts=c_cnt,
                    label_smoothing=args.label_smoothing,
                )
                (out["loss"] / float(grad_accum)).backward()

            acc_loss += float(out["loss"].item()) / float(grad_accum)
            acc_dpo += float(out["dpo_loss"].item()) / float(grad_accum)
            acc_nll += float(out["nll_loss"].item()) / float(grad_accum)
            acc_margin += float(out["reward_margin"].item()) / float(grad_accum)
            acc_acc += float(out["reward_accuracy"].item()) / float(grad_accum)
            acc_kl_c += float(out["kl_chosen"].item()) / float(grad_accum)
            acc_kl_r += float(out["kl_rejected"].item()) / float(grad_accum)
            acc_logit_norm += float(cat_logit_norm.item()) / float(grad_accum)

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in raw_model.parameters() if p.requires_grad],
                args.grad_clip,
            ).item()
        )
        optimizer.step()

        stat_t = torch.tensor(
            [acc_loss, acc_dpo, acc_nll, acc_margin, acc_acc, acc_kl_c, acc_kl_r, acc_logit_norm],
            dtype=torch.float64,
            device=device,
        )
        if world_size > 1:
            dist.all_reduce(stat_t, op=dist.ReduceOp.AVG)

        step_time = time.perf_counter() - t_step
        if rank == 0 and (step % args.log_every == 0 or step == total_steps):
            peak_mib = (
                torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                if torch.cuda.is_available()
                else 0.0
            )
            rec = {
                "step": step,
                "loss": round(float(stat_t[0].item()), 6),
                "dpo_loss": round(float(stat_t[1].item()), 6),
                "nll_loss": round(float(stat_t[2].item()), 6),
                "reward_margin": round(float(stat_t[3].item()), 6),
                "reward_accuracy": round(float(stat_t[4].item()), 4),
                "kl_chosen": round(float(stat_t[5].item()), 6),
                "kl_rejected": round(float(stat_t[6].item()), 6),
                "logit_norm": round(float(stat_t[7].item()), 4),
                "grad_norm": round(grad_norm, 6),
                "lr": lr_now,
                "step_time_s": round(step_time, 3),
                "peak_vram_mib": round(peak_mib, 1),
            }
            if not math.isfinite(rec["loss"]) or not math.isfinite(rec["grad_norm"]):
                raise RuntimeError(f"Non-finite loss/grad_norm at step {step}: {rec}")
            print(
                f"step {step:04d}/{total_steps:04d} | loss={rec['loss']:.4f} "
                f"dpo={rec['dpo_loss']:.4f} nll={rec['nll_loss']:.4f} "
                f"margin={rec['reward_margin']:+.4f} acc={rec['reward_accuracy']:.3f} "
                f"kl_c={rec['kl_chosen']:+.3f} kl_r={rec['kl_rejected']:+.3f} "
                f"lnorm={rec['logit_norm']:.2f} gnorm={rec['grad_norm']:.3f} "
                f"lr={lr_now:.2e} {step_time:.2f}s",
                flush=True,
            )
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

        val_loss_cur: Optional[float] = None
        if val_rows and args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
            vm = evaluate_dpo(model, ref_model, val_rows, args, pad_id, device, rank, world_size)
            val_loss_cur = vm["val_loss"]
            if rank == 0:
                vrec = {"step": step, **vm}
                print(f"[val step={step}] {json.dumps(vrec)}", flush=True)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(vrec) + "\n")

        should_save = (step in save_step_set) or (args.save_every > 0 and step % args.save_every == 0)
        if should_save:
            if world_size > 1:
                dist.barrier()
            if rank == 0:
                ckpt_path = os.path.join(args.output_dir, f"state_step{step:06d}.pt")
                save_dpo_checkpoint(
                    ckpt_path, raw_model, model_config, train_meta, step, val_loss=val_loss_cur
                )
                print(f"[dpo] saved {ckpt_path}", flush=True)
            if world_size > 1:
                dist.barrier()

    if rank == 0:
        print(f"[dpo] finished {total_steps} steps in {time.perf_counter() - t_start:.1f}s", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
