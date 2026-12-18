#!/usr/bin/env python3
"""Distributed Online GRPO / RLVR trainer for BlaGPT.

Uses BlaGPT's Stage 3 KV cache for on-policy rollout generation with per-token
``log q_kv_cache`` recording (POSTTRAINING 2.6), programmatic verifiable rewards
(math, constraints, sandboxed Python unit tests, BlaGPT identity), group-relative
advantages, unbiased k3 KL penalty against a frozen reference policy, optional
``--fp32_lm_head`` (POSTTRAINING 2.7), and optional detached per-token TIS
(``--tis_cap``, POSTTRAINING 2.8).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_lm_harness import load_blagpt_checkpoint, strip_orig_mod_prefix
from optimizers import freeze_engram_table
from rl_utils import (
    compute_group_advantages,
    compute_grpo_loss,
    compute_logp_mismatch_stats,
    compute_token_logps,
    generate_batch_cached_with_logp,
)
from train_dpo import build_adamw_param_groups, get_lr, load_jsonl, save_dpo_checkpoint
from utils import get_model


# ---------------------------------------------------------------------------
# Verifiable reward functions (exact parity with T38 programmatic verifiers)
# ---------------------------------------------------------------------------

def is_degenerate(comp_ids: Sequence[int], text: str, min_tokens: int = 8) -> bool:
    n = len(comp_ids)
    if n < min_tokens or len(text.strip()) < 6:
        return True
    if "\ufffd" in text:
        return True
    if n >= 64:
        if len(set(comp_ids)) / float(n) < 0.25:
            return True
        grams = [tuple(comp_ids[i : i + 4]) for i in range(n - 3)]
        if grams and Counter(grams).most_common(1)[0][1] / float(len(grams)) > 0.25:
            return True
    return False


def verify_constraint(vtype: str, varg: str, text: str) -> bool:
    t = text.strip()
    if len(t) < 15:
        return False
    if vtype == "no_comma":
        return ("," not in t) and (len(t.split()) >= 18)
    if vtype == "english_lowercase":
        return (t == t.lower()) and any(c.isalpha() for c in t) and (len(t.split()) >= 15)
    if vtype == "english_capital":
        return (t == t.upper()) and any(c.isalpha() for c in t) and (len(t.split()) >= 15)
    if vtype == "repeat_prompt":
        core = varg.strip()
        return t.lower().startswith(core.lower()) and (len(t) > len(core) + 25)
    if vtype == "title":
        return bool(re.search(r"<<[^<>\n]{2,100}>>", t))
    if vtype == "postscript":
        return bool(re.search(r"(?:^|\n)\s*P\.?\s*S\.?", t, re.IGNORECASE))
    if vtype == "bullets_exact":
        n_req = int(varg)
        bullets = [ln for ln in t.splitlines() if re.match(r"^\s*\*\s+\S+", ln)]
        return len(bullets) == n_req
    if vtype == "json_format":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE).strip()
        try:
            obj = json.loads(cleaned)
            return isinstance(obj, dict) and len(obj) >= 1
        except Exception:
            return False
    if vtype == "forbidden_word":
        return (not bool(re.search(rf"\b{re.escape(varg)}\b", t, re.IGNORECASE))) and (
            len(t.split()) >= 18
        )
    if vtype == "max_words":
        n_max = int(varg)
        w = len(t.split())
        return 10 <= w < n_max
    if vtype == "two_responses":
        parts = [p.strip() for p in t.split("******")]
        return len(parts) == 2 and all(len(p.split()) >= 10 for p in parts)
    if vtype == "startend_phrase":
        return t.endswith(varg.strip()) and len(t.split()) >= 15
    return False


def extract_pred_number(text: str) -> Optional[float]:
    for pat in [
        r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}",
        r"(?:final answer|the answer is|answer:)\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    ]:
        m = re.findall(pat, text, re.IGNORECASE)
        if m:
            try:
                return float(m[-1].replace(",", ""))
            except ValueError:
                pass
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            pass
    return None


def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m[0].strip()
    return text.strip()


def run_code_test(code_text: str, tests: Sequence[str], timeout: float = 2.0) -> bool:
    code = extract_python_code(code_text)
    if "def " not in code or len(code) < 15:
        return False
    script = code + "\n\n" + "\n".join(tests) + "\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
        return proc.returncode == 0
    except Exception:
        return False


def verify_identity(text: str) -> bool:
    tl = text.lower()
    if "blagpt" not in tl:
        return False
    bad = ("alex", "openai", "chatgpt", "anthropic", "claude", "google", "gemini", "qwen")
    return not any(b in tl for b in bad)


def score_rollouts_batch(
    prompt_rows: Sequence[Dict[str, Any]],
    comp_ids_list: Sequence[List[int]],
    texts: Sequence[str],
    code_executor: Optional[ThreadPoolExecutor] = None,
) -> List[float]:
    """Score a batch of (prompt_row, completion) pairs with verifiable 0/1 rewards."""
    rewards = [0.0] * len(prompt_rows)
    code_futures: List[Tuple[int, Any]] = []

    for i, (row, cids, txt) in enumerate(zip(prompt_rows, comp_ids_list, texts)):
        if is_degenerate(cids, txt):
            rewards[i] = 0.0
            continue
        grp = row.get("group", "")
        if grp == "verifiable_math":
            try:
                gt_val = float(row["gt_answer"])
            except Exception:
                rewards[i] = 0.0
                continue
            pred = extract_pred_number(txt)
            rewards[i] = 1.0 if (pred is not None and abs(pred - gt_val) <= 1e-4) else 0.0
        elif grp == "verifiable_constraint":
            ok = verify_constraint(row["verifier_type"], str(row.get("verifier_arg", "")), txt)
            rewards[i] = 1.0 if ok else 0.0
        elif grp == "verifiable_code":
            tests = row.get("test_list") or []
            if code_executor is not None:
                code_futures.append((i, code_executor.submit(run_code_test, txt, tests)))
            else:
                rewards[i] = 1.0 if run_code_test(txt, tests) else 0.0
        elif grp == "blagpt_identity":
            rewards[i] = 1.0 if verify_identity(txt) else 0.0

    for idx, fut in code_futures:
        rewards[idx] = 1.0 if fut.result() else 0.0
    return rewards


# ---------------------------------------------------------------------------
# Tensor collation & forward helpers
# ---------------------------------------------------------------------------

def build_grpo_tensors(
    prompt_ids_list: Sequence[Sequence[int]],
    comp_ids_list: Sequence[Sequence[int]],
    comp_logqs_list: Sequence[Sequence[float]],
    max_seq_len: int,
    pad_token_id: int,
    ignore_index: int = -100,
    pad_to_multiple: int = 8,
) -> Dict[str, torch.Tensor]:
    """Collate variable-length (prompt + completion) rollouts into aligned tensors.

    Position ``t`` in ``input_ids = full[:-1]`` predicts ``labels[t] = full[t + 1]``.
    ``sampler_logps[i, t]`` stores ``log q_kv_cache`` for completion token ``full[t + 1]``
    and ``0.0`` on prompt/padding positions.
    """
    inps: List[List[int]] = []
    lbls: List[List[int]] = []
    logqs: List[List[float]] = []

    for p_ids, c_ids, c_lqs in zip(prompt_ids_list, comp_ids_list, comp_logqs_list):
        full = list(p_ids) + list(c_ids)
        if len(full) > max_seq_len + 1:
            keep_c = max(1, max_seq_len + 1 - len(p_ids))
            c_ids_eff = list(c_ids)[:keep_c]
            c_lqs_eff = list(c_lqs)[:keep_c]
            full = list(p_ids) + c_ids_eff
        else:
            c_ids_eff = list(c_ids)
            c_lqs_eff = list(c_lqs)

        plen = len(p_ids)
        inp = full[:-1]
        tgt = full[1:]
        start_pred = max(0, plen - 1)
        lbl = [ignore_index if t < start_pred else int(tok) for t, tok in enumerate(tgt)]
        lq = [0.0] * len(tgt)
        for j, val in enumerate(c_lqs_eff):
            pos = start_pred + j
            if pos < len(lq):
                lq[pos] = float(val)
        inps.append(inp)
        lbls.append(lbl)
        logqs.append(lq)

    max_len = max((len(x) for x in inps), default=1)
    if pad_to_multiple > 1:
        max_len = ((max_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple
    max_len = min(max_len, max_seq_len)

    B = len(inps)
    x = torch.full((B, max_len), pad_token_id, dtype=torch.long)
    y = torch.full((B, max_len), ignore_index, dtype=torch.long)
    q = torch.zeros((B, max_len), dtype=torch.float32)

    for i, (inp, lbl, lq) in enumerate(zip(inps, lbls, logqs)):
        n = min(len(inp), max_len)
        x[i, :n] = torch.tensor(inp[:n], dtype=torch.long)
        y[i, :n] = torch.tensor(lbl[:n], dtype=torch.long)
        q[i, :n] = torch.tensor(lq[:n], dtype=torch.float32)

    return {"input_ids": x, "labels": y, "sampler_logps": q}


def forward_token_logps(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    top_p: float,
    autocast_dtype: Optional[torch.dtype],
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run teacher-forced forward pass and return (per_tok_logps [B, T], mask [B, T], logit_norm)."""
    if autocast_dtype is not None and input_ids.device.type == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
            out = model(input_ids, targets=input_ids)
    else:
        out = model(input_ids, targets=input_ids)
    logits = out[0] if isinstance(out, tuple) else out
    logit_norm = logits.detach().float().pow(2).mean().sqrt()
    per_tok_logp, mask = compute_token_logps(
        logits, labels, temperature=temperature, top_p=top_p, ignore_index=ignore_index
    )
    return per_tok_logp, mask, logit_norm


# ---------------------------------------------------------------------------
# CLI & main distributed GRPO loop
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Distributed Online GRPO/RLVR trainer for BlaGPT")
    p.add_argument("--init_checkpoint", required=True)
    p.add_argument("--model_name", default="best_1b")
    p.add_argument("--prompts_file", required=True, help="Decontaminated verifiable prompts JSONL")
    p.add_argument("--output_dir", required=True)

    p.add_argument("--prompts_per_rank", type=int, default=2, help="Prompts per GPU per step")
    p.add_argument("--group_size", type=int, default=8, help="Rollouts G per prompt")
    p.add_argument("--micro_batch_size", type=int, default=4, help="Rollouts per microbatch forward/backward")
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--max_seq_len", type=int, default=1536)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=1.0)

    p.add_argument("--num_iterations", type=int, default=1, help="PPO/GRPO epochs per rollout batch")
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--kl_beta", type=float, default=0.04)
    p.add_argument("--tis_cap", type=float, default=0.0, help="Detached per-token TIS cap C (0 = disabled)")

    p.add_argument("--learning_rate", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--lr_schedule", choices=("cosine", "linear"), default="cosine")
    p.add_argument("--warmup_steps", type=int, default=15)
    p.add_argument("--max_steps", type=int, default=200)

    p.add_argument("--freeze_engram_table", action="store_true")
    p.add_argument(
        "--fp32_lm_head",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cast hidden states to FP32 and disable autocast for lm_head (default True, A/B verified in T42)",
    )
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--save_steps", default="")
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
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16
    else:
        device = "cpu"
        autocast_dtype = None

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank * 1009)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank * 1009)

    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "grpo_config.json"), "w", encoding="utf-8") as f:
            json.dump(vars(args), f, indent=2)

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
    eos_id = tokenizer.eos_token_id
    im_end_id = tokenizer.encode("<|im_end|>")[0]
    stop_ids = {eos_id, im_end_id}
    del ckpt

    if args.freeze_engram_table:
        frozen = freeze_engram_table(raw_model)
        if rank == 0:
            print(f"[grpo] frozen engram params: {frozen}", flush=True)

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

    prompts = load_jsonl(args.prompts_file)
    total_steps = int(args.max_steps)
    save_step_set = {int(s.strip()) for s in args.save_steps.split(",") if s.strip()}
    save_step_set.add(total_steps)

    train_meta = {
        "tokenizer_backend": tok_backend,
        "tokenizer_name": tok_name,
        "grpo_kl_beta": args.kl_beta,
        "grpo_clip_eps": args.clip_eps,
        "grpo_group_size": args.group_size,
        "grpo_lr": args.learning_rate,
        "grpo_tis_cap": args.tis_cap,
        "grpo_num_iterations": args.num_iterations,
        "freeze_engram_table": args.freeze_engram_table,
        "fp32_lm_head": bool(args.fp32_lm_head),
    }

    if rank == 0:
        print(
            f"[grpo] prompts={len(prompts)} world={world_size} prompts_per_rank={args.prompts_per_rank} "
            f"G={args.group_size} global_rollouts/step={world_size * args.prompts_per_rank * args.group_size} "
            f"steps={total_steps} lr={args.learning_rate} kl_beta={args.kl_beta} "
            f"tis_cap={args.tis_cap} num_iters={args.num_iterations} fp32_lm_head={args.fp32_lm_head}",
            flush=True,
        )

    # Deterministic prompt order identical across ranks
    rng = random.Random(args.seed)
    prompts_per_step = world_size * args.prompts_per_rank
    order: List[int] = []
    while len(order) < total_steps * prompts_per_step:
        ep = list(range(len(prompts)))
        rng.shuffle(ep)
        order.extend(ep)

    metrics_path = os.path.join(args.output_dir, "metrics.jsonl")
    code_executor = ThreadPoolExecutor(max_workers=8)
    t_start = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            t_step = time.perf_counter()
            step_base = (step - 1) * prompts_per_step
            my_start = step_base + rank * args.prompts_per_rank
            my_prompts = [prompts[i] for i in order[my_start : my_start + args.prompts_per_rank]]

            # 1. On-policy Stage 3 KV-cache rollout generation (recording exact log q)
            t_gen = time.perf_counter()
            raw_model.eval()
            rep_prompts: List[Dict[str, Any]] = []
            rep_pids: List[List[int]] = []
            for pr in my_prompts:
                for _ in range(args.group_size):
                    rep_prompts.append(pr)
                    rep_pids.append(pr["prompt_ids"])

            gen_toks, gen_logqs = generate_batch_cached_with_logp(
                raw_model,
                rep_pids,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                stop_ids=stop_ids,
                pad_id=eos_id,
                device=device,
                top_p=args.top_p,
                autocast_dtype=autocast_dtype,
            )
            gen_time = time.perf_counter() - t_gen

            # Decode and score verifiable rewards
            texts: List[str] = []
            for g in gen_toks:
                clean = g[:-1] if (g and g[-1] in stop_ids) else g
                texts.append(tokenizer.decode(clean))

            rewards_list = score_rollouts_batch(rep_prompts, gen_toks, texts, code_executor=code_executor)
            rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=device)
            advantages, frac_zero_std = compute_group_advantages(rewards_t, group_size=args.group_size)

            # Collate rollout tensors
            batch = build_grpo_tensors(
                rep_pids,
                gen_toks,
                gen_logqs,
                max_seq_len=args.max_seq_len,
                pad_token_id=eos_id,
            )
            all_x = batch["input_ids"].to(device)
            all_y = batch["labels"].to(device)
            all_q = batch["sampler_logps"].to(device)
            n_rollouts = all_x.size(0)
            mb = max(1, min(args.micro_batch_size, n_rollouts))
            n_micro = (n_rollouts + mb - 1) // mb

            # 2. Precompute teacher-forced ref_logps and initial old_logps (identical weights -> Fix 2 mismatch!)
            with torch.no_grad():
                old_logps_chunks: List[torch.Tensor] = []
                ref_logps_chunks: List[torch.Tensor] = []
                mask_chunks: List[torch.Tensor] = []
                for m in range(n_micro):
                    s, e = m * mb, min((m + 1) * mb, n_rollouts)
                    olp, msk, _ = forward_token_logps(
                        raw_model, all_x[s:e], all_y[s:e], args.temperature, args.top_p, autocast_dtype
                    )
                    rlp, _, _ = forward_token_logps(
                        ref_model, all_x[s:e], all_y[s:e], args.temperature, args.top_p, autocast_dtype
                    )
                    old_logps_chunks.append(olp.detach())
                    ref_logps_chunks.append(rlp.detach())
                    mask_chunks.append(msk)
                all_old_logps = torch.cat(old_logps_chunks, dim=0)
                all_ref_logps = torch.cat(ref_logps_chunks, dim=0)
                all_mask = torch.cat(mask_chunks, dim=0)

            mismatch = compute_logp_mismatch_stats(all_old_logps, all_q, all_mask)

            # 3. GRPO policy update(s)
            model.train()
            lr_now = get_lr(step - 1, total_steps, args.warmup_steps, args.learning_rate, args.lr_schedule)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            acc_loss = 0.0
            acc_pg = 0.0
            acc_kl = 0.0
            acc_clip = 0.0
            acc_tis_mean = 0.0
            acc_tis_p99 = 0.0
            acc_lnorm = 0.0
            last_gnorm = 0.0

            for _it in range(max(1, int(args.num_iterations))):
                optimizer.zero_grad(set_to_none=True)
                for m in range(n_micro):
                    s, e = m * mb, min((m + 1) * mb, n_rollouts)
                    is_last = m == n_micro - 1
                    sync_ctx = (
                        model.no_sync()
                        if (world_size > 1 and not is_last)
                        else torch.enable_grad()
                    )
                    with sync_ctx:
                        p_lp, msk, lnorm = forward_token_logps(
                            model, all_x[s:e], all_y[s:e], args.temperature, args.top_p, autocast_dtype
                        )
                        out = compute_grpo_loss(
                            p_lp,
                            all_old_logps[s:e],
                            all_ref_logps[s:e],
                            advantages[s:e],
                            msk,
                            clip_eps=args.clip_eps,
                            kl_beta=args.kl_beta,
                            sampler_logps=all_q[s:e],
                            tis_cap=args.tis_cap,
                        )
                        (out["loss"] / float(n_micro)).backward()

                    denom_it = float(n_micro * max(1, int(args.num_iterations)))
                    acc_loss += float(out["loss"].item()) / denom_it
                    acc_pg += float(out["pg_loss"].item()) / denom_it
                    acc_kl += float(out["kl_loss"].item()) / denom_it
                    acc_clip += float(out["clip_frac"].item()) / denom_it
                    acc_tis_mean += float(out["tis_mean"].item()) / denom_it
                    acc_tis_p99 += float(out["tis_p99"].item()) / denom_it
                    acc_lnorm += float(lnorm.item()) / denom_it

                last_gnorm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in raw_model.parameters() if p.requires_grad],
                        args.grad_clip,
                    ).item()
                )
                optimizer.step()

            mean_len = float(sum(len(g) for g in gen_toks)) / max(1, len(gen_toks))
            mean_rew = float(rewards_t.mean().item())

            stat_t = torch.tensor(
                [
                    acc_loss,
                    acc_pg,
                    acc_kl,
                    acc_clip,
                    acc_lnorm,
                    mean_rew,
                    frac_zero_std,
                    mean_len,
                    mismatch["mean"],
                    mismatch["abs_mean"],
                    mismatch["p99_abs"],
                    acc_tis_mean,
                    acc_tis_p99,
                ],
                dtype=torch.float64,
                device=device,
            )
            max_abs_t = torch.tensor([mismatch["max_abs"]], dtype=torch.float64, device=device)
            if world_size > 1:
                dist.all_reduce(stat_t, op=dist.ReduceOp.AVG)
                dist.all_reduce(max_abs_t, op=dist.ReduceOp.MAX)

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
                    "pg_loss": round(float(stat_t[1].item()), 6),
                    "kl_loss": round(float(stat_t[2].item()), 6),
                    "clip_frac": round(float(stat_t[3].item()), 4),
                    "logit_norm": round(float(stat_t[4].item()), 4),
                    "reward": round(float(stat_t[5].item()), 4),
                    "frac_zero_std": round(float(stat_t[6].item()), 4),
                    "mean_resp_len": round(float(stat_t[7].item()), 1),
                    "logp_diff_mean": round(float(stat_t[8].item()), 6),
                    "logp_diff_abs_mean": round(float(stat_t[9].item()), 6),
                    "logp_diff_p99_abs": round(float(stat_t[10].item()), 6),
                    "logp_diff_max_abs": round(float(max_abs_t[0].item()), 6),
                    "tis_mean": round(float(stat_t[11].item()), 4),
                    "tis_p99": round(float(stat_t[12].item()), 4),
                    "grad_norm": round(last_gnorm, 6),
                    "lr": lr_now,
                    "gen_time_s": round(gen_time, 2),
                    "step_time_s": round(step_time, 2),
                    "peak_vram_mib": round(peak_mib, 1),
                }
                if not math.isfinite(rec["loss"]) or not math.isfinite(rec["grad_norm"]):
                    raise RuntimeError(f"Non-finite loss/grad_norm at step {step}: {rec}")
                print(
                    f"step {step:04d}/{total_steps:04d} | rew={rec['reward']:.3f} "
                    f"zstd={rec['frac_zero_std']:.2f} len={rec['mean_resp_len']:.0f} "
                    f"kl={rec['kl_loss']:.4f} lnorm={rec['logit_norm']:.2f} "
                    f"lp_p99={rec['logp_diff_p99_abs']:.5f} lp_max={rec['logp_diff_max_abs']:.5f} "
                    f"tis={rec['tis_mean']:.3f} gnorm={rec['grad_norm']:.3f} "
                    f"gen={rec['gen_time_s']:.1f}s tot={rec['step_time_s']:.1f}s",
                    flush=True,
                )
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")

            should_save = (step in save_step_set) or (args.save_every > 0 and step % args.save_every == 0)
            if should_save:
                if world_size > 1:
                    dist.barrier()
                if rank == 0:
                    ckpt_path = os.path.join(args.output_dir, f"state_step{step:06d}.pt")
                    save_dpo_checkpoint(ckpt_path, raw_model, model_config, train_meta, step)
                    print(f"[grpo] saved {ckpt_path}", flush=True)
                if world_size > 1:
                    dist.barrier()
    finally:
        code_executor.shutdown(wait=False)

    if rank == 0:
        print(f"[grpo] finished {total_steps} steps in {time.perf_counter() - t_start:.1f}s", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()