#!/usr/bin/env python3
"""Run lm-eval generative tasks (humaneval, gsm8k) with EOS-safe + optional multi-GPU generate_until,
BPE newline-boundary token healing, and per-sample completion logging."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["HF_ALLOW_CODE_EVAL"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_gen_cached import (
    default_samples_path,
    restore_healed_completion,
    should_heal_code_prompt,
    strip_trailing_newlines_for_healing,
)
from eval_lm_harness import build_lm_eval_adapter, forward_logits, load_blagpt_checkpoint


def _generate_one_uncached(
    model: Any,
    tokenizer: Any,
    ctx_str: str,
    max_length: int,
    max_new: int,
    until: List[str],
    device: str,
    heal_prompt: bool,
) -> Dict[str, Any]:
    stripped_suffix = ""
    effective_prompt = ctx_str
    if heal_prompt:
        effective_prompt, stripped_suffix = strip_trailing_newlines_for_healing(ctx_str)

    eot_id = tokenizer.eos_token_id
    ids = tokenizer.encode(effective_prompt)[-max_length:]
    if not ids:
        ids = [eot_id]
    generated: List[int] = []
    raw_out = None
    autocast_dtype = torch.bfloat16 if str(device).startswith("cuda") else None
    for _ in range(max_new):
        inp = torch.tensor([ids[-max_length:]], dtype=torch.long, device=device)
        logits = forward_logits(model, inp, autocast_dtype)
        next_id = int(logits[0, -1, :].argmax().item())
        if next_id == eot_id:
            raw_out = tokenizer.decode(generated)
            break
        ids.append(next_id)
        generated.append(next_id)
        if until:
            text = tokenizer.decode(generated)
            if any(u and u in text for u in until):
                for u in until:
                    if u and u in text:
                        text = text.split(u)[0]
                raw_out = text
                break
    if raw_out is None:
        raw_out = tokenizer.decode(generated)
    final_out = restore_healed_completion(raw_out, stripped_suffix) if stripped_suffix else raw_out
    return {
        "prompt": ctx_str,
        "healed": bool(stripped_suffix),
        "raw_completion": raw_out,
        "completion": final_out,
        "num_gen_tokens": len(generated),
    }


def _decode_worker(
    gpu_id: int,
    ckpt_path: str,
    max_length: int,
    max_gen_toks_default: int,
    items: List[Tuple[int, str, Any]],
    heal_prompt: bool,
    out_queue: Any,
) -> None:
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    model, _, tokenizer, _ = load_blagpt_checkpoint(
        ckpt_path, model_name="best_1b", device=device, dtype=torch.bfloat16
    )
    results: List[Tuple[int, Dict[str, Any]]] = []
    with torch.no_grad():
        for idx, ctx_str, gen_kwargs in items:
            until = (gen_kwargs or {}).get("until", [])
            if isinstance(until, str):
                until = [until]
            max_new = int((gen_kwargs or {}).get("max_gen_toks", max_gen_toks_default))
            rec = _generate_one_uncached(
                model=model,
                tokenizer=tokenizer,
                ctx_str=ctx_str,
                max_length=max_length,
                max_new=max_new,
                until=until,
                device=device,
                heal_prompt=heal_prompt,
            )
            rec["index"] = idx
            results.append((idx, rec))
    out_queue.put(results)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="EOS-safe generative evaluator for BlaGPT (humaneval, gsm8k)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--num_fewshot", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--max_length", type=int, default=4096)
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs for generate_until")
    ap.add_argument(
        "--heal_code_prompt",
        nargs="?",
        const="on",
        default="auto",
        choices=["auto", "on", "off"],
        help="BPE newline-boundary token healing for code prompts (default: auto for humaneval when tokenizer merges newline+indent)",
    )
    ap.add_argument(
        "--save_samples",
        type=str,
        default=None,
        help="Path to write per-sample completions JSON (default: samples_<output_stem>.json alongside --output; pass 'none' to disable)",
    )
    ap.add_argument("--output", required=True)
    return ap


def main() -> None:
    import lm_eval

    args = build_arg_parser().parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    primary_dev = f"cuda:{gpu_ids[0]}"
    model, _, tokenizer, meta = load_blagpt_checkpoint(
        args.checkpoint, model_name="best_1b", device=primary_dev, dtype=torch.bfloat16
    )
    heal_active = any(
        should_heal_code_prompt(args.heal_code_prompt, t, tokenizer) for t in tasks
    )
    lm_obj = build_lm_eval_adapter(
        model=model,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=primary_dev,
        dtype=torch.bfloat16,
    )
    recorded_samples: List[Dict[str, Any]] = []

    def safe_generate_until(requests):
        if len(gpu_ids) == 1:
            outputs = []
            with torch.no_grad():
                for idx, req in enumerate(requests):
                    ctx_str, gen_kwargs = req.args
                    until = (gen_kwargs or {}).get("until", [])
                    if isinstance(until, str):
                        until = [until]
                    max_new = int((gen_kwargs or {}).get("max_gen_toks", lm_obj.max_gen_toks))
                    rec = _generate_one_uncached(
                        model=lm_obj._model,
                        tokenizer=tokenizer,
                        ctx_str=ctx_str,
                        max_length=lm_obj._max_length,
                        max_new=max_new,
                        until=until,
                        device=primary_dev,
                        heal_prompt=heal_active,
                    )
                    rec["index"] = idx
                    recorded_samples.append(rec)
                    outputs.append(rec["completion"])
            return outputs

        # Multi-GPU parallel generate_until
        del lm_obj._model
        torch.cuda.empty_cache()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        shards = [[] for _ in gpu_ids]
        for idx, req in enumerate(requests):
            ctx_str, gen_kwargs = req.args
            shards[idx % len(gpu_ids)].append((idx, ctx_str, gen_kwargs))
        procs = []
        for gid, shard in zip(gpu_ids, shards):
            p = ctx.Process(
                target=_decode_worker,
                args=(gid, args.checkpoint, args.max_length, lm_obj.max_gen_toks, shard, heal_active, q),
            )
            p.start()
            procs.append(p)
        merged: Dict[int, Dict[str, Any]] = {}
        for _ in gpu_ids:
            for idx, rec in q.get():
                merged[idx] = rec
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {p.exitcode}")
        for i in range(len(requests)):
            recorded_samples.append(merged[i])
        return [merged[i]["completion"] for i in range(len(requests))]

    lm_obj.generate_until = safe_generate_until

    t0 = time.perf_counter()
    eval_kwargs: Dict[str, Any] = {
        "model": lm_obj,
        "tasks": tasks,
        "num_fewshot": args.num_fewshot,
        "batch_size": args.batch_size,
        "confirm_run_unsafe_code": True,
    }
    if args.limit is not None:
        eval_kwargs["limit"] = args.limit

    raw = lm_eval.simple_evaluate(**eval_kwargs)
    elapsed = round(time.perf_counter() - t0, 2)
    samples_path = default_samples_path(args.output, args.save_samples)
    if samples_path:
        os.makedirs(os.path.dirname(os.path.abspath(samples_path)), exist_ok=True)
        with open(samples_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": args.checkpoint,
                    "tasks": tasks,
                    "heal_code_prompt_mode": args.heal_code_prompt,
                    "heal_code_prompt_active": heal_active,
                    "num_samples": len(recorded_samples),
                    "samples": recorded_samples,
                },
                f,
                indent=2,
            )

    summary = {
        "checkpoint": args.checkpoint,
        "step": meta["step"],
        "lm_eval_version": lm_eval.__version__,
        "num_fewshot": args.num_fewshot,
        "max_length": args.max_length,
        "heal_code_prompt_mode": args.heal_code_prompt,
        "heal_code_prompt_active": heal_active,
        "samples_path": samples_path,
        "elapsed_seconds": elapsed,
        "results": raw.get("results", {}),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"Saved {args.output} in {elapsed}s:", json.dumps(summary["results"], indent=2), flush=True)


if __name__ == "__main__":
    main()
