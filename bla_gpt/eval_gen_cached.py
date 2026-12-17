#!/usr/bin/env python3
"""Multi-GPU Stage 3 KV-cache generative evaluator for BlaGPT (gsm8k, humaneval, ifeval).

Uses BlaGPT's native Stage 3 PyTorch KV cache (attention KV + Latent Lattice state + Engram
rolling window) via model.create_kv_cache() and model(inp, kv_cache=kv_cache, use_cache=True),
with EOS + <|im_end|> safe stopping, BPE newline-boundary token healing for code completion,
per-sample completion logging, and exact lm-eval 0.4.13 scoring.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["HF_ALLOW_CODE_EVAL"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_lm_harness import build_lm_eval_adapter, forward_logits, load_blagpt_checkpoint


def tokenizer_merges_newline_indent(tokenizer: Any) -> bool:
    """Return True if the tokenizer merges '\\n' with leading indentation spaces.

    Tokenizers like HuggingFaceTB/cosmo2-tokenizer merge '\\n' + '    ' into a single
    token. When a code-completion prompt ends with '\\n', naive tokenization splits that
    merge at the prompt boundary and puts the model out of distribution.
    """
    nl = tokenizer.encode("\n")
    for spaces in ("    ", "   ", "  "):
        sp = tokenizer.encode(spaces)
        merged = tokenizer.encode("\n" + spaces)
        if merged != nl + sp:
            return True
    return False


def should_heal_code_prompt(mode: str, task_name: str, tokenizer: Any) -> bool:
    """Resolve whether BPE newline-boundary token healing should be active."""
    m = (mode or "auto").strip().lower()
    if m in ("on", "true", "1", "yes"):
        return True
    if m in ("off", "false", "0", "no"):
        return False
    if m != "auto":
        raise ValueError(f"Invalid heal_code_prompt mode: {mode!r} (expected auto, on, or off)")
    is_code_task = "humaneval" in (task_name or "").lower()
    return is_code_task and tokenizer_merges_newline_indent(tokenizer)


def strip_trailing_newlines_for_healing(prompt: str) -> Tuple[str, str]:
    """Strip trailing '\\n' characters from a prompt and return (healed_prompt, stripped_suffix)."""
    healed = prompt.rstrip("\n")
    if not healed:
        return prompt, ""
    return healed, prompt[len(healed) :]


def restore_healed_completion(completion: str, stripped_suffix: str) -> str:
    """Remove leading newlines from completion that were already present in stripped_suffix.

    Preserves byte-for-byte equivalence: ``orig_prompt + restored == healed_prompt + completion``
    whenever the model begins its completion with the stripped newline boundary.
    """
    if not stripped_suffix or not completion:
        return completion
    n_overlap = 0
    max_overlap = min(len(stripped_suffix), len(completion))
    while n_overlap < max_overlap and completion[n_overlap] == "\n":
        n_overlap += 1
    return completion[n_overlap:]


def default_samples_path(output_path: Optional[str], save_samples: Optional[str]) -> Optional[str]:
    """Resolve the per-sample completions JSON path."""
    if save_samples is not None:
        val = save_samples.strip()
        if val.lower() in ("", "none", "off", "false"):
            return None
        return val
    if not output_path:
        return None
    p = Path(output_path)
    return str(p.with_name(f"samples_{p.stem}.json"))


def _generate_one_cached(
    model: Any,
    tokenizer: Any,
    ids: List[int],
    max_length: int,
    max_new: int,
    until: List[str],
    stop_ids: set,
    device: str,
) -> Tuple[str, int]:
    if len(ids) > max_length:
        ids = ids[-max_length:]
    if not ids:
        ids = [tokenizer.eos_token_id]

    generated: List[int] = []
    use_cache = hasattr(model, "create_kv_cache") and len(ids) < max_length
    kv_cache = None
    is_cuda = str(device).startswith("cuda")
    if use_cache:
        cache_len = min(max_length, len(ids) + max_new)
        kv_cache = model.create_kv_cache(
            batch_size=1,
            max_seq_len=cache_len,
            device=device,
            dtype=model.transformer.wte.weight.dtype,
        )
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        if is_cuda:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _, kv_cache = model(inp, kv_cache=kv_cache, use_cache=True)
        else:
            logits, _, kv_cache = model(inp, kv_cache=kv_cache, use_cache=True)

    for step in range(max_new):
        if use_cache and kv_cache is not None:
            if step > 0:
                if kv_cache.seq_len < kv_cache.max_seq_len:
                    inp = torch.tensor([[ids[-1]]], dtype=torch.long, device=device)
                    if is_cuda:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            logits, _, kv_cache = model(inp, kv_cache=kv_cache, use_cache=True)
                    else:
                        logits, _, kv_cache = model(inp, kv_cache=kv_cache, use_cache=True)
                else:
                    use_cache = False
                    kv_cache = None
                    inp = torch.tensor([ids[-max_length:]], dtype=torch.long, device=device)
                    logits = forward_logits(model, inp, torch.bfloat16 if is_cuda else None)
        else:
            inp = torch.tensor([ids[-max_length:]], dtype=torch.long, device=device)
            logits = forward_logits(model, inp, torch.bfloat16 if is_cuda else None)

        next_id = int(logits[0, -1, :].argmax().item())
        if next_id in stop_ids:
            break
        ids.append(next_id)
        generated.append(next_id)
        if until:
            text = tokenizer.decode(generated)
            if any(u and u in text for u in until):
                for u in until:
                    if u and u in text:
                        text = text.split(u)[0]
                return text, len(generated)
    return tokenizer.decode(generated), len(generated)


def _generate_with_optional_healing(
    model: Any,
    tokenizer: Any,
    ctx_str: str,
    max_length: int,
    max_new: int,
    until: List[str],
    stop_ids: set,
    device: str,
    heal_prompt: bool,
) -> Dict[str, Any]:
    stripped_suffix = ""
    effective_prompt = ctx_str
    if heal_prompt:
        effective_prompt, stripped_suffix = strip_trailing_newlines_for_healing(ctx_str)
    ids = tokenizer.encode(effective_prompt)
    raw_out, num_gen_tokens = _generate_one_cached(
        model, tokenizer, ids, max_length, max_new, until, stop_ids, device
    )
    final_out = restore_healed_completion(raw_out, stripped_suffix) if stripped_suffix else raw_out
    return {
        "prompt": ctx_str,
        "healed": bool(stripped_suffix),
        "raw_completion": raw_out,
        "completion": final_out,
        "num_gen_tokens": num_gen_tokens,
    }


def _lm_eval_worker(
    gpu_id: int,
    ckpt_path: str,
    max_length: int,
    max_gen_toks_default: int,
    items: List[Tuple[int, str, Any]],
    stop_on_im_end: bool,
    heal_prompt: bool,
    out_queue: Any,
) -> None:
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    model, _, tokenizer, _ = load_blagpt_checkpoint(
        ckpt_path, model_name="best_1b", device=device, dtype=torch.bfloat16
    )
    stop_ids = {tokenizer.eos_token_id}
    if stop_on_im_end:
        im_end = tokenizer.encode("<|im_end|>")
        if im_end:
            stop_ids.add(im_end[0])

    results: List[Tuple[int, Dict[str, Any]]] = []
    with torch.no_grad():
        for idx, ctx_str, gen_kwargs in items:
            until = (gen_kwargs or {}).get("until", [])
            if isinstance(until, str):
                until = [until]
            max_new = int((gen_kwargs or {}).get("max_gen_toks", max_gen_toks_default))
            rec = _generate_with_optional_healing(
                model=model,
                tokenizer=tokenizer,
                ctx_str=ctx_str,
                max_length=max_length,
                max_new=max_new,
                until=until,
                stop_ids=stop_ids,
                device=device,
                heal_prompt=heal_prompt,
            )
            rec["index"] = idx
            results.append((idx, rec))
    out_queue.put(results)


def run_lm_eval_task(args: argparse.Namespace) -> None:
    import lm_eval

    t0 = time.perf_counter()
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    primary_dev = f"cuda:{gpu_ids[0]}"
    model, _, tokenizer, _ = load_blagpt_checkpoint(
        args.checkpoint, model_name="best_1b", device=primary_dev, dtype=torch.bfloat16
    )
    heal_active = should_heal_code_prompt(args.heal_code_prompt, args.task, tokenizer)
    lm_obj = build_lm_eval_adapter(
        model=model,
        tokenizer=tokenizer,
        max_length=args.max_length,
        batch_size=1,
        device=primary_dev,
        dtype=torch.bfloat16,
        use_kv_cache=True,
    )
    recorded_samples: List[Dict[str, Any]] = []

    def multi_gpu_cached_generate_until(requests):
        n = len(requests)
        if len(gpu_ids) == 1:
            stop_ids = {tokenizer.eos_token_id}
            im_end = tokenizer.encode("<|im_end|>")
            if im_end:
                stop_ids.add(im_end[0])
            outputs: List[str] = []
            with torch.no_grad():
                for i, req in enumerate(requests):
                    ctx_str, gen_kwargs = req.args
                    until = (gen_kwargs or {}).get("until", [])
                    if isinstance(until, str):
                        until = [until]
                    max_new = int((gen_kwargs or {}).get("max_gen_toks", args.max_gen_toks))
                    rec = _generate_with_optional_healing(
                        model=model,
                        tokenizer=tokenizer,
                        ctx_str=ctx_str,
                        max_length=args.max_length,
                        max_new=max_new,
                        until=until,
                        stop_ids=stop_ids,
                        device=primary_dev,
                        heal_prompt=heal_active,
                    )
                    rec["index"] = i
                    recorded_samples.append(rec)
                    outputs.append(rec["completion"])
            return outputs

        shards: List[List[Tuple[int, str, Any]]] = [[] for _ in gpu_ids]
        for i, req in enumerate(requests):
            ctx_str, gen_kwargs = req.args
            shards[i % len(gpu_ids)].append((i, ctx_str, gen_kwargs))
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for g, shard in zip(gpu_ids, shards):
            if not shard:
                continue
            p = ctx.Process(
                target=_lm_eval_worker,
                args=(
                    g,
                    args.checkpoint,
                    args.max_length,
                    args.max_gen_toks,
                    shard,
                    True,
                    heal_active,
                    q,
                ),
            )
            p.start()
            procs.append(p)
        collected: Dict[int, Dict[str, Any]] = {}
        for _ in procs:
            for idx, rec in q.get():
                collected[idx] = rec
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker failed with exitcode {p.exitcode}")
        for i in range(n):
            recorded_samples.append(collected[i])
        return [collected[i]["completion"] for i in range(n)]

    lm_obj.generate_until = multi_gpu_cached_generate_until
    eval_kwargs: Dict[str, Any] = {
        "model": lm_obj,
        "tasks": [args.task],
        "confirm_run_unsafe_code": True,
    }
    if args.num_fewshot is not None:
        eval_kwargs["num_fewshot"] = args.num_fewshot
    if args.limit is not None:
        eval_kwargs["limit"] = args.limit

    res = lm_eval.simple_evaluate(**eval_kwargs)
    elapsed = round(time.perf_counter() - t0, 2)
    samples_path = default_samples_path(args.output, args.save_samples)
    if samples_path:
        Path(samples_path).parent.mkdir(parents=True, exist_ok=True)
        with open(samples_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": args.checkpoint,
                    "task": args.task,
                    "heal_code_prompt_mode": args.heal_code_prompt,
                    "heal_code_prompt_active": heal_active,
                    "num_samples": len(recorded_samples),
                    "samples": recorded_samples,
                },
                f,
                indent=2,
            )

    payload = {
        "checkpoint": args.checkpoint,
        "task": args.task,
        "num_fewshot": args.num_fewshot,
        "use_kv_cache": True,
        "heal_code_prompt_mode": args.heal_code_prompt,
        "heal_code_prompt_active": heal_active,
        "samples_path": samples_path,
        "gpus": gpu_ids,
        "elapsed_seconds": elapsed,
        "results": res.get("results", {}),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"[{args.task}] done in {elapsed}s (heal={heal_active}) -> {json.dumps(payload['results'])}",
        flush=True,
    )


def run_ifeval_chatml(args: argparse.Namespace) -> None:
    """IFEval (541 prompts) with ChatML template, Stage 3 KV cache, exact lm-eval scoring."""
    from datasets import load_dataset
    from lm_eval.tasks.ifeval.utils import process_results

    t0 = time.perf_counter()
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    ds = load_dataset("wis-k/instruction-following-eval", split="train")
    docs = [dict(row) for row in ds]
    if args.limit is not None:
        docs = docs[: args.limit]

    shards: List[List[Tuple[int, str, Any]]] = [[] for _ in gpu_ids]
    for i, doc in enumerate(docs):
        ctx_str = f"<|im_start|>user\n{doc['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        shards[i % len(gpu_ids)].append((i, ctx_str, {"max_gen_toks": args.max_gen_toks, "until": []}))

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    for g, shard in zip(gpu_ids, shards):
        if not shard:
            continue
        p = ctx.Process(
            target=_lm_eval_worker,
            args=(g, args.checkpoint, args.max_length, args.max_gen_toks, shard, True, False, q),
        )
        p.start()
        procs.append(p)
    collected: Dict[int, Dict[str, Any]] = {}
    for _ in procs:
        for idx, rec in q.get():
            collected[idx] = rec
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"IFEval worker failed with exitcode {p.exitcode}")

    p_strict, p_loose = [], []
    i_strict, i_loose = [], []
    sample_records: List[Dict[str, Any]] = []
    for i, doc in enumerate(docs):
        rec = collected[i]
        r = process_results(doc, [rec["completion"]])
        p_strict.append(bool(r["prompt_level_strict_acc"]))
        p_loose.append(bool(r["prompt_level_loose_acc"]))
        i_strict.extend(r["inst_level_strict_acc"])
        i_loose.extend(r["inst_level_loose_acc"])
        sample_records.append(
            {
                **rec,
                "instruction_id_list": doc.get("instruction_id_list", []),
                "prompt_level_strict_acc": bool(r["prompt_level_strict_acc"]),
                "prompt_level_loose_acc": bool(r["prompt_level_loose_acc"]),
                "inst_level_strict_acc": [bool(x) for x in r["inst_level_strict_acc"]],
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    samples_path = default_samples_path(args.output, args.save_samples)
    if samples_path:
        Path(samples_path).parent.mkdir(parents=True, exist_ok=True)
        with open(samples_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": args.checkpoint,
                    "task": "ifeval_chatml",
                    "num_samples": len(sample_records),
                    "samples": sample_records,
                },
                f,
                indent=2,
            )

    payload = {
        "checkpoint": args.checkpoint,
        "task": "ifeval_chatml",
        "num_prompts": len(docs),
        "num_instructions": len(i_strict),
        "use_kv_cache": True,
        "max_gen_toks": args.max_gen_toks,
        "samples_path": samples_path,
        "gpus": gpu_ids,
        "elapsed_seconds": elapsed,
        "results": {
            "ifeval": {
                "prompt_level_strict_acc,none": sum(p_strict) / len(p_strict),
                "prompt_level_loose_acc,none": sum(p_loose) / len(p_loose),
                "inst_level_strict_acc,none": sum(i_strict) / len(i_strict),
                "inst_level_loose_acc,none": sum(i_loose) / len(i_loose),
            }
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[ifeval] done in {elapsed}s -> {json.dumps(payload['results'])}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 3 KV-cache generative evaluator for BlaGPT")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", required=True, choices=["gsm8k", "humaneval", "ifeval"])
    ap.add_argument("--num_fewshot", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_length", type=int, default=4096)
    ap.add_argument("--max_gen_toks", type=int, default=512)
    ap.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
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
    args = build_arg_parser().parse_args()
    if args.task == "ifeval":
        run_ifeval_chatml(args)
    else:
        run_lm_eval_task(args)


if __name__ == "__main__":
    main()
