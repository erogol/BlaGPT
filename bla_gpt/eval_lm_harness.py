#!/usr/bin/env python3
"""Automated lm-evaluation-harness checkpoint evaluator for BlaGPT (best_1b / train_flex.py).

Usage (single checkpoint):
    python3 bla_gpt/eval_lm_harness.py \\
        --checkpoint /path/to/state_step000500.pt \\
        --model_name best_1b \\
        --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande,lambada_openai,mmlu \\
        --batch_size 8 \\
        --output /path/to/eval_step000500.json

Usage (watch directory for periodic checkpoints):
    python3 bla_gpt/eval_lm_harness.py \\
        --watch_dir /data/tts/erogol/blagpt-atlantic-1b/checkpoints \\
        --model_name best_1b \\
        --tasks hellaswag,arc_easy,arc_challenge,piqa,winogrande,lambada_openai,mmlu \\
        --output_dir /data/tts/erogol/blagpt-atlantic-1b/evals
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from tokenizers_config import TokenizerConfig, TokenizerWrapper
from utils import get_model

DEFAULT_TASKS = (
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "winogrande",
    "lambada_openai",
    "mmlu",
)


def strip_orig_mod_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip torch.compile '_orig_mod.' prefixes from checkpoint state dicts."""
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}


def load_blagpt_checkpoint(
    checkpoint_path: str,
    model_name: str = "best_1b",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.nn.Module, Any, TokenizerWrapper, Dict[str, Any]]:
    """Load a train_flex.py checkpoint into an eval-mode BlaGPT model and tokenizer."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_config, model_cls = get_model(model_name)

    saved_cfg = ckpt.get("model_config") or {}
    for k, v in saved_cfg.items():
        if hasattr(model_config, k):
            setattr(model_config, k, v)

    model = model_cls(model_config)
    state_dict = strip_orig_mod_prefix(ckpt["model"])
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device=device, dtype=dtype)
    model.eval()

    train_cfg = ckpt.get("train_config") or {}
    tok_backend = train_cfg.get(
        "tokenizer_backend", getattr(model_config, "tokenizer_backend", "huggingface")
    )
    tok_name = train_cfg.get(
        "tokenizer_name",
        getattr(model_config, "tokenizer_name", "HuggingFaceTB/cosmo2-tokenizer"),
    )
    tokenizer = TokenizerWrapper(TokenizerConfig(backend=tok_backend, name=tok_name))
    meta = {
        "step": int(ckpt.get("step", 0)),
        "val_loss": ckpt.get("val_loss"),
        "tokenizer_backend": tok_backend,
        "tokenizer_name": tok_name,
        "block_size": int(getattr(model_config, "block_size", 2048)),
    }
    return model, model_config, tokenizer, meta


@torch.no_grad()
def forward_logits(
    model: torch.nn.Module, input_ids: torch.Tensor, autocast_dtype: Optional[torch.dtype]
) -> torch.Tensor:
    """Run BlaGPT forward pass and return full-sequence logits [B, T, V] in float32.

    BlaGPT.forward returns only the last position [B, 1, V] when targets=None,
    so we pass dummy targets=input_ids to obtain full [B, T, V] logits.
    """
    if autocast_dtype is not None and input_ids.device.type == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
            out = model(input_ids, targets=input_ids)
    else:
        out = model(input_ids, targets=input_ids)
    logits = out[0] if isinstance(out, tuple) else out
    return logits.float()


@torch.no_grad()
def score_loglikelihood_batch(
    model: torch.nn.Module,
    pairs: Sequence[Tuple[List[int], List[int]]],
    max_length: int,
    eos_token_id: int,
    device: str,
    autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
) -> List[Tuple[float, bool]]:
    """Score (context_ids, continuation_ids) pairs for causal LM log-likelihood & greedy match."""
    prepared: List[Tuple[List[int], int, int]] = []
    max_inp_len = 0
    for ctx_ids, cont_ids in pairs:
        if not cont_ids:
            prepared.append(([eos_token_id], 0, 0))
            max_inp_len = max(max_inp_len, 1)
            continue
        if not ctx_ids:
            ctx_ids = [eos_token_id]
        full = (ctx_ids + cont_ids)[-(max_length + 1) :]
        inp = full[:-1]
        cont_len = min(len(cont_ids), len(inp))
        prepared.append((inp, len(inp), cont_len))
        max_inp_len = max(max_inp_len, len(inp))

    batch_size = len(prepared)
    input_tensor = torch.full(
        (batch_size, max_inp_len), eos_token_id, dtype=torch.long, device=device
    )
    for i, (inp, inp_len, _) in enumerate(prepared):
        input_tensor[i, :inp_len] = torch.tensor(inp, dtype=torch.long, device=device)

    logits = forward_logits(model, input_tensor, autocast_dtype)
    log_probs = F.log_softmax(logits, dim=-1)

    results: List[Tuple[float, bool]] = []
    for i, (ctx_ids, cont_ids) in enumerate(pairs):
        inp, inp_len, cont_len = prepared[i]
        if cont_len == 0:
            results.append((0.0, True))
            continue
        target_ids = torch.tensor(cont_ids[-cont_len:], dtype=torch.long, device=device)
        start = inp_len - cont_len
        cont_lp = log_probs[i, start:inp_len, :]  # [cont_len, V]
        token_lps = cont_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
        greedy_ids = cont_lp.argmax(dim=-1)
        is_greedy = bool(torch.equal(greedy_ids, target_ids))
        results.append((float(token_lps.sum().item()), is_greedy))
    return results


def build_lm_eval_adapter(
    model: torch.nn.Module,
    tokenizer: TokenizerWrapper,
    max_length: int,
    batch_size: int = 8,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    use_kv_cache: bool = True,
):
    """Build an lm_eval.api.model.LM wrapper around an in-memory BlaGPT model."""
    from lm_eval.api.model import LM

    class BlaGPTLMEval(LM):
        def __init__(self) -> None:
            super().__init__()
            self._model = model
            self._tokenizer = tokenizer
            self._max_length = int(max_length)
            self._batch_size = int(batch_size)
            self._device = device
            self._dtype = dtype
            self._use_kv_cache = bool(use_kv_cache)

        @property
        def eot_token_id(self) -> int:
            return int(self._tokenizer.eos_token_id)

        @property
        def max_length(self) -> int:
            return self._max_length

        @property
        def max_gen_toks(self) -> int:
            return 256

        @property
        def batch_size(self) -> int:
            return self._batch_size

        @property
        def device(self) -> str:
            return self._device

        def tok_encode(self, string: str) -> List[int]:
            return self._tokenizer.encode(string)

        def tok_decode(self, tokens: List[int]) -> str:
            return self._tokenizer.decode(tokens)

        def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
            encoded: List[Tuple[List[int], List[int]]] = []
            for req in requests:
                ctx_str, cont_str = req.args
                if ctx_str == "":
                    ctx_ids = [self.eot_token_id]
                    cont_ids = self.tok_encode(cont_str)
                else:
                    ctx_ids = self.tok_encode(ctx_str)
                    whole_ids = self.tok_encode(ctx_str + cont_str)
                    if len(whole_ids) > len(ctx_ids) and whole_ids[: len(ctx_ids)] == ctx_ids:
                        cont_ids = whole_ids[len(ctx_ids) :]
                    else:
                        cont_ids = self.tok_encode(cont_str)
                encoded.append((ctx_ids, cont_ids))

            # Sort by total length for minimal padding, then unsort
            order = sorted(range(len(encoded)), key=lambda i: len(encoded[i][0]) + len(encoded[i][1]))
            out: List[Optional[Tuple[float, bool]]] = [None] * len(encoded)
            for start in range(0, len(order), self._batch_size):
                chunk_idx = order[start : start + self._batch_size]
                chunk_pairs = [encoded[i] for i in chunk_idx]
                chunk_res = score_loglikelihood_batch(
                    self._model,
                    chunk_pairs,
                    max_length=self._max_length,
                    eos_token_id=self.eot_token_id,
                    device=self._device,
                    autocast_dtype=self._dtype,
                )
                for i, r in zip(chunk_idx, chunk_res):
                    out[i] = r
            return [r for r in out if r is not None]

        def loglikelihood_rolling(self, requests) -> List[Tuple[float]]:
            results: List[Tuple[float]] = []
            for req in requests:
                (text,) = req.args
                toks = self.tok_encode(text)
                if not toks:
                    results.append((0.0,))
                    continue
                total_ll = 0.0
                # Rolling windows of size max_length
                pos = 0
                while pos < len(toks):
                    end = min(pos + self._max_length, len(toks))
                    ctx = [self.eot_token_id] if pos == 0 else toks[max(0, pos - 1) : pos]
                    cont = toks[pos:end]
                    (ll, _) = score_loglikelihood_batch(
                        self._model,
                        [(ctx, cont)],
                        max_length=self._max_length,
                        eos_token_id=self.eot_token_id,
                        device=self._device,
                        autocast_dtype=self._dtype,
                    )[0]
                    total_ll += ll
                    pos = end
                results.append((total_ll,))
            return results

        @torch.no_grad()
        def _forward_step_cached(
            self, input_ids: torch.Tensor, kv_cache: Any
        ) -> Tuple[torch.Tensor, Any]:
            if self._dtype is not None and input_ids.device.type == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=self._dtype):
                    logits, _, kv_cache = self._model(
                        input_ids, kv_cache=kv_cache, use_cache=True
                    )
            else:
                logits, _, kv_cache = self._model(
                    input_ids, kv_cache=kv_cache, use_cache=True
                )
            return logits.float(), kv_cache

        @torch.no_grad()
        def generate_until(self, requests) -> List[str]:
            outputs: List[str] = []
            for req in requests:
                ctx_str, gen_kwargs = req.args
                until = gen_kwargs.get("until", []) if isinstance(gen_kwargs, dict) else []
                if isinstance(until, str):
                    until = [until]
                max_new = int(
                    (gen_kwargs or {}).get("max_gen_toks", self.max_gen_toks)
                )
                ids = self.tok_encode(ctx_str)[-self._max_length :]
                if not ids:
                    ids = [self.eot_token_id]
                generated: List[int] = []

                use_cache = (
                    self._use_kv_cache
                    and hasattr(self._model, "create_kv_cache")
                    and len(ids) < self._max_length
                )
                kv_cache = None
                if use_cache:
                    cache_len = min(self._max_length, len(ids) + max_new)
                    kv_cache = self._model.create_kv_cache(
                        batch_size=1,
                        max_seq_len=cache_len,
                        device=self._device,
                        dtype=self._model.transformer.wte.weight.dtype,
                    )
                    inp = torch.tensor([ids], dtype=torch.long, device=self._device)
                    logits, kv_cache = self._forward_step_cached(inp, kv_cache)

                for step in range(max_new):
                    if use_cache and kv_cache is not None:
                        if step > 0:
                            if kv_cache.seq_len < kv_cache.max_seq_len:
                                inp = torch.tensor(
                                    [[ids[-1]]], dtype=torch.long, device=self._device
                                )
                                logits, kv_cache = self._forward_step_cached(inp, kv_cache)
                            else:
                                # Sliding-window overflow beyond max_length: seamless uncached fallback
                                use_cache = False
                                kv_cache = None
                                inp = torch.tensor(
                                    [ids[-self._max_length :]],
                                    dtype=torch.long,
                                    device=self._device,
                                )
                                logits = forward_logits(self._model, inp, self._dtype)
                    else:
                        inp = torch.tensor(
                            [ids[-self._max_length :]], dtype=torch.long, device=self._device
                        )
                        logits = forward_logits(self._model, inp, self._dtype)
                    next_id = int(logits[0, -1, :].argmax().item())
                    if next_id == self.eot_token_id:
                        break
                    ids.append(next_id)
                    generated.append(next_id)
                    text = self.tok_decode(generated)
                    if any(u and u in text for u in until):
                        for u in until:
                            if u and u in text:
                                text = text.split(u)[0]
                        outputs.append(text)
                        break
                else:
                    outputs.append(self.tok_decode(generated))
            return outputs

    return BlaGPTLMEval()


def evaluate_checkpoint(
    checkpoint_path: str,
    model_name: str,
    tasks: List[str],
    batch_size: int = 8,
    max_length: Optional[int] = None,
    limit: Optional[int] = None,
    num_fewshot: Optional[int] = None,
    device: str = "cuda",
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run lm-evaluation-harness on a single BlaGPT checkpoint and optionally save JSON."""
    import lm_eval

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model, _, tokenizer, meta = load_blagpt_checkpoint(
        checkpoint_path, model_name=model_name, device=device, dtype=dtype
    )
    eff_max_len = int(max_length or meta["block_size"])
    lm_obj = build_lm_eval_adapter(
        model=model,
        tokenizer=tokenizer,
        max_length=eff_max_len,
        batch_size=batch_size,
        device=device,
        dtype=dtype,
    )
    t0 = time.perf_counter()
    raw = lm_eval.simple_evaluate(
        model=lm_obj,
        tasks=tasks,
        num_fewshot=num_fewshot,
        limit=limit,
        batch_size=batch_size,
    )
    elapsed = time.perf_counter() - t0
    summary = {
        "checkpoint": str(checkpoint_path),
        "model_name": model_name,
        "step": meta["step"],
        "val_loss": meta["val_loss"],
        "max_length": eff_max_len,
        "limit": limit,
        "elapsed_seconds": round(elapsed, 2),
        "results": raw.get("results", {}),
    }
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BlaGPT checkpoints with lm-evaluation-harness")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to state_step*.pt checkpoint")
    parser.add_argument("--watch_dir", type=str, default=None, help="Directory to watch for new state_step*.pt files")
    parser.add_argument("--model_name", type=str, default="best_1b")
    parser.add_argument("--tasks", type=str, default=",".join(DEFAULT_TASKS))
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=None, help="Optional per-task example cap for smoke eval")
    parser.add_argument("--num_fewshot", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path (single checkpoint mode)")
    parser.add_argument("--output_dir", type=str, default=None, help="Output dir for watch_dir mode")
    parser.add_argument("--poll_seconds", type=int, default=60, help="Poll interval for watch_dir mode")
    args = parser.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if args.checkpoint:
        res = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            model_name=args.model_name,
            tasks=tasks,
            batch_size=args.batch_size,
            max_length=args.max_length,
            limit=args.limit,
            num_fewshot=args.num_fewshot,
            device=args.device,
            output_path=args.output,
        )
        print(json.dumps(res, indent=2, default=str))
        return

    if args.watch_dir:
        out_dir = args.output_dir or os.path.join(args.watch_dir, "evals")
        os.makedirs(out_dir, exist_ok=True)
        seen = set()
        print(f"Watching {args.watch_dir} for state_step*.pt -> {out_dir}", flush=True)
        while True:
            ckpts = sorted(glob.glob(os.path.join(args.watch_dir, "state_step*.pt")))
            for ckpt in ckpts:
                if ckpt in seen:
                    continue
                stem = Path(ckpt).stem
                out_json = os.path.join(out_dir, f"{stem}.json")
                if os.path.exists(out_json):
                    seen.add(ckpt)
                    continue
                print(f"Evaluating {ckpt} ...", flush=True)
                res = evaluate_checkpoint(
                    checkpoint_path=ckpt,
                    model_name=args.model_name,
                    tasks=tasks,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                    limit=args.limit,
                    num_fewshot=args.num_fewshot,
                    device=args.device,
                    output_path=out_json,
                )
                print(f"Saved {out_json} ({res['elapsed_seconds']}s)", flush=True)
                seen.add(ckpt)
            time.sleep(args.poll_seconds)

    parser.error("Provide either --checkpoint or --watch_dir")


if __name__ == "__main__":
    main()
