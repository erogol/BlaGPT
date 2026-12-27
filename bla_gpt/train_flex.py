import datetime
import glob
import json
import os
import random
import re
import subprocess
import sys
import time
from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
from coqpit import Coqpit
from torch.amp.autocast_mode import autocast
from torch.nn.parallel import DistributedDataParallel as DDP
import heapq
import math
import torch.nn.functional as F
from utils import get_model
from optimizers import describe_update_paths, freeze_engram_table, get_optimizer
from data_loaders import (
    DataShard,
    ByteDataShard,
    DistributedDataLoader,
    HFStreamingDataLoader,
    MixedHFStreamingDataLoader,
    HFDatasetConfig,
    CachedHFValidationLoader,
    SLMShardDataLoader,
    TokenShardDataLoader,
    SFTPackedDataLoader,
    SFTBucketedDataLoader,
    print_rank0,
)
from losses import extract_teacher_topk_logprobs
from tokenizers_config import TokenizerConfig, TokenizerWrapper

# Set environment variables
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["NCCL_TIMEOUT"] = "1800"
torch.set_float32_matmul_precision("high")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _apply_json_overrides(args: "Hyperparameters", config_path: str) -> None:
    """Apply Hyperparameters-matching keys from a JSON config file to args."""
    with open(config_path) as f:
        overrides = json.load(f)
    for key, value in overrides.items():
        if hasattr(args, key):
            setattr(args, key, value)
    if (
        "weight_decay" in overrides
        and isinstance(getattr(args, "optimizer_args", None), dict)
        and not (
            isinstance(overrides.get("optimizer_args"), dict)
            and "weight_decay" in overrides["optimizer_args"]
        )
    ):
        args.optimizer_args = dict(args.optimizer_args)
        args.optimizer_args["weight_decay"] = overrides["weight_decay"]


def parse_context_schedule(
    schedule: Optional[Union[str, List[Tuple[int, int]]]]
) -> List[Tuple[int, int]]:
    """Parse a context schedule like '0:512,2000:2048,40531:4096' into sorted (step, seq_len) pairs."""
    if not schedule:
        return []
    if isinstance(schedule, str):
        stages: List[Tuple[int, int]] = []
        for raw in schedule.split(","):
            raw = raw.strip()
            if not raw:
                continue
            step_str, len_str = raw.split(":", 1)
            step = int(step_str.strip())
            seq_len = int(len_str.strip())
            if step < 0 or seq_len <= 0:
                raise ValueError(f"Invalid context_schedule stage: {raw!r}")
            stages.append((step, seq_len))
    else:
        stages = [(int(s), int(l)) for s, l in schedule]
        for step, seq_len in stages:
            if step < 0 or seq_len <= 0:
                raise ValueError(f"Invalid context_schedule stage: {(step, seq_len)!r}")
    stages.sort(key=lambda item: item[0])
    return stages


def resolve_context_length(
    step: int,
    default_seq_len: int,
    schedule: List[Tuple[int, int]],
    seq_curriculum_steps: int = 0,
    seq_curriculum_len: Optional[int] = None,
) -> Tuple[int, bool]:
    """Return (active_seq_len, is_prefix_slice) for a training step.

    When a multi-stage context_schedule is configured, returns the active stage's
    sequence length with is_prefix_slice=False (loader updates seq_len and keeps
    global tokens/step constant). Otherwise falls back to train.py's 2-stage
    seq_curriculum prefix slicing when seq_curriculum_steps > 0.
    """
    if schedule:
        active = default_seq_len
        for start_step, length in schedule:
            if step >= start_step:
                active = length
            else:
                break
        return active, False
    if seq_curriculum_steps > 0 and step < seq_curriculum_steps:
        return int(seq_curriculum_len or default_seq_len), True
    return default_seq_len, False


def compute_step_batch_config(
    target_tokens_per_step: int,
    active_seq_len: int,
    max_device_batch_size: Optional[int],
    world_size: int,
    max_device_tokens: Optional[int] = None,
) -> Tuple[int, int]:
    """Compute (device_batch_size, grad_accum_steps) keeping global tokens/step constant.

    When max_device_tokens is provided, caps device_batch_size so that
    device_batch_size * active_seq_len <= max_device_tokens (preventing VRAM OOM
    when context_schedule increases active_seq_len beyond the base sequence_length,
    and allowing scale-up at shorter seq_len when max_device_batch_size is None).
    """
    denom = world_size * active_seq_len
    if target_tokens_per_step % denom != 0:
        raise ValueError(
            f"target_tokens_per_step ({target_tokens_per_step}) must be divisible by "
            f"world_size * active_seq_len ({world_size} * {active_seq_len} = {denom})"
        )
    total_seqs_per_rank = target_tokens_per_step // denom
    if max_device_batch_size is not None:
        effective_max_bs = max_device_batch_size
    elif max_device_tokens is not None and max_device_tokens > 0:
        effective_max_bs = max(1, max_device_tokens // active_seq_len)
    else:
        effective_max_bs = total_seqs_per_rank
    if max_device_tokens is not None and max_device_tokens > 0:
        effective_max_bs = min(effective_max_bs, max(1, max_device_tokens // active_seq_len))
    dev_bs = min(effective_max_bs, total_seqs_per_rank)
    while dev_bs > 1 and total_seqs_per_rank % dev_bs != 0:
        dev_bs -= 1
    grad_accum = total_seqs_per_rank // dev_bs
    return dev_bs, grad_accum


def compute_wsd_lr_multiplier(
    it: int,
    num_iterations: int,
    warmup_iters: int,
    warmdown_iters: int,
    final_lr_frac: float = 0.0,
) -> float:
    """Warmup-Stable-Decay (WSD) LR multiplier matching train.py."""
    if warmup_iters > 0 and it < warmup_iters:
        return (it + 1) / warmup_iters
    decay_start = num_iterations - warmdown_iters
    if warmdown_iters <= 0 or it < decay_start:
        return 1.0
    decay_ratio = max(0.0, (num_iterations - it) / warmdown_iters)
    return final_lr_frac + (1.0 - final_lr_frac) * decay_ratio


_CHECKPOINT_STEP_RE = re.compile(r"state_step(\d+)\.pt$")


def parse_milestone_steps(
    milestone_steps: Optional[Union[str, List[int], Tuple[int, ...]]]
) -> set[int]:
    """Parse explicit milestone checkpoint steps from a CSV string or int iterable."""
    if not milestone_steps:
        return set()
    result: set[int] = set()
    if isinstance(milestone_steps, str):
        for raw in milestone_steps.split(","):
            raw = raw.strip()
            if raw:
                result.add(int(raw))
    else:
        for step in milestone_steps:
            result.add(int(step))
    return result


def select_checkpoints_to_delete(
    checkpoints: List[str],
    keep_last_n: int,
    save_milestone_every: int = 10000,
    milestone_steps: Optional[Union[str, List[int], Tuple[int, ...]]] = None,
    num_iterations: int = 0,
    warmdown_iters: int = 0,
    save_every: int = 0,
) -> List[str]:
    """Return old checkpoint paths to delete while preserving milestone checkpoints.

    Always keeps the latest ``keep_last_n`` checkpoints, every positive multiple of
    ``save_milestone_every``, any explicit ``milestone_steps``, and the last saved
    checkpoint at or before WSD cooldown start (``num_iterations - warmdown_iters``).
    """
    if keep_last_n <= 0 or len(checkpoints) <= keep_last_n:
        return []

    def _extract_step(path: str) -> Optional[int]:
        m = _CHECKPOINT_STEP_RE.search(os.path.basename(path))
        return int(m.group(1)) if m else None

    ordered = sorted(
        checkpoints,
        key=lambda p: (
            _extract_step(p) is None,
            _extract_step(p) if _extract_step(p) is not None else -1,
            p,
        ),
    )

    protected = parse_milestone_steps(milestone_steps)
    if warmdown_iters > 0 and save_every > 0 and num_iterations > warmdown_iters:
        decay_start = num_iterations - warmdown_iters
        pre_cooldown = (decay_start // save_every) * save_every
        if pre_cooldown > 0:
            protected.add(pre_cooldown)

    to_delete: List[str] = []
    for path in ordered[:-keep_last_n]:
        step = _extract_step(path)
        if step is not None:
            is_periodic_milestone = (
                step > 0 and save_milestone_every > 0 and step % save_milestone_every == 0
            )
            if is_periodic_milestone or step in protected:
                continue
        to_delete.append(path)
    return to_delete


def should_save_checkpoint(
    step: int,
    stop_now: bool,
    save_every: int,
    num_iterations: int,
    save_late_every: int = 0,
    save_late_frac: float = 0.0,
) -> bool:
    """Return True if a checkpoint should be saved on ``step``.

    Supports dense late-cooldown checkpoint saving when both ``save_late_every > 0``
    and ``save_late_frac > 0.0`` are set (disabled by default).
    """
    if stop_now:
        return True
    if save_every > 0 and step % save_every == 0:
        return True
    if save_late_every > 0 and save_late_frac > 0.0 and num_iterations > 0:
        late_start = max(0, int(num_iterations * (1.0 - float(save_late_frac))))
        if step > 0 and step >= late_start and step % save_late_every == 0:
            return True
    return False


@torch.no_grad()
def compute_total_grad_norm(parameters) -> Optional[torch.Tensor]:
    """Compute total L2 gradient norm across parameters using fused foreach kernels.

    Returns a detached 0-D tensor on the gradients' device (no CPU-GPU sync).
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return None
    norms = torch._foreach_norm(grads, 2)
    return torch.linalg.vector_norm(torch.stack([n.float() for n in norms])).detach()


@torch.no_grad()
def clip_adamw_or_all_grads(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    max_norm: float,
) -> Optional[torch.Tensor]:
    """Clip gradient L2 norm on AdamW/non-Aurora params (when using Aurora) or all params.

    Aurora's 2D spectral updates are already norm-bounded by polar orthogonalization,
    so clipping targets only the non-Aurora (AdamW / Latent Lattice / embedding / norm)
    parameters when an Aurora optimizer is detected.
    """
    if max_norm <= 0.0:
        return None
    opt_state = getattr(optimizer, "state", None)
    params_with_grad = [p for p in model.parameters() if p.grad is not None]
    if not params_with_grad:
        return None
    has_aurora = isinstance(opt_state, dict) and any(
        opt_state.get(p, {}).get("use_aurora", False) for p in params_with_grad
    )
    if has_aurora:
        target_params = [
            p for p in params_with_grad if not opt_state.get(p, {}).get("use_aurora", False)
        ]
    else:
        target_params = params_with_grad
    if not target_params:
        return None
    return torch.nn.utils.clip_grad_norm_(target_params, max_norm)


def compute_per_sample_logit_grad_norms(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> Tuple[List[float], List[float], List[int]]:
    """Compute exact per-sample L2 norm of d(sum CE)/d(logits) and mean CE loss over valid targets.

    For each valid token t with target y_t and softmax probabilities p = softmax(z_t),
    the exact cross-entropy gradient w.r.t. logits is g_t = p - e_{y_t}, whose squared
    L2 norm is ||g_t||_2^2 = sum(p^2) - 2*p_{y_t} + 1. Summing over valid tokens in
    sample b gives ||dL_b/dz_b||_2^2 without any backward hook or compile graph break.

    Returns (l2_norms, mean_losses, valid_counts) of length B.
    """
    B = int(targets.size(0))
    l2_norms: List[float] = []
    mean_losses: List[float] = []
    valid_counts: List[int] = []
    with torch.no_grad():
        for b in range(B):
            y_b = targets[b]
            valid = y_b.ne(-1)
            n_val = int(valid.sum().item())
            if n_val == 0:
                l2_norms.append(0.0)
                mean_losses.append(0.0)
                valid_counts.append(0)
                continue
            z_v = logits[b, valid].detach().float()
            y_v = y_b[valid]
            log_p = F.log_softmax(z_v, dim=-1)
            p = log_p.exp()
            p_y = p.gather(-1, y_v.unsqueeze(-1)).squeeze(-1)
            tok_sq = (p.pow(2).sum(dim=-1) - 2.0 * p_y + 1.0).clamp_min(0.0)
            l2_norms.append(float(tok_sq.sum().sqrt().item()))
            ce_v = -log_p.gather(-1, y_v.unsqueeze(-1)).squeeze(-1)
            mean_losses.append(float(ce_v.mean().item()))
            valid_counts.append(n_val)
    return l2_norms, mean_losses, valid_counts


@dataclass
class Hyperparameters(Coqpit):
    """Training hyperparameters configuration."""

    run_name: str = field(
        default="nano_gpt+rms_norm+geglu+gqa+softcap",
        metadata={"help": "Name for this training run"}
    )
    compile_model: bool = field(
        default=False,
        metadata={"help": "Compile model with torch.compile for better performance"}
    )
    find_unused_parameters: bool = field(
        default=False,
        metadata={"help": "Enable DDP find_unused_parameters (only needed for models with conditional branches)"}
    )
    input_bin: str = field(
        default="../data/fineweb10B/fineweb_train_*.bin",
        metadata={"help": "Pattern for training data files (BPE tokenized)"}
    )
    input_val_bin: str = field(
        default="../data/fineweb10B/fineweb_val_*.bin",
        metadata={"help": "Pattern for validation data files (BPE tokenized)"}
    )
    byte_level_training: bool = field(
        default=False,
        metadata={"help": "Enable byte-level training mode"}
    )
    text_data_dir: str = field(
        default="../data/fineweb10B_text",
        metadata={"help": "Directory containing text data (.jsonl files)"}
    )
    byte_data_dir: str = field(
        default="../data/fineweb10B_bytes",
        metadata={"help": "Directory containing byte data (.bin files)"}
    )
    # Rho-1 Selective Language Modeling (SLM) pre-scored binary shards
    slm_data_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory containing pre-scored SLM shards (shard_XXXX_tokens.bin + shard_XXXX_ref_loss.bin)"}
    )
    slm_keep_ratio: float = field(
        default=1.0,
        metadata={"help": "Fraction of highest excess-loss tokens kept during SLM training (e.g. 0.60; 1.0 disables masking)"}
    )
    # Pre-tokenized uint16 binary shards (e.g. 20B mid-training mix without ref_loss)
    token_shard_data_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory containing uint16 token shards (shard_XXXX_tokens.bin)"}
    )
    # Online token-level logit distillation (frozen teacher, top-K + tail mass KL)
    kd_teacher_model: Optional[str] = field(
        default=None,
        metadata={"help": "HuggingFace teacher model ID/path for online logit distillation (e.g. HuggingFaceTB/SmolLM2-1.7B)"}
    )
    kd_alpha: float = field(
        default=0.5,
        metadata={"help": "KD loss weight in (1 - kd_alpha) * CE + kd_alpha * T^2 * KL (active only when kd_teacher_model is set)"}
    )
    kd_temperature: float = field(
        default=1.0,
        metadata={"help": "Softmax temperature for online logit distillation"}
    )
    kd_topk: int = field(
        default=256,
        metadata={"help": "Number of top teacher logits used for top-K + tail-mass KL distillation"}
    )
    kd_chunk_tokens: int = field(
        default=2048,
        metadata={"help": "Chunk size (tokens) for teacher lm_head top-K projection to limit VRAM"}
    )
    # Packed SFT binary shards (assistant-only mask + optional pretraining replay)
    sft_data_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory containing packed SFT shards (sft_tokens.bin + sft_mask.bin)"}
    )
    sft_val_data_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory containing packed SFT validation shards (sft_tokens.bin + sft_mask.bin)"}
    )
    sft_replay_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Optional directory containing shard_*_tokens.bin for pretraining replay during SFT"}
    )
    sft_replay_ratio: float = field(
        default=0.0,
        metadata={"help": "Fraction of SFT sequences (or active loss tokens when bucketed) drawn from sft_replay_dir (e.g. 0.20)"}
    )
    sft_bucket_lengths: str = field(
        default="512,1024,2048,4096",
        metadata={"help": "Comma-separated length buckets for SFTBucketedDataLoader (auto-used when sft_offsets.bin exists)"}
    )
    freeze_engram_table: bool = field(
        default=False,
        metadata={"help": "Freeze the Engram hash embedding table while keeping Engram projection/gating weights trainable"}
    )
    global_token_avg_loss: bool = field(
        default=False,
        metadata={"help": "Normalize gradients by total valid tokens across all grad_accum steps and DDP ranks (Tulu 3 / SmolLM3)"}
    )
    sft_grad_outlier_log: Optional[str] = field(
        default=None,
        metadata={"help": "Optional JSON output path to save top-K highest per-sample logit-gradient-norm examples (T17 telemetry)"}
    )
    sft_grad_outlier_topk: int = field(
        default=50,
        metadata={"help": "Number of highest-gradient-norm samples to track when sft_grad_outlier_log is set"}
    )
    stop_at_step: int = field(
        default=0,
        metadata={"help": "Optional early stop step (0 = run to num_iterations); saves checkpoint and exits cleanly"}
    )
    # HuggingFace streaming mode
    use_hf_streaming: bool = field(
        default=False,
        metadata={"help": "Use HuggingFace streaming datasets instead of binary shards"}
    )
    hf_dataset: str = field(
        default="HuggingFaceFW/fineweb",
        metadata={"help": "HuggingFace dataset name or path"}
    )
    hf_dataset_config: Optional[str] = field(
        default="sample-10BT",
        metadata={"help": "HuggingFace dataset configuration/subset name"}
    )
    hf_text_column: str = field(
        default="text",
        metadata={"help": "Name of the text column in the dataset"}
    )
    hf_split: str = field(
        default="train",
        metadata={"help": "Training split name"}
    )
    hf_val_dataset: Optional[str] = field(
        default=None,
        metadata={"help": "Validation dataset name (defaults to hf_dataset if None)"}
    )
    hf_val_dataset_config: Optional[str] = field(
        default=None,
        metadata={"help": "Validation dataset config (defaults to hf_dataset_config if None)"}
    )
    hf_val_split: str = field(
        default="train",
        metadata={"help": "Validation split name (e.g., 'validation', 'test', 'train')"}
    )
    hf_val_samples: int = field(
        default=1000,
        metadata={"help": "Number of samples for validation (first N samples of val split). Training skips these."}
    )
    hf_shuffle_buffer: int = field(
        default=10000,
        metadata={"help": "Shuffle buffer size for streaming datasets"}
    )
    hf_cache_val_tokens: bool = field(
        default=False,
        metadata={"help": "Cache tokenized validation data locally to avoid redundant fetches"}
    )
    hf_val_cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory for validation token cache (default: data/hf_cache)"}
    )
    hf_val_name: str = field(
        default="val",
        metadata={"help": "Display name for primary HF validation set in logs"}
    )
    hf_val2_dataset: Optional[str] = field(
        default=None,
        metadata={"help": "Optional secondary HF validation dataset name (e.g. 'HuggingFaceFW/fineweb')"}
    )
    hf_val2_dataset_config: Optional[str] = field(
        default=None,
        metadata={"help": "Secondary HF validation dataset config/subset name"}
    )
    hf_val2_split: str = field(
        default="train",
        metadata={"help": "Secondary HF validation split name"}
    )
    hf_val2_text_column: str = field(
        default="text",
        metadata={"help": "Text column name for secondary HF validation dataset"}
    )
    hf_val2_samples: int = field(
        default=2000,
        metadata={"help": "Number of samples to cache for secondary HF validation dataset"}
    )
    hf_val2_name: str = field(
        default="fineweb",
        metadata={"help": "Display name for secondary HF validation set in logs"}
    )
    hf_prefetch_batches: int = field(
        default=4,
        metadata={"help": "Number of batches to prefetch in a background thread for HF streaming (0 disables)"}
    )
    hf_mix_config: Optional[str] = field(
        default=None,
        metadata={"help": "Optional JSON file listing weighted HF streaming sources for MixedHFStreamingDataLoader"}
    )
    hf_max_retries: int = field(
        default=5,
        metadata={"help": "Maximum retries on transient HF Hub / network errors"}
    )
    hf_retry_base_delay: float = field(
        default=1.0,
        metadata={"help": "Base exponential backoff delay in seconds for HF streaming retries"}
    )
    hf_retry_max_delay: float = field(
        default=60.0,
        metadata={"help": "Maximum exponential backoff delay in seconds for HF streaming retries"}
    )
    # Tokenizer configuration
    tokenizer_backend: str = field(
        default="tiktoken",
        metadata={"help": "Tokenizer backend: 'tiktoken' or 'huggingface'"}
    )
    tokenizer_name: str = field(
        default="gpt2",
        metadata={"help": "Tokenizer name (tiktoken encoding or HF model name)"}
    )
    batch_size: int = field(
        default=8 * 64,
        metadata={"help": "Total batch size across all devices"}
    )
    device_batch_size: int = field(
        default=32,
        metadata={"help": "Batch size per device"}
    )
    sequence_length: int = field(
        default=1024,
        metadata={"help": "Maximum sequence length for training"}
    )
    num_iterations: int = field(
        default=5100,
        metadata={"help": "Number of training iterations"}
    )
    learning_rate: float = field(
        default=0.001,
        metadata={"help": "Learning rate for optimizer"}
    )
    warmup_iters: int = field(
        default=250,
        metadata={"help": "Number of warmup iterations"}
    )
    warmdown_iters: int = field(
        default=2000,
        metadata={"help": "Number of warmdown iterations"}
    )
    final_lr_frac: float = field(
        default=0.0,
        metadata={"help": "Warmdown floor as a fraction of peak learning rate"}
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed for deterministic initialization"}
    )
    context_schedule: Optional[str] = field(
        default=None,
        metadata={"help": "Multi-stage context schedule, e.g. '0:512,2000:2048,40531:4096'"}
    )
    ema_last_steps: int = field(
        default=0,
        metadata={"help": "Trailing weight EMA window in steps (0 = disabled)"}
    )
    weight_decay: float = field(
        default=0,
        metadata={"help": "Weight decay coefficient"}
    )
    val_loss_every: int = field(
        default=125,
        metadata={"help": "Validate every N iterations"}
    )
    val_tokens: int = field(
        default=10485760,
        metadata={"help": "Number of tokens for validation"}
    )
    save_every: int = field(
        default=5000,
        metadata={"help": "Save checkpoint every N iterations"}
    )
    save_late_every: int = field(
        default=0,
        metadata={"help": "Save checkpoint every N iterations during the final save_late_frac of training (0 disables)"}
    )
    save_late_frac: float = field(
        default=0.0,
        metadata={"help": "Fraction of num_iterations at the end of training for dense save_late_every saves (0.0 disables, e.g. 0.10)"}
    )
    keep_last_n_checkpoints: int = field(
        default=1,
        metadata={"help": "Number of recent checkpoints to keep"}
    )
    save_milestone_every: int = field(
        default=10000,
        metadata={"help": "Preserve checkpoints every N steps from keep_last_n_checkpoints deletion (0 disables)"}
    )
    milestone_steps: Optional[str] = field(
        default=None,
        metadata={"help": "Comma-separated explicit milestone steps to preserve from checkpoint deletion (e.g. '40000')"}
    )
    grad_clip: float = field(
        default=0.0,
        metadata={"help": "Max L2 gradient norm clipping threshold (0.0 disables; clips AdamW/non-Aurora params when using Aurora, or all params otherwise)"}
    )
    save_best_model: bool = field(
        default=True,
        metadata={"help": "Save best model based on validation loss"}
    )
    precision: str = field(
        default="bfloat16",
        metadata={"help": "Training precision (float32 or bfloat16)"}
    )
    optimizer_name: str = field(
        default="Adam",
        metadata={"help": "Optimizer name (Adam, AdamW, etc.)"}
    )
    optimizer_args: dict = field(
        default_factory=lambda: {
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": 0.0,
        },
        metadata={"help": "Optimizer arguments"}
    )


class TeeLogger:
    """Logger that writes to both terminal and file."""

    def __init__(self, filename: str):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()

    def isatty(self):
        return hasattr(self.terminal, "isatty") and self.terminal.isatty()

    def fileno(self):
        return self.terminal.fileno()


class Trainer:
    """Main trainer class handling the training loop and validation."""

    def __init__(
        self, args: Hyperparameters, model_name: str, config_path: Optional[str] = None
    ):
        self.args = args

        self.setup_distributed()
        self.setup_model(model_name, config_path)
        self.setup_optimization()
        self.setup_data_loaders()
        if self.is_master:
            self.setup_logging()

        # Track best validation loss for checkpointing
        self.best_val_loss = float('inf')



    def setup_distributed(self):
        """Initialize distributed training setup."""
        assert torch.cuda.is_available()
        dist.init_process_group(
            backend="nccl", init_method="env://", timeout=datetime.timedelta(minutes=30)
        )
        self.rank = int(os.environ["RANK"])
        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.world_size = int(os.environ["WORLD_SIZE"])
        self.device = f"cuda:{self.local_rank}"
        self.is_master = self.rank == 0
        torch.cuda.set_device(self.device)

    def setup_model(self, model_name: str, config_path: Optional[str]):
        """Initialize model and move to GPU."""
        self.model_config, model_cls = get_model(model_name)

        if config_path:
            self.model_config.load_json(config_path)

        # Override Hyperparameters with matching model_config attributes
        cli_slm_keep_ratio = getattr(self.args, "slm_keep_ratio", 1.0)
        cli_optimizer_override = getattr(self.args, "_cli_optimizer_override", None)
        overridden_params = []
        for key, value in self.model_config.to_dict().items():
            if key in ("kd_alpha", "kd_temperature"):
                continue
            if hasattr(self.args, key):
                old_value = getattr(self.args, key)
                if old_value != value:
                    overridden_params.append((key, old_value, value))
                setattr(self.args, key, value)

        # Apply explicit JSON config overrides for Hyperparameters keys (parity with train.py)
        if config_path:
            _apply_json_overrides(self.args, config_path)

        # Explicit CLI --optimizer overrides model_config and JSON optimizer_name
        if cli_optimizer_override:
            self.args.optimizer_name = cli_optimizer_override
        if self.args.optimizer_name.lower() == "adamw":
            opt_args = dict(getattr(self.args, "optimizer_args", None) or {})
            if getattr(self.args, "weight_decay", 0) is not None:
                opt_args["weight_decay"] = float(self.args.weight_decay)
            self.args.optimizer_args = opt_args

        # Propagate explicit CLI --slm_keep_ratio if config did not set one
        if (
            cli_slm_keep_ratio != 1.0
            and getattr(self.args, "slm_keep_ratio", 1.0) == 1.0
        ):
            self.args.slm_keep_ratio = cli_slm_keep_ratio
        if hasattr(self.model_config, "slm_keep_ratio"):
            self.model_config.slm_keep_ratio = self.args.slm_keep_ratio

        # Propagate online KD settings only when kd_teacher_model is configured
        if getattr(self.args, "kd_teacher_model", None):
            if hasattr(self.model_config, "kd_alpha"):
                self.model_config.kd_alpha = float(self.args.kd_alpha)
            if hasattr(self.model_config, "kd_temperature"):
                self.model_config.kd_temperature = float(self.args.kd_temperature)
        else:
            if hasattr(self.model_config, "kd_alpha"):
                self.model_config.kd_alpha = 0.0

        # Log overridden parameters (only on master process)
        if overridden_params and self.is_master:
            print_rank0("Hyperparameters overridden by model config:")
            for key, old_val, new_val in overridden_params:
                print_rank0(f"  {key}: {old_val} -> {new_val}")

        # Validate vocab size for byte-level training
        if self.args.byte_level_training:
            if hasattr(self.model_config, 'vocab_size') and self.model_config.vocab_size != 256:
                raise ValueError(
                    f"Byte-level training requires vocab_size=256, but model config has vocab_size={self.model_config.vocab_size}. "
                    f"Please update your model configuration for byte-level training."
                )
            elif hasattr(self.model_config, 'vocab_size'):
                print_rank0(f"✓ Vocab size validation passed: {self.model_config.vocab_size} (suitable for byte-level training)")

        # Seed deterministically on all ranks before model init (parity with train.py)
        set_seed(self.args.seed)
        self.model = model_cls(self.model_config).cuda()

        if getattr(self.args, "freeze_engram_table", False):
            frozen_names = freeze_engram_table(self.model)
            if self.is_master:
                frozen_numel = sum(
                    p.numel() for n, p in self.model.named_parameters() if n in frozen_names
                )
                print_rank0(
                    f"Frozen Engram table params ({frozen_numel:,} params): {frozen_names}"
                )

        self._grad_outlier_heap: List[Tuple[float, int, Dict[str, Any]]] = []
        self._grad_outlier_seq: int = 0

        if self.args.compile_model:
            print_rank0("Compiling the model...")
            self.model = torch.compile(self.model)
            print_rank0("✓ Model compilation passed")

        self.model = DDP(
            self.model,
            device_ids=[self.local_rank],
            find_unused_parameters=self.args.find_unused_parameters,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=128,
        )
        self.raw_model = self.model.module
        self.ctx = autocast(
            device_type="cuda", dtype=torch.bfloat16 if self.args.precision == "bfloat16" else torch.float32
        )
        self.kd_teacher = None
        self._setup_kd_teacher()

    def _setup_kd_teacher(self):
        """Load frozen HuggingFace teacher model for online token-level logit KD."""
        teacher_id = getattr(self.args, "kd_teacher_model", None)
        if not teacher_id:
            self.kd_teacher = None
            return
        # Avoid local bla_gpt/kernels/ shadowing HuggingFace's optional `kernels` package
        import transformers.utils.import_utils as _tf_import_utils
        _tf_import_utils.is_kernels_available = lambda *a, **kw: False
        import transformers.modeling_utils as _tf_modeling_utils
        _tf_modeling_utils.is_kernels_available = lambda *a, **kw: False
        from transformers import AutoModelForCausalLM

        if self.is_master:
            print_rank0(
                f"Loading frozen KD teacher: {teacher_id} "
                f"(alpha={self.args.kd_alpha}, T={self.args.kd_temperature}, topk={self.args.kd_topk})"
            )
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            use_kernels=False,
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if torch.cuda.is_available():
            teacher = teacher.cuda()
        teacher_vocab = getattr(getattr(teacher, "config", None), "vocab_size", None)
        student_vocab = getattr(self.model_config, "vocab_size", None)
        if teacher_vocab is not None and student_vocab is not None and int(teacher_vocab) != int(student_vocab):
            raise ValueError(
                f"KD teacher vocab_size ({teacher_vocab}) does not match student vocab_size ({student_vocab})"
            )
        self.kd_teacher = teacher
        if self.is_master:
            n_params = sum(p.numel() for p in teacher.parameters())
            print_rank0(f"✓ Frozen KD teacher ready ({n_params / 1e6:.2f}M params, vocab={teacher_vocab})")

    def setup_optimization(self):
        """Initialize optimizer and learning rate scheduler."""
        self.optimizer = get_optimizer(
            self.args.optimizer_name,
            self.args.optimizer_args,
            self.args.learning_rate,
            self.raw_model
        )

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, self.get_lr_schedule()
        )

    def get_lr_schedule(self):
        """Create WSD learning rate schedule function (parity with train.py)."""

        def schedule(it):
            return compute_wsd_lr_multiplier(
                it=it,
                num_iterations=self.args.num_iterations,
                warmup_iters=self.args.warmup_iters,
                warmdown_iters=self.args.warmdown_iters,
                final_lr_frac=self.args.final_lr_frac,
            )

        return schedule

    def setup_data_loaders(self):
        """Initialize training and validation data loaders."""
        if self.args.sft_data_dir:
            self._setup_sft_loaders()
        elif self.args.slm_data_dir:
            self._setup_slm_loaders()
        elif self.args.token_shard_data_dir:
            self._setup_token_shard_loaders()
        elif self.args.use_hf_streaming:
            self._setup_hf_streaming_loaders()
        elif self.args.byte_level_training:
            self._setup_byte_level_loaders()
        else:
            self._setup_binary_shard_loaders()

        self.train_accumulation_steps = self.args.batch_size // (
            self.args.device_batch_size * self.world_size
        )
        self.target_tokens_per_step = self.args.batch_size * self.args.sequence_length
        self.context_schedule = parse_context_schedule(self.args.context_schedule)
        self._active_seq_length = self.args.sequence_length

        self.val_steps = self.args.val_tokens // (
            self.args.device_batch_size * self.args.sequence_length * self.world_size
        )

        if self.is_master:
            print_rank0(f"Data loader setup complete:")
            print_rank0(f"  Training accumulation steps: {self.train_accumulation_steps}")
            print_rank0(f"  Validation steps: {self.val_steps}")
            if self.context_schedule:
                print_rank0(f"  Context schedule: {self.context_schedule}")

    def _setup_sft_loaders(self):
        """Set up SFT data loader (length-bucketed single-conversation or packed + optional replay)."""
        use_bucketed = os.path.exists(os.path.join(self.args.sft_data_dir, "sft_offsets.bin"))
        buckets = tuple(
            int(b.strip())
            for b in getattr(self.args, "sft_bucket_lengths", "512,1024,2048,4096").split(",")
            if b.strip()
        )
        micro_token_budget = self.args.device_batch_size * self.args.sequence_length

        if self.is_master:
            mode_label = "bucketed single-conversation" if use_bucketed else "packed"
            print_rank0(f"Setting up {mode_label} SFT data loader...")
            print_rank0(f"  SFT data dir: {self.args.sft_data_dir}")
            print_rank0(f"  SFT replay dir: {self.args.sft_replay_dir} (ratio={self.args.sft_replay_ratio})")
            if use_bucketed:
                print_rank0(f"  Buckets: {buckets}, micro_token_budget={micro_token_budget}")

        if use_bucketed:
            self.train_loader = SFTBucketedDataLoader(
                sft_data_dir=self.args.sft_data_dir,
                micro_token_budget=micro_token_budget,
                max_seq_len=self.args.sequence_length,
                process_rank=self.rank,
                num_processes=self.world_size,
                buckets=buckets,
                replay_data_dir=self.args.sft_replay_dir,
                replay_ratio=self.args.sft_replay_ratio,
                seed=self.args.seed,
            )
        else:
            self.train_loader = SFTPackedDataLoader(
                self.args.sft_data_dir,
                self.args.device_batch_size,
                self.args.sequence_length,
                self.rank,
                self.world_size,
                replay_data_dir=self.args.sft_replay_dir,
                replay_ratio=self.args.sft_replay_ratio,
            )

        self.val_loaders: Dict[str, Any] = {}
        if self.args.sft_val_data_dir:
            val_bucketed = os.path.exists(os.path.join(self.args.sft_val_data_dir, "sft_offsets.bin"))
            if val_bucketed:
                self.val_loader = SFTBucketedDataLoader(
                    sft_data_dir=self.args.sft_val_data_dir,
                    micro_token_budget=micro_token_budget,
                    max_seq_len=self.args.sequence_length,
                    process_rank=self.rank,
                    num_processes=self.world_size,
                    buckets=buckets,
                    replay_data_dir=None,
                    replay_ratio=0.0,
                    seed=self.args.seed,
                )
            else:
                self.val_loader = SFTPackedDataLoader(
                    self.args.sft_val_data_dir,
                    self.args.device_batch_size,
                    self.args.sequence_length,
                    self.rank,
                    self.world_size,
                    replay_data_dir=None,
                    replay_ratio=0.0,
                )
            self.val_loaders["sft_val"] = self.val_loader
        else:
            self.val_loader = self.train_loader
            self.val_loaders["sft_train"] = self.val_loader

        if self.is_master:
            print_rank0(
                f"  SFT sequences: {self.train_loader.num_sft_seqs:,} "
                f"({self.train_loader.ntok_total:,} tokens), "
                f"replay_seqs={self.train_loader.total_replay_seqs:,}"
            )
            print_rank0(f"  Validation sets: {list(self.val_loaders.keys())}")

    def _setup_slm_loaders(self):
        """Set up pre-scored Rho-1 SLM training shards + validation loaders."""
        if self.is_master:
            print_rank0("Setting up Rho-1 SLM pre-scored shard data loader...")
            print_rank0(f"  SLM data dir: {self.args.slm_data_dir}")
            print_rank0(f"  SLM keep ratio: {self.args.slm_keep_ratio}")

        self.train_loader = SLMShardDataLoader(
            self.args.slm_data_dir,
            self.args.device_batch_size,
            self.args.sequence_length,
            self.rank,
            self.world_size,
        )

        # Validation: reuse dual cached HF validation loaders when configured, else binary shards
        if self.args.use_hf_streaming or self.args.hf_cache_val_tokens:
            self.tokenizer = TokenizerWrapper(
                TokenizerConfig(
                    backend=self.args.tokenizer_backend,
                    name=self.args.tokenizer_name,
                )
            )
            val_dataset = self.args.hf_val_dataset or self.args.hf_dataset
            val_config_name = self.args.hf_val_dataset_config or self.args.hf_dataset_config
            val_config = HFDatasetConfig(
                dataset_name=val_dataset,
                dataset_config=val_config_name,
                split=self.args.hf_val_split,
                text_column=self.args.hf_text_column,
                shuffle_buffer_size=0,
                seed=self.args.seed,
                take_samples=self.args.hf_val_samples,
                cache_tokens=True,
                cache_dir=self.args.hf_val_cache_dir,
                prefetch_batches=0,
                max_retries=self.args.hf_max_retries,
                retry_base_delay=self.args.hf_retry_base_delay,
                retry_max_delay=self.args.hf_retry_max_delay,
            )
            self.val_loader = CachedHFValidationLoader(
                val_config,
                self.tokenizer,
                self.args.device_batch_size,
                self.args.sequence_length,
                self.rank,
                self.world_size,
                self.args.tokenizer_backend,
                self.args.tokenizer_name,
            )
            self.val_loaders: Dict[str, Any] = {self.args.hf_val_name: self.val_loader}

            if self.args.hf_val2_dataset:
                val2_config = HFDatasetConfig(
                    dataset_name=self.args.hf_val2_dataset,
                    dataset_config=self.args.hf_val2_dataset_config,
                    split=self.args.hf_val2_split,
                    text_column=self.args.hf_val2_text_column,
                    shuffle_buffer_size=0,
                    seed=self.args.seed,
                    take_samples=self.args.hf_val2_samples,
                    cache_tokens=True,
                    cache_dir=self.args.hf_val_cache_dir,
                    prefetch_batches=0,
                    max_retries=self.args.hf_max_retries,
                    retry_base_delay=self.args.hf_retry_base_delay,
                    retry_max_delay=self.args.hf_retry_max_delay,
                )
                self.val_loaders[self.args.hf_val2_name] = CachedHFValidationLoader(
                    val2_config,
                    self.tokenizer,
                    self.args.device_batch_size,
                    self.args.sequence_length,
                    self.rank,
                    self.world_size,
                    self.args.tokenizer_backend,
                    self.args.tokenizer_name,
                )
        else:
            self.val_loader = DistributedDataLoader(
                self.args.input_val_bin,
                self.args.device_batch_size,
                self.args.sequence_length,
                self.rank,
                self.world_size,
                byte_level_training=self.args.byte_level_training,
            )
            self.val_loaders = {"val": self.val_loader}

        if self.is_master:
            print_rank0(
                f"  SLM shards: {len(self.train_loader.token_files)} "
                f"({self.train_loader.total_blocks:,} blocks, {self.train_loader.ntok_total:,} tokens)"
            )
            print_rank0(f"  Validation sets: {list(self.val_loaders.keys())}")

    def _setup_token_shard_loaders(self):
        """Set up pre-tokenized uint16 shard training loader + dual validation loaders."""
        if self.is_master:
            print_rank0("Setting up pre-tokenized uint16 shard data loader...")
            print_rank0(f"  Token shard dir: {self.args.token_shard_data_dir}")

        self.train_loader = TokenShardDataLoader(
            self.args.token_shard_data_dir,
            self.args.device_batch_size,
            self.args.sequence_length,
            self.rank,
            self.world_size,
        )

        # Validation: reuse dual cached HF validation loaders when configured, else binary shards
        if self.args.use_hf_streaming or self.args.hf_cache_val_tokens:
            self.tokenizer = TokenizerWrapper(
                TokenizerConfig(
                    backend=self.args.tokenizer_backend,
                    name=self.args.tokenizer_name,
                )
            )
            val_dataset = self.args.hf_val_dataset or self.args.hf_dataset
            val_config_name = self.args.hf_val_dataset_config or self.args.hf_dataset_config
            val_config = HFDatasetConfig(
                dataset_name=val_dataset,
                dataset_config=val_config_name,
                split=self.args.hf_val_split,
                text_column=self.args.hf_text_column,
                shuffle_buffer_size=0,
                seed=self.args.seed,
                take_samples=self.args.hf_val_samples,
                cache_tokens=True,
                cache_dir=self.args.hf_val_cache_dir,
                prefetch_batches=0,
                max_retries=self.args.hf_max_retries,
                retry_base_delay=self.args.hf_retry_base_delay,
                retry_max_delay=self.args.hf_retry_max_delay,
            )
            self.val_loader = CachedHFValidationLoader(
                val_config,
                self.tokenizer,
                self.args.device_batch_size,
                self.args.sequence_length,
                self.rank,
                self.world_size,
                self.args.tokenizer_backend,
                self.args.tokenizer_name,
            )
            self.val_loaders: Dict[str, Any] = {self.args.hf_val_name: self.val_loader}

            if self.args.hf_val2_dataset:
                val2_config = HFDatasetConfig(
                    dataset_name=self.args.hf_val2_dataset,
                    dataset_config=self.args.hf_val2_dataset_config,
                    split=self.args.hf_val2_split,
                    text_column=self.args.hf_val2_text_column,
                    shuffle_buffer_size=0,
                    seed=self.args.seed,
                    take_samples=self.args.hf_val2_samples,
                    cache_tokens=True,
                    cache_dir=self.args.hf_val_cache_dir,
                    prefetch_batches=0,
                    max_retries=self.args.hf_max_retries,
                    retry_base_delay=self.args.hf_retry_base_delay,
                    retry_max_delay=self.args.hf_retry_max_delay,
                )
                self.val_loaders[self.args.hf_val2_name] = CachedHFValidationLoader(
                    val2_config,
                    self.tokenizer,
                    self.args.device_batch_size,
                    self.args.sequence_length,
                    self.rank,
                    self.world_size,
                    self.args.tokenizer_backend,
                    self.args.tokenizer_name,
                )
        else:
            self.val_loader = DistributedDataLoader(
                self.args.input_val_bin,
                self.args.device_batch_size,
                self.args.sequence_length,
                self.rank,
                self.world_size,
                byte_level_training=self.args.byte_level_training,
            )
            self.val_loaders = {"val": self.val_loader}

        if self.is_master:
            print_rank0(
                f"  Token shards: {len(self.train_loader.token_files)} "
                f"({self.train_loader.total_blocks:,} blocks, {self.train_loader.ntok_total:,} tokens)"
            )
            print_rank0(f"  Validation sets: {list(self.val_loaders.keys())}")

    def _setup_hf_streaming_loaders(self):
        """Set up HuggingFace streaming data loaders."""
        if self.is_master:
            print_rank0("Setting up HuggingFace streaming data loaders...")
            print_rank0(f"  Dataset: {self.args.hf_dataset}")
            print_rank0(f"  Config: {self.args.hf_dataset_config}")
            print_rank0(f"  Text column: {self.args.hf_text_column}")

        # Initialize tokenizer
        self.tokenizer = TokenizerWrapper(
            TokenizerConfig(
                backend=self.args.tokenizer_backend,
                name=self.args.tokenizer_name,
            )
        )

        if self.is_master:
            print_rank0(f"  Tokenizer: {self.tokenizer}")

        # Validate vocab size against model config
        model_vocab_size = getattr(self.model_config, 'vocab_size', None)
        if model_vocab_size and model_vocab_size != self.tokenizer.vocab_size:
            if self.is_master:
                print_rank0(
                    f"  WARNING: Model vocab_size ({model_vocab_size}) != tokenizer vocab_size ({self.tokenizer.vocab_size})"
                )

        # Validation dataset config
        val_dataset = self.args.hf_val_dataset or self.args.hf_dataset
        val_config_name = self.args.hf_val_dataset_config or self.args.hf_dataset_config

        # Check if train and val use the same data source (need skip/take to prevent overlap)
        same_source = (
            val_dataset == self.args.hf_dataset
            and val_config_name == self.args.hf_dataset_config
            and self.args.hf_val_split == self.args.hf_split
        )

        # Training dataset config
        train_config = HFDatasetConfig(
            dataset_name=self.args.hf_dataset,
            dataset_config=self.args.hf_dataset_config,
            split=self.args.hf_split,
            text_column=self.args.hf_text_column,
            shuffle_buffer_size=self.args.hf_shuffle_buffer,
            seed=self.args.seed,
            # Skip validation samples if using same source
            skip_samples=self.args.hf_val_samples if same_source else 0,
            prefetch_batches=self.args.hf_prefetch_batches,
            max_retries=self.args.hf_max_retries,
            retry_base_delay=self.args.hf_retry_base_delay,
            retry_max_delay=self.args.hf_retry_max_delay,
        )

        val_config = HFDatasetConfig(
            dataset_name=val_dataset,
            dataset_config=val_config_name,
            split=self.args.hf_val_split,
            text_column=self.args.hf_text_column,
            shuffle_buffer_size=0,  # No shuffling for validation - ensures consistent samples
            seed=self.args.seed,
            # Take only N samples if using same source or mixed streaming config
            take_samples=self.args.hf_val_samples if (same_source or self.args.hf_mix_config) else None,
            # Caching options
            cache_tokens=self.args.hf_cache_val_tokens,
            cache_dir=self.args.hf_val_cache_dir,
            prefetch_batches=0,
            max_retries=self.args.hf_max_retries,
            retry_base_delay=self.args.hf_retry_base_delay,
            retry_max_delay=self.args.hf_retry_max_delay,
        )

        try:
            if self.args.hf_mix_config:
                with open(self.args.hf_mix_config, "r") as f:
                    mix_sources = json.load(f)
                if self.is_master:
                    print_rank0(f"  Mixed HF streaming config: {self.args.hf_mix_config} ({len(mix_sources)} sources)")
                self.train_loader = MixedHFStreamingDataLoader(
                    sources=mix_sources,
                    tokenizer=self.tokenizer,
                    batch_size=self.args.device_batch_size,
                    seq_length=self.args.sequence_length,
                    process_rank=self.rank,
                    num_processes=self.world_size,
                    seed=self.args.seed,
                    prefetch_batches=self.args.hf_prefetch_batches,
                    max_retries=self.args.hf_max_retries,
                    retry_base_delay=self.args.hf_retry_base_delay,
                    retry_max_delay=self.args.hf_retry_max_delay,
                )
            else:
                self.train_loader = HFStreamingDataLoader(
                    train_config,
                    self.tokenizer,
                    self.args.device_batch_size,
                    self.args.sequence_length,
                    self.rank,
                    self.world_size,
                )

            # Use cached loader for validation when caching is enabled
            if self.args.hf_cache_val_tokens:
                self.val_loader = CachedHFValidationLoader(
                    val_config,
                    self.tokenizer,
                    self.args.device_batch_size,
                    self.args.sequence_length,
                    self.rank,
                    self.world_size,
                    self.args.tokenizer_backend,
                    self.args.tokenizer_name,
                    base_dataset=(
                        getattr(self.train_loader, "_base_dataset_template", None)
                        if same_source
                        else None
                    ),
                )
            else:
                self.val_loader = HFStreamingDataLoader(
                    val_config,
                    self.tokenizer,
                    self.args.device_batch_size,
                    self.args.sequence_length,
                    self.rank,
                    self.world_size,
                )

            self.val_loaders: Dict[str, Any] = {self.args.hf_val_name: self.val_loader}

            # Optional secondary validation dataset (e.g. FineWeb held-out text slice for dual BPB)
            if self.args.hf_val2_dataset:
                val2_config = HFDatasetConfig(
                    dataset_name=self.args.hf_val2_dataset,
                    dataset_config=self.args.hf_val2_dataset_config,
                    split=self.args.hf_val2_split,
                    text_column=self.args.hf_val2_text_column,
                    shuffle_buffer_size=0,
                    seed=self.args.seed,
                    take_samples=self.args.hf_val2_samples,
                    cache_tokens=True,
                    cache_dir=self.args.hf_val_cache_dir,
                    prefetch_batches=0,
                    max_retries=self.args.hf_max_retries,
                    retry_base_delay=self.args.hf_retry_base_delay,
                    retry_max_delay=self.args.hf_retry_max_delay,
                )
                self.val_loaders[self.args.hf_val2_name] = CachedHFValidationLoader(
                    val2_config,
                    self.tokenizer,
                    self.args.device_batch_size,
                    self.args.sequence_length,
                    self.rank,
                    self.world_size,
                    self.args.tokenizer_backend,
                    self.args.tokenizer_name,
                )
        except Exception as e:
            if self.is_master:
                print_rank0(f"Error setting up HF streaming loaders: {e}")
                print_rank0("\nTroubleshooting:")
                print_rank0(f"- Check dataset name: {self.args.hf_dataset}")
                print_rank0(f"- Check dataset config: {self.args.hf_dataset_config}")
                print_rank0(f"- Check text column: {self.args.hf_text_column}")
                print_rank0("- Ensure you have internet access for streaming")
            raise

        if self.is_master:
            print_rank0(f"  HF streaming loaders initialized successfully")
            if same_source:
                print_rank0(f"  Train/val split: first {self.args.hf_val_samples} samples → validation, rest → training")
            else:
                print_rank0(f"  Using separate validation source: {val_dataset}/{val_config_name} split={self.args.hf_val_split}")
            if self.args.hf_cache_val_tokens:
                print_rank0(f"  Validation caching: enabled (dir: {self.args.hf_val_cache_dir or 'data/hf_cache'})")

    def _setup_byte_level_loaders(self):
        """Set up byte-level binary shard data loaders."""
        if self.is_master:
            print_rank0("Setting up byte-level training data loaders...")

        train_pattern = os.path.join(self.args.byte_data_dir, "fineweb_train_*.bin")
        val_pattern = os.path.join(self.args.byte_data_dir, "fineweb_val_*.bin")

        train_files = glob.glob(train_pattern)
        val_files = glob.glob(val_pattern)

        if not train_files:
            raise ValueError(
                f"No byte-level training files found at {train_pattern}. "
                f"Please generate byte data using fineweb_bytes.py first."
            )

        if not val_files:
            if self.is_master:
                print_rank0(f"No validation files found at {val_pattern}")
                print_rank0("Using training files for validation...")
            val_pattern = train_pattern

        if self.is_master:
            print_rank0(f"Using binary files for byte-level training")
            print_rank0(f"Training files: {len(glob.glob(train_pattern))}")
            print_rank0(f"Validation files: {len(glob.glob(val_pattern))}")

        self._create_distributed_loaders(train_pattern, val_pattern, byte_level=True)

    def _setup_binary_shard_loaders(self):
        """Set up BPE token binary shard data loaders."""
        train_pattern = self.args.input_bin
        val_pattern = self.args.input_val_bin

        if self.is_master:
            print_rank0("Setting up BPE token-level training data loaders...")
            print_rank0(f"Training pattern: {train_pattern}")
            print_rank0(f"Validation pattern: {val_pattern}")

        self._create_distributed_loaders(train_pattern, val_pattern, byte_level=False)

    def _create_distributed_loaders(self, train_pattern: str, val_pattern: str, byte_level: bool):
        """Create distributed data loaders from file patterns."""
        try:
            self.train_loader = DistributedDataLoader(
                train_pattern,
                self.args.device_batch_size,
                self.args.sequence_length,
                self.rank,
                self.world_size,
                byte_level,
            )

            self.val_loader = DistributedDataLoader(
                val_pattern,
                self.args.device_batch_size,
                self.args.sequence_length,
                self.rank,
                self.world_size,
                byte_level,
            )
        except Exception as e:
            if self.is_master:
                print_rank0(f"Error setting up data loaders: {e}")
                print_rank0("\nTroubleshooting:")
                if byte_level:
                    print_rank0("For byte-level training:")
                    print_rank0(f"- Ensure byte data directory exists: {self.args.byte_data_dir}")
                    print_rank0("- Run: cd ../data && python fineweb_bytes.py --version 10B")
                else:
                    print_rank0("For BPE token training:")
                    print_rank0(f"- Check input_bin path: {self.args.input_bin}")
                    print_rank0(f"- Check input_val_bin path: {self.args.input_val_bin}")
                    print_rank0("- Run: cd ../data && python fineweb.py --version 10B")
            raise

        if self.is_master:
            print_rank0(f"  Total training tokens: {self.train_loader.ntok_total:,}")
            print_rank0(f"  Total validation tokens: {self.val_loader.ntok_total:,}")
            if byte_level:
                print_rank0(f"  Vocabulary size: 256 (byte-level)")
            else:
                print_rank0(f"  Vocabulary size: {getattr(self.model_config, 'vocab_size', 'Unknown')}")

    def setup_logging(self):
        """Initialize logging directory and files."""
        run_num = 0
        self.run_id = f"{self.args.run_name}_{run_num}"
        self.logdir = f"logs/{self.run_id}/"

        while os.path.exists(self.logdir):
            run_num += 1
            self.run_id = f"{self.args.run_name}_{run_num}"
            self.logdir = f"logs/{self.run_id}/"

        os.makedirs(self.logdir, exist_ok=True)
        self.logfile = f"logs/{self.run_id}.txt"

        sys.stdout = TeeLogger(self.logfile)
        self._log_initial_info()

    def _format_number(self, num):
        """Format a number in human-readable format (e.g., 1.2M, 345K, 1.5B)."""
        if num >= 1e9:
            return f"{num / 1e9:.1f}B"
        elif num >= 1e6:
            return f"{num / 1e6:.1f}M"
        elif num >= 1e3:
            return f"{num / 1e3:.1f}K"
        else:
            return str(num)

    def _count_parameters(self):
        """Count the total number of parameters in the model."""
        total_params = sum(p.numel() for p in self.raw_model.parameters())
        trainable_params = sum(p.numel() for p in self.raw_model.parameters() if p.requires_grad)
        return total_params, trainable_params

    def _log_initial_info(self):
        """Log initial information about the training run."""

        print_rank0(
            f"Running pytorch {torch.__version__} compiled for CUDA {torch.version.cuda}"
        )

        # Log model parameter count
        total_params, trainable_params = self._count_parameters()
        total_formatted = self._format_number(total_params)
        trainable_formatted = self._format_number(trainable_params)
        print_rank0(f"Model parameters: {total_formatted} total ({total_params:,}), {trainable_formatted} trainable ({trainable_params:,})")

        print_rank0("=" * 100)
        if self.args.sft_data_dir:
            print_rank0("Data mode: Packed SFT (assistant-only mask + optional replay)")
            print_rank0(f"  SFT dir: {self.args.sft_data_dir}")
            print_rank0(f"  SFT replay dir: {self.args.sft_replay_dir} (ratio={self.args.sft_replay_ratio})")
            print_rank0(f"  Optimizer: {self.args.optimizer_name}")
            print_rank0(f"  Vocab size: {getattr(self.model_config, 'vocab_size', 'Unknown')}")
        elif self.args.slm_data_dir:
            print_rank0("Data mode: Rho-1 SLM pre-scored shards")
            print_rank0(f"  SLM dir: {self.args.slm_data_dir}")
            print_rank0(f"  SLM keep ratio: {self.args.slm_keep_ratio}")
            print_rank0(f"  Vocab size: {getattr(self.model_config, 'vocab_size', 'Unknown')}")
        elif self.args.use_hf_streaming:
            print_rank0("Data mode: HuggingFace Streaming")
            print_rank0(f"  Dataset: {self.args.hf_dataset} ({self.args.hf_dataset_config})")
            print_rank0(f"  Tokenizer: {self.args.tokenizer_backend}/{self.args.tokenizer_name}")
            if hasattr(self, 'tokenizer'):
                print_rank0(f"  Vocab size: {self.tokenizer.vocab_size}")
        elif self.args.byte_level_training:
            print_rank0("Data mode: Byte-level (binary shards)")
            print_rank0(f"  Data directory: {self.args.byte_data_dir}")
            print_rank0(f"  Vocab size: 256 (bytes)")
        else:
            print_rank0("Data mode: BPE tokens (binary shards)")
            print_rank0(f"  Train pattern: {self.args.input_bin}")
            print_rank0(f"  Vocab size: {getattr(self.model_config, 'vocab_size', 'Unknown')}")
        print_rank0("=" * 100)

    def _validate_one(self, loader) -> Dict[str, Optional[float]]:
        """Run validation on a single loader and return {'loss', 'bpb', 'steps'}."""
        self.model.eval()
        loader.reset()
        val_steps = (
            loader.num_eval_steps(self.val_steps)
            if hasattr(loader, "num_eval_steps")
            else self.val_steps
        )
        val_loss = torch.zeros((), device=self.device if torch.cuda.is_available() else "cpu")

        with torch.no_grad():
            for _ in range(val_steps):
                x_val, y_val = loader.next_batch()
                with self.ctx:
                    _, loss = self.model(x_val, y_val)

                    if isinstance(loss, dict):
                        loss = loss["total"]
                    val_loss = val_loss + loss.detach()

        if dist.is_initialized():
            dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
        mean_loss = float((val_loss / val_steps).item())
        bpb = loader.bpb_from_loss(mean_loss) if hasattr(loader, "bpb_from_loss") else None
        return {"loss": mean_loss, "bpb": bpb, "steps": val_steps}

    def validate_all(self) -> Dict[str, Dict[str, Optional[float]]]:
        """Run validation on all configured validation loaders (dual BPB validation)."""
        loaders = getattr(self, "val_loaders", None)
        if not loaders:
            loaders = {"val": self.val_loader}
        results: Dict[str, Dict[str, Optional[float]]] = {}
        for name, loader in loaders.items():
            results[name] = self._validate_one(loader)
        self._last_val_metrics = results
        return results

    def validate(self) -> float:
        """Run validation loop and return primary validation loss."""
        results = self.validate_all()
        primary = next(iter(results.values()))
        return float(primary["loss"])

    def save_checkpoint(
        self,
        step: int,
        val_loss: Optional[float] = None,
        dataloader_state: Optional[Dict[str, Any]] = None,
    ):
        """Save model checkpoint with complete training state for resumption."""
        log = {
            "step": step,
            "model_config": self.model_config.to_dict(),
            "train_config": self.args.to_dict(),
            "model": getattr(self.raw_model, "_orig_mod", self.raw_model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "rng_state": {
                "torch": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }

        # Save dataloader state (stream cursor state_dict or binary shard cursor)
        if dataloader_state is not None:
            log["dataloader_state"] = dataloader_state
        elif hasattr(self.train_loader, "state_dict"):
            log["dataloader_state"] = self.train_loader.state_dict()
        elif hasattr(self.train_loader, "current_shard") and hasattr(self.train_loader, "current_position"):
            log["dataloader_state"] = {
                "current_shard": self.train_loader.current_shard,
                "current_position": self.train_loader.current_position,
            }

        if val_loss is not None:
            log["val_loss"] = val_loss

        checkpoint_path = f"{self.logdir}/state_step{step:06d}.pt"
        torch.save(log, checkpoint_path)

        # Cleanup old checkpoints (preserving milestone checkpoints)
        if self.args.keep_last_n_checkpoints > 0:
            checkpoints = sorted(glob.glob(f"{self.logdir}/state_step*.pt"))
            for checkpoint in select_checkpoints_to_delete(
                checkpoints,
                keep_last_n=self.args.keep_last_n_checkpoints,
                save_milestone_every=getattr(self.args, "save_milestone_every", 10000),
                milestone_steps=getattr(self.args, "milestone_steps", None),
                num_iterations=getattr(self.args, "num_iterations", 0),
                warmdown_iters=getattr(self.args, "warmdown_iters", 0),
                save_every=getattr(self.args, "save_every", 0),
            ):
                os.remove(checkpoint)

    def save_best_model(self, step: int, val_loss: float):
        """Save model if it has the best validation loss so far."""
        log = {
            "step": step,
            "model_config": self.model_config.to_dict(),
            "train_config": self.args.to_dict(),
            "model": getattr(self.raw_model, "_orig_mod", self.raw_model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "val_loss": val_loss,
        }

        best_model_path = f"{self.logdir}/best_model_{step}.pt"
        torch.save(log, best_model_path)

        # Remove previous best model if exists
        for f in glob.glob(f"{self.logdir}/best_model_*.pt"):
            if f != best_model_path:
                os.remove(f)

    def load_checkpoint(self, checkpoint_path: str) -> int:
        """Load checkpoint and restore all training state.

        Args:
            checkpoint_path: Path to the checkpoint file to load.

        Returns:
            The step number to resume from (the step after the saved checkpoint).
        """
        if self.is_master:
            print_rank0(f"Loading checkpoint from {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        # Restore model weights (handle torch.compile _orig_mod. prefix on both checkpoint and target model)
        state_dict = checkpoint['model']
        new_state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
        target_model = getattr(self.raw_model, '_orig_mod', self.raw_model)
        target_model.load_state_dict(new_state_dict)

        # Restore optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer'])

        # Restore scheduler state (if present)
        if 'scheduler' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler'])

        # Restore best validation loss
        if 'best_val_loss' in checkpoint:
            self.best_val_loss = checkpoint['best_val_loss']

        # Restore RNG state for reproducibility (must be CPU ByteTensors)
        if 'rng_state' in checkpoint:
            rng_state = checkpoint['rng_state']
            torch_rng = rng_state['torch']
            if isinstance(torch_rng, torch.Tensor):
                torch_rng = torch_rng.cpu()
            torch.set_rng_state(torch_rng)
            if torch.cuda.is_available() and rng_state.get('torch_cuda'):
                cuda_rng = [
                    s.cpu() if isinstance(s, torch.Tensor) else s
                    for s in rng_state['torch_cuda']
                ]
                torch.cuda.set_rng_state_all(cuda_rng)
            np.random.set_state(rng_state['numpy'])
            random.setstate(rng_state['python'])

        # Restore dataloader state (stream cursor state_dict or binary shard cursor)
        if 'dataloader_state' in checkpoint:
            dl_state = checkpoint['dataloader_state']
            if hasattr(self.train_loader, 'load_state_dict'):
                if isinstance(dl_state, dict) and 'per_rank' in dl_state:
                    rank_states = dl_state['per_rank']
                    if self.rank < len(rank_states):
                        self.train_loader.load_state_dict(rank_states[self.rank])
                else:
                    self.train_loader.load_state_dict(dl_state)
            elif hasattr(self.train_loader, 'current_shard') and hasattr(self.train_loader, 'current_position'):
                self.train_loader.current_shard = dl_state['current_shard']
                self.train_loader.current_position = dl_state['current_position']

        step = checkpoint['step']
        if self.is_master:
            print_rank0(f"Checkpoint loaded. Resuming from step {step + 1}")
            if 'val_loss' in checkpoint:
                print_rank0(f"  Last validation loss: {checkpoint['val_loss']:.4f}")
            if 'best_val_loss' in checkpoint:
                print_rank0(f"  Best validation loss: {checkpoint['best_val_loss']:.4f}")

        return step

    def init_from_checkpoint(
        self, checkpoint_path: str, load_optimizer: bool = True
    ) -> None:
        """Initialize weights (and optionally optimizer state) for a fresh branched cooldown.

        Unlike ``load_checkpoint``, this resets the LR scheduler to step 0, keeps the
        new dataloader at cursor 0, and resets ``best_val_loss`` so a branched WSD
        cooldown starts cleanly from ``step=0``.
        """
        if self.is_master:
            print_rank0(
                f"Initializing branched run from {checkpoint_path} "
                f"(load_optimizer={load_optimizer})"
            )

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

        state_dict = checkpoint["model"]
        new_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        target_model = getattr(self.raw_model, "_orig_mod", self.raw_model)
        target_model.load_state_dict(new_state_dict, strict=True)

        if load_optimizer and "optimizer" in checkpoint:
            configured_groups = [
                {
                    "lr": g.get("lr"),
                    "initial_lr": g.get("initial_lr", g.get("lr")),
                    "weight_decay": g.get("weight_decay"),
                }
                for g in self.optimizer.param_groups
            ]
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            for g, cfg in zip(self.optimizer.param_groups, configured_groups):
                if cfg["lr"] is not None:
                    g["lr"] = cfg["lr"]
                if cfg["initial_lr"] is not None:
                    g["initial_lr"] = cfg["initial_lr"]
                if cfg["weight_decay"] is not None:
                    g["weight_decay"] = cfg["weight_decay"]

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, self.get_lr_schedule()
        )
        self.best_val_loss = float("inf")

        if self.is_master:
            src_step = checkpoint.get("step", "unknown")
            lrs = [g.get("lr") for g in self.optimizer.param_groups]
            print_rank0(
                f"Initialized from source step {src_step}; fresh schedule starting at step 0 "
                f"(group LRs: {lrs})"
            )

    def _apply_context_schedule_for_step(self, step: int) -> Tuple[int, bool, bool]:
        """Apply context_schedule / seq_curriculum for the given step.

        Returns (active_seq_len, is_prefix_slice, loader_reconfigured).
        """
        curriculum_steps = getattr(self.model_config, "seq_curriculum_steps", 0)
        curriculum_len = getattr(self.model_config, "seq_curriculum_len", self.args.sequence_length)
        active_seq_len, is_prefix_slice = resolve_context_length(
            step=step,
            default_seq_len=self.args.sequence_length,
            schedule=getattr(self, "context_schedule", []),
            seq_curriculum_steps=curriculum_steps,
            seq_curriculum_len=curriculum_len,
        )
        loader_reconfigured = False
        if not is_prefix_slice and active_seq_len != getattr(self, "_active_seq_length", self.args.sequence_length):
            new_dev_bs, new_accum = compute_step_batch_config(
                target_tokens_per_step=self.target_tokens_per_step,
                active_seq_len=active_seq_len,
                max_device_batch_size=None,
                world_size=self.world_size,
                max_device_tokens=self.args.device_batch_size * self.args.sequence_length,
            )
            if hasattr(self.train_loader, "set_batch_seq"):
                self.train_loader.set_batch_seq(new_dev_bs, active_seq_len)
            else:
                self.train_loader.batch_size = new_dev_bs
                self.train_loader.seq_length = active_seq_len
            self.train_accumulation_steps = new_accum
            self._active_seq_length = active_seq_len
            loader_reconfigured = True
            if self.is_master:
                print_rank0(
                    f"[context_schedule step={step}] seq_len={active_seq_len} "
                    f"device_batch_size={new_dev_bs} grad_accum={new_accum} "
                    f"tokens_per_step={new_dev_bs * new_accum * self.world_size * active_seq_len:,}"
                )
        return active_seq_len, is_prefix_slice, loader_reconfigured

    @staticmethod
    def _unpack_batch(
        batch: Tuple[torch.Tensor, ...]
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Unpack either (x, y) or (x, y, ref_loss) from train_loader.next_batch()."""
        if len(batch) == 3:
            return batch[0], batch[1], batch[2]
        return batch[0], batch[1], None

    def train_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        step: int = 0,
        ref_loss: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[Dict]]:
        """Execute a single training step."""
        self.model.train()
        metrics = None
        raw_metrics = None
        logit_norm_tensor = None
        self._last_logit_norm = None
        self._last_z_loss = None

        active_seq_len, is_prefix_slice, _ = self._apply_context_schedule_for_step(step)
        args_obj = getattr(self, "args", None)
        use_global_tok_avg = bool(getattr(args_obj, "global_token_avg_loss", False))
        track_outliers = bool(getattr(args_obj, "sft_grad_outlier_log", None))
        outlier_topk = max(1, int(getattr(args_obj, "sft_grad_outlier_topk", 50)))
        rank_valid_tokens = None
        rank_loss_sum = None

        for i in range(1, self.train_accumulation_steps + 1):
            sync_ctx = self.model.no_sync() if i < self.train_accumulation_steps else nullcontext()
            cur_meta = getattr(self.train_loader, "last_batch_meta", None)
            with sync_ctx:
                with self.ctx:
                    if is_prefix_slice and active_seq_len < x.size(1):
                        x_eff = x[:, :active_seq_len].contiguous()
                        y_eff = y[:, :active_seq_len].contiguous()
                        ref_eff = ref_loss[:, :active_seq_len].contiguous() if ref_loss is not None else None
                    else:
                        x_eff = x
                        y_eff = y
                        ref_eff = ref_loss

                    kd_teacher_topk = None
                    kd_teacher = getattr(self, "kd_teacher", None)
                    if kd_teacher is not None and float(getattr(args_obj, "kd_alpha", 0.0)) > 0.0:
                        kd_teacher_topk = extract_teacher_topk_logprobs(
                            kd_teacher,
                            x_eff,
                            topk=int(getattr(args_obj, "kd_topk", 256)),
                            temperature=float(getattr(args_obj, "kd_temperature", 1.0)),
                            chunk_tokens=int(getattr(args_obj, "kd_chunk_tokens", 2048)),
                        )

                    fwd_kwargs = {}
                    if ref_eff is not None:
                        fwd_kwargs["ref_loss"] = ref_eff
                    if kd_teacher_topk is not None:
                        fwd_kwargs["kd_teacher_topk"] = kd_teacher_topk
                    logits, loss = self.model(x_eff, y_eff, **fwd_kwargs)
                    if isinstance(loss, dict):
                        if i == self.train_accumulation_steps:
                            raw_metrics = {k: v for k, v in loss.items() if k != "total"}
                        loss = loss["total"]
                    elif (
                        self.is_master
                        and step % 100 == 0
                        and i == self.train_accumulation_steps
                        and torch.is_tensor(logits)
                    ):
                        with torch.no_grad():
                            logit_norm_tensor = (
                                logits.detach().float().pow(2).mean().sqrt()
                            )

                    if track_outliers and torch.is_tensor(logits):
                        l2_norms, mean_losses, val_cnts = compute_per_sample_logit_grad_norms(
                            logits, y_eff
                        )
                        for b_idx, (gn, ml, vc) in enumerate(
                            zip(l2_norms, mean_losses, val_cnts)
                        ):
                            if vc <= 0:
                                continue
                            meta_b = (
                                cur_meta[b_idx]
                                if isinstance(cur_meta, list) and b_idx < len(cur_meta)
                                else {}
                            )
                            if meta_b.get("is_replay", False):
                                continue
                            gn_rms = gn / math.sqrt(vc)
                            rec = {
                                "logit_grad_l2": round(gn, 4),
                                "logit_grad_rms": round(gn_rms, 4),
                                "sample_loss": round(ml, 4),
                                "valid_tokens": int(vc),
                                "step": int(step),
                                "microbatch": int(i),
                                "rank": int(self.rank),
                                "is_replay": False,
                                "conv_idx": int(meta_b.get("conv_idx", -1)),
                                "conv_len": int(meta_b.get("conv_len", int(y_eff.size(1)))),
                                "bucket_len": int(meta_b.get("bucket_len", int(y_eff.size(1)))),
                            }
                            self._grad_outlier_seq += 1
                            entry = (gn_rms, self._grad_outlier_seq, rec)
                            if len(self._grad_outlier_heap) < outlier_topk:
                                heapq.heappush(self._grad_outlier_heap, entry)
                            elif gn_rms > self._grad_outlier_heap[0][0]:
                                heapq.heapreplace(self._grad_outlier_heap, entry)

                    if use_global_tok_avg:
                        n_valid_i = y_eff.ne(-1).sum().to(loss.dtype)
                        loss = loss * n_valid_i
                        if rank_valid_tokens is None:
                            rank_valid_tokens = n_valid_i.detach().float()
                            rank_loss_sum = loss.detach().float()
                        else:
                            rank_valid_tokens = rank_valid_tokens + n_valid_i.detach().float()
                            rank_loss_sum = rank_loss_sum + loss.detach().float()
                    train_loss = loss.detach()

                x, y, ref_loss = self._unpack_batch(self.train_loader.next_batch())
                loss.backward()

        if use_global_tok_avg:
            if rank_valid_tokens is None:
                rank_valid_tokens = torch.zeros((), device=self.device, dtype=torch.float32)
                rank_loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
            global_valid_tokens = rank_valid_tokens.clone()
            global_loss_sum = rank_loss_sum.clone()
            if dist.is_initialized() and self.world_size > 1:
                dist.all_reduce(global_valid_tokens, op=dist.ReduceOp.SUM)
                dist.all_reduce(global_loss_sum, op=dist.ReduceOp.SUM)
            denom = global_valid_tokens.clamp_min(1.0)
            scale = float(self.world_size) / float(denom.item())
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            if grads:
                torch._foreach_mul_(grads, scale)
            train_loss = (global_loss_sum / denom).detach()
        elif self.train_accumulation_steps > 1:
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            if grads:
                torch._foreach_div_(grads, self.train_accumulation_steps)

        if self.is_master:
            if raw_metrics is not None:
                metrics = {}
                for k, v in raw_metrics.items():
                    val = float(v.item()) if torch.is_tensor(v) else float(v)
                    if k == "logit_norm":
                        self._last_logit_norm = val
                    elif k == "z_loss":
                        self._last_z_loss = val
                    else:
                        metrics[k] = val
                if not metrics:
                    metrics = None
            elif logit_norm_tensor is not None:
                self._last_logit_norm = float(logit_norm_tensor.item())

        self._last_grad_norm = compute_total_grad_norm(self.model.parameters())
        grad_clip = getattr(getattr(self, "args", None), "grad_clip", 0.0)
        if grad_clip and grad_clip > 0.0:
            clip_adamw_or_all_grads(self.model, self.optimizer, grad_clip)

        self.optimizer.step()
        self.scheduler.step()
        if self.is_master and step == 0:
            for line in describe_update_paths(self.raw_model, self.optimizer):
                print_rank0(line)
        self.model.zero_grad(set_to_none=True)
        self._next_batch = (x, y) if ref_loss is None else (x, y, ref_loss)

        return train_loss, metrics

    def _flush_grad_outliers(self, step: int) -> None:
        """Gather per-rank top-K logit-gradient-norm outlier records and write JSON on rank 0."""
        out_path = getattr(self.args, "sft_grad_outlier_log", None)
        if not out_path:
            return
        topk = max(1, int(getattr(self.args, "sft_grad_outlier_topk", 50)))
        local_recs = [rec for (_, _, rec) in self._grad_outlier_heap]
        if dist.is_initialized() and self.world_size > 1:
            gathered = [None] * self.world_size
            dist.all_gather_object(gathered, local_recs)
            all_recs = [r for sub in gathered if sub for r in sub]
        else:
            all_recs = local_recs
        if self.is_master:
            all_recs.sort(key=lambda r: r.get("logit_grad_rms", 0.0), reverse=True)
            top_recs = all_recs[:topk]
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            payload = {
                "step": int(step),
                "topk": topk,
                "num_records": len(top_recs),
                "outliers": top_recs,
            }
            with open(out_path, "w") as f:
                json.dump(payload, f, indent=2)

    def train(self, start_step: int = 0):
        """Main training loop.

        Args:
            start_step: Step to start training from (for resumption).
        """
        training_time_ms = 0
        torch.cuda.synchronize()
        t0 = time.time()

        # Only reset dataloader if starting from scratch
        if start_step == 0:
            self.train_loader.reset()
        self._apply_context_schedule_for_step(start_step)
        x, y, ref_loss = self._unpack_batch(self.train_loader.next_batch())

        for step in range(start_step, self.args.num_iterations + 1):
            last_step = step == self.args.num_iterations
            stop_now = last_step or (
                self.args.stop_at_step > 0 and step >= self.args.stop_at_step
            )

            # Reset timing after first 10 steps
            if step == 10:
                training_time_ms = 0
                t0 = time.time()

            # Calculate timed steps, accounting for warm-up period
            timed_steps = max(1, step - 10) if step > 10 else 1

            # Validation step
            if stop_now or (
                self.args.val_loss_every > 0 and step % self.args.val_loss_every == 0
            ):
                torch.cuda.synchronize()
                training_time_ms += 1000 * (time.time() - t0)

                val_loss = self.validate()

                if self.is_master:
                    self._log_validation_results(
                        step, val_loss, training_time_ms, timed_steps
                    )
                    if hasattr(self.train_loader, "format_source_stats"):
                        print_rank0(f"step:{step} [mix_stats] {self.train_loader.format_source_stats()}")
                    if self.args.save_best_model and val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_best_model(step, val_loss)

                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                t0 = time.time()

            # Checkpoint saving
            should_save = should_save_checkpoint(
                step=step,
                stop_now=stop_now,
                save_every=self.args.save_every,
                num_iterations=self.args.num_iterations,
                save_late_every=getattr(self.args, "save_late_every", 0),
                save_late_frac=getattr(self.args, "save_late_frac", 0.0),
            )
            if should_save:
                gathered_dl_state = None
                if (
                    dist.is_initialized()
                    and self.world_size > 1
                    and hasattr(self.train_loader, "state_dict")
                ):
                    rank_states = [None] * self.world_size
                    dist.all_gather_object(rank_states, self.train_loader.state_dict())
                    gathered_dl_state = {"per_rank": rank_states}
                if self.is_master:
                    torch.cuda.synchronize()
                    training_time_ms += 1000 * (time.time() - t0)
                    self.save_checkpoint(step, dataloader_state=gathered_dl_state)
                    torch.cuda.synchronize()
                    t0 = time.time()
                self._flush_grad_outliers(step)

            if stop_now:
                break

            # Reconfigure loader if context_schedule switches on this step
            _, _, reconfigured = self._apply_context_schedule_for_step(step)
            if reconfigured:
                x, y, ref_loss = self._unpack_batch(self.train_loader.next_batch())

            # Training step
            train_loss, metrics = self.train_step(x, y, step=step, ref_loss=ref_loss)
            x, y, ref_loss = self._unpack_batch(self._next_batch)

            if self.is_master:
                self._log_training_progress(
                    step, train_loss, training_time_ms, t0, timed_steps, metrics
                )

        # Report peak memory usage
        if self.is_master:
            print_rank0(
                f"peak memory consumption: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB"
            )

    def _log_validation_results(
        self, step: int, val_loss: float, training_time_ms: float, timed_steps: float
    ):
        """Log validation results (including dual validation losses and BPB when available)."""
        log_msg = f"step:{step}/{self.args.num_iterations} val_loss:{val_loss:.4f} "
        val_metrics = getattr(self, "_last_val_metrics", None)
        if val_metrics:
            for name, m in val_metrics.items():
                log_msg += f"val_{name}_loss:{m['loss']:.4f} "
                if m.get("bpb") is not None:
                    log_msg += f"val_{name}_bpb:{m['bpb']:.4f} "
        log_msg += f"train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/timed_steps:.2f}ms"
        print_rank0(log_msg)
        with open(self.logfile, "a") as f:
            f.write(log_msg + "\n")

    def _log_training_progress(
        self,
        step: int,
        train_loss: torch.Tensor,
        training_time_ms: float,
        t0: float,
        timed_steps: float,
        metrics: Optional[Dict] = None,
    ):
        """Log training progress."""
        approx_time = training_time_ms + 1000 * (time.time() - t0)
        lr = self.optimizer.param_groups[0]["lr"]

        log_msg = f"step:{step+1}/{self.args.num_iterations} lr:{lr} train_loss:{train_loss.item():.4f} "
        log_msg += (
            f"train_time:{approx_time:.0f}ms step_avg:{approx_time/timed_steps:.2f}ms"
        )
        grad_norm = getattr(self, "_last_grad_norm", None)
        if grad_norm is not None:
            grad_norm_val = (
                float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
            )
            log_msg += f" grad_norm:{grad_norm_val:.4f}"
        logit_norm = getattr(self, "_last_logit_norm", None)
        if logit_norm is not None:
            logit_norm_val = (
                float(logit_norm.item()) if torch.is_tensor(logit_norm) else float(logit_norm)
            )
            log_msg += f" logit_norm:{logit_norm_val:.4f}"
        z_loss = getattr(self, "_last_z_loss", None)
        if z_loss is not None:
            z_loss_val = (
                float(z_loss.item()) if torch.is_tensor(z_loss) else float(z_loss)
            )
            log_msg += f" z_loss:{z_loss_val:.4f}"

        if metrics:
            log_msg += f" {metrics}"
        print_rank0(log_msg)


def main():
    """Entry point for training."""
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default=None, help="Path to model config file")
    parser.add_argument("--model_name", type=str, default="bla_gpt", help="Model architecture to use")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from")
    parser.add_argument("--auto_resume", action="store_true",
                        help="Automatically resume from latest checkpoint in logdir")
    parser.add_argument("--init_from", type=str, default=None,
                        help="Path to checkpoint to branch a fresh cooldown from (resets scheduler and dataloader; ignored when --resume/--auto_resume finds a checkpoint)")
    parser.add_argument("--no_init_optimizer", action="store_true",
                        help="When using --init_from, load model weights only and start with a fresh optimizer")
    parser.add_argument("--optimizer", type=str, default=None,
                        help="Explicit optimizer override (e.g. AdamW for SFT); overrides model_config and JSON optimizer_name")

    # Get default hyperparameters and add them to argument parser
    hyperparams = Hyperparameters()

    # Add all hyperparameters to the argument parser
    for field_name, field_info in hyperparams.__dataclass_fields__.items():
        field_type = field_info.type
        default_value = getattr(hyperparams, field_name)

        # Get descriptive help message from metadata
        help_msg = field_info.metadata.get("help", f"Configure {field_name}")
        help_text = f"{help_msg} (default: {default_value})"

        # Handle different field types
        if field_type == bool:
            if default_value:
                parser.add_argument(f"--{field_name}", action="store_true", default=default_value,
                                  help=help_text)
            else:
                parser.add_argument(f"--{field_name}", action="store_true", default=default_value,
                                  help=help_text)
        elif field_type == str:
            parser.add_argument(f"--{field_name}", type=str, default=default_value,
                              help=help_text)
        elif field_type == int:
            parser.add_argument(f"--{field_name}", type=int, default=default_value,
                              help=help_text)
        elif field_type == float:
            parser.add_argument(f"--{field_name}", type=float, default=default_value,
                              help=help_text)
        elif field_type == Optional[str]:
            parser.add_argument(f"--{field_name}", type=str, default=default_value,
                              help=help_text)
        else:
            # For other types, try to infer from default value
            if isinstance(default_value, bool):
                parser.add_argument(f"--{field_name}", action="store_true", default=default_value,
                                  help=help_text)
            elif isinstance(default_value, str):
                parser.add_argument(f"--{field_name}", type=str, default=default_value,
                                  help=help_text)
            elif isinstance(default_value, int):
                parser.add_argument(f"--{field_name}", type=int, default=default_value,
                                  help=help_text)
            elif isinstance(default_value, float):
                parser.add_argument(f"--{field_name}", type=float, default=default_value,
                                  help=help_text)
            elif default_value is None:
                # Handle Optional types with None default (treat as optional string)
                parser.add_argument(f"--{field_name}", type=str, default=None,
                                  help=help_text)

    args = parser.parse_args()

    # Update hyperparameters with parsed arguments
    for field_name in hyperparams.__dataclass_fields__.keys():
        if hasattr(args, field_name):
            setattr(hyperparams, field_name, getattr(args, field_name))
    if args.optimizer:
        hyperparams._cli_optimizer_override = args.optimizer
        hyperparams.optimizer_name = args.optimizer

    # Handle auto_resume before creating trainer (to find existing checkpoint)
    resume_checkpoint = args.resume
    if not resume_checkpoint and args.auto_resume:
        # Search for existing checkpoints matching this run_name
        # Pattern: logs/{run_name}_*/state_step*.pt
        pattern = f"logs/{hyperparams.run_name}_*/state_step*.pt"
        checkpoints = sorted(glob.glob(pattern))
        if checkpoints:
            resume_checkpoint = checkpoints[-1]
            rank = int(os.environ.get("RANK", 0))
            if rank == 0:
                print_rank0(f"Auto-resume: found checkpoint {resume_checkpoint}")

    trainer = Trainer(hyperparams, args.model_name, args.config)

    # Resume from checkpoint if specified, else optionally branch from --init_from
    start_step = 0
    if resume_checkpoint:
        start_step = trainer.load_checkpoint(resume_checkpoint) + 1
    elif args.init_from:
        trainer.init_from_checkpoint(
            args.init_from, load_optimizer=not args.no_init_optimizer
        )

    trainer.train(start_step=start_step)


if __name__ == "__main__":
    main()
