"""Native PyTorch KV + recurrent + n-gram cache for BlaGPT inference.

Preserves 100% mathematical fidelity across all BestConfig / Best1BConfig blocks:
  - Attention KV cache per layer (post-RoPE keys, post-RoVE values)
  - Logical RoPE / RoVE position tracking (supports unpadded and left-padded batches)
  - GOAT sink-prior first-real-token index tracking
  - Latent Lattice per-layer fp32 recurrent state r_t [B, d_r]
  - Engram rolling token window of the last (ngram - 1) token IDs [B, ngram - 1]
  - Falcon per-layer fp32 fast-weight state (T45, falcon.py)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class CacheStepContext:
    """Per-forward-step metadata derived from KVCache for attention/Lattice/Engram."""

    past_len: int
    end_len: int
    pos_q: torch.Tensor  # [1, T_q] (unpadded) or [B, T_q] (padded)
    pos_k: torch.Tensor  # [1, T_k] (unpadded) or [B, T_k] (padded)
    key_padding_mask: Optional[torch.Tensor]  # None or [B, T_k] bool (True = real)
    sink_indices: Optional[torch.Tensor]  # None (index 0) or [B] int64
    step_mask: Optional[torch.Tensor]  # None or [B, T_q] bool (True = real)


class KVCache:
    """Pre-allocated static cache for fast, exact BlaGPT autoregressive generation."""

    def __init__(
        self,
        n_layer: int,
        batch_size: int,
        max_seq_len: int,
        n_kv_head: int,
        head_dim: int,
        device: torch.device | str,
        dtype: torch.dtype,
        lattice_keys: Optional[List[str]] = None,
        engram_ngram: int = 0,
        engram_pad_id: int = 0,
    ) -> None:
        self.n_layer = int(n_layer)
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.n_kv_head = int(n_kv_head)
        self.head_dim = int(head_dim)
        self.device = torch.device(device)
        self.dtype = dtype

        self.k_cache: List[torch.Tensor] = [
            torch.empty(
                (self.batch_size, self.n_kv_head, self.max_seq_len, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(self.n_layer)
        ]
        self.v_cache: List[torch.Tensor] = [
            torch.empty(
                (self.batch_size, self.n_kv_head, self.max_seq_len, self.head_dim),
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(self.n_layer)
        ]

        self.seq_len: int = 0
        self.pos_cache: torch.Tensor = torch.zeros(
            (self.batch_size, self.max_seq_len), dtype=torch.long, device=self.device
        )
        self.token_counts: torch.Tensor = torch.zeros(
            (self.batch_size,), dtype=torch.long, device=self.device
        )
        self.key_padding_mask: Optional[torch.Tensor] = None
        self.sink_indices: Optional[torch.Tensor] = None

        # Latent Lattice recurrent state r_t (fp32 [B, d_r]) per Lattice layer key
        self.lattice_states: Dict[str, Optional[torch.Tensor]] = {
            k: None for k in (lattice_keys or [])
        }

        # T45 Falcon layers: layer_idx -> (fp32 state, last key, seen) instead of K/V
        self.falcon_states: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Engram rolling token window of last (ngram - 1) token IDs
        self.engram_ngram = int(engram_ngram)
        self.engram_pad_id = int(engram_pad_id)
        if self.engram_ngram > 1:
            self.engram_window: Optional[torch.Tensor] = torch.full(
                (self.batch_size, self.engram_ngram - 1),
                self.engram_pad_id,
                dtype=torch.long,
                device=self.device,
            )
        else:
            self.engram_window = None

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        batch_size: int,
        max_seq_len: Optional[int] = None,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "KVCache":
        """Allocate a KVCache sized for a BlaGPT GPT model instance."""
        cfg = model.config
        if max_seq_len is None:
            max_seq_len = int(cfg.block_size)
        if device is None:
            device = model.transformer.wte.weight.device
        if dtype is None:
            dtype = model.transformer.wte.weight.dtype

        head_dim = int(cfg.n_embd) // int(cfg.n_head)
        n_kv_head = int(getattr(cfg, "n_kv_head", cfg.n_head))
        lattice_keys = list(model.lattice.keys()) if getattr(model, "lattice", None) is not None else []

        engram = getattr(model, "engram", None)
        engram_ngram = 0
        engram_pad_id = 0
        if engram is not None:
            if hasattr(engram, "ngram"):
                engram_ngram = int(engram.ngram)
            elif hasattr(engram, "ngram_sizes"):
                engram_ngram = int(max(engram.ngram_sizes))
            engram_pad_id = int(getattr(engram, "pad_id", 0))

        return cls(
            n_layer=int(cfg.n_layer),
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            n_kv_head=n_kv_head,
            head_dim=head_dim,
            device=device,
            dtype=dtype,
            lattice_keys=lattice_keys,
            engram_ngram=engram_ngram,
            engram_pad_id=engram_pad_id,
        )

    def reset(self) -> None:
        """Clear logical state while reusing allocated buffers."""
        self.seq_len = 0
        self.pos_cache.zero_()
        self.token_counts.zero_()
        self.key_padding_mask = None
        self.sink_indices = None
        for k in self.lattice_states:
            self.lattice_states[k] = None
        self.falcon_states.clear()
        if self.engram_window is not None:
            self.engram_window.fill_(self.engram_pad_id)

    def prepare_step(
        self,
        t_new: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> CacheStepContext:
        """Compute position indices and masks for an incoming chunk of length t_new."""
        past_len = self.seq_len
        end_len = past_len + t_new
        if end_len > self.max_seq_len:
            raise ValueError(
                f"KVCache overflow: past_len ({past_len}) + t_new ({t_new}) > max_seq_len ({self.max_seq_len})"
            )

        if attention_mask is None and self.key_padding_mask is None:
            pos_q = torch.arange(
                past_len, end_len, dtype=torch.long, device=self.device
            ).unsqueeze(0)  # [1, t_new]
            self.pos_cache[:, past_len:end_len] = pos_q
            pos_k = self.pos_cache[:1, :end_len]  # [1, end_len]
            return CacheStepContext(
                past_len=past_len,
                end_len=end_len,
                pos_q=pos_q,
                pos_k=pos_k,
                key_padding_mask=None,
                sink_indices=None,
                step_mask=None,
            )

        if self.key_padding_mask is None:
            self.key_padding_mask = torch.ones(
                (self.batch_size, self.max_seq_len),
                dtype=torch.bool,
                device=self.device,
            )

        if attention_mask is None:
            step_mask = torch.ones(
                (self.batch_size, t_new), dtype=torch.bool, device=self.device
            )
        else:
            step_mask = attention_mask.to(device=self.device, dtype=torch.bool)
            if step_mask.shape != (self.batch_size, t_new):
                raise ValueError(
                    f"attention_mask shape {tuple(step_mask.shape)} != expected {(self.batch_size, t_new)}"
                )

        self.key_padding_mask[:, past_len:end_len] = step_mask
        step_cumsum = step_mask.long().cumsum(dim=1)
        pos_q = (self.token_counts[:, None] + step_cumsum - 1).clamp(min=0)
        self.pos_cache[:, past_len:end_len] = pos_q

        if self.sink_indices is None:
            if past_len == 0:
                self.sink_indices = step_mask.long().argmax(dim=1)
            else:
                self.sink_indices = torch.zeros(
                    (self.batch_size,), dtype=torch.long, device=self.device
                )

        pos_k = self.pos_cache[:, :end_len]
        kpm_view = self.key_padding_mask[:, :end_len]
        return CacheStepContext(
            past_len=past_len,
            end_len=end_len,
            pos_q=pos_q,
            pos_k=pos_k,
            key_padding_mask=kpm_view,
            sink_indices=self.sink_indices,
            step_mask=step_mask,
        )

    def update_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        step_ctx: CacheStepContext,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Write new [B, n_kv_head, T_new, head_dim] K/V into cache and return full [:end_len] views."""
        k_buf = self.k_cache[layer_idx]
        v_buf = self.v_cache[layer_idx]
        k_buf[:, :, step_ctx.past_len : step_ctx.end_len, :] = k.to(k_buf.dtype)
        v_buf[:, :, step_ctx.past_len : step_ctx.end_len, :] = v.to(v_buf.dtype)
        return (
            k_buf[:, :, : step_ctx.end_len, :],
            v_buf[:, :, : step_ctx.end_len, :],
        )

    def update_engram_window(
        self,
        input_ids: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Advance the rolling (ngram - 1)-token Engram window after a forward step."""
        if self.engram_window is None:
            return
        if step_mask is not None:
            masked_ids = torch.where(
                step_mask, input_ids, torch.full_like(input_ids, self.engram_pad_id)
            )
        else:
            masked_ids = input_ids
        combined = torch.cat([self.engram_window, masked_ids], dim=1)
        self.engram_window = combined[:, -(self.engram_ngram - 1) :].contiguous()

    def advance(self, step_ctx: CacheStepContext) -> None:
        """Commit logical length and per-item valid token counts after all layers complete."""
        t_new = step_ctx.end_len - step_ctx.past_len
        self.seq_len = step_ctx.end_len
        if step_ctx.step_mask is None:
            self.token_counts.add_(t_new)
        else:
            self.token_counts.add_(step_ctx.step_mask.long().sum(dim=1))
