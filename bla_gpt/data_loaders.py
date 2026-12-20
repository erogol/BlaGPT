"""
Data loading utilities for BlaGPT training.

Supports:
- Binary shard loading (pre-tokenized .bin files)
- Byte-level shard loading
- HuggingFace streaming datasets with on-the-fly tokenization
"""

import copy
import glob
import hashlib
import json
import math
import os
import queue
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


def compute_bpb(loss_nats: float, total_tokens: int, total_utf8_bytes: int) -> float:
    """Compute tokenizer-independent bits per byte (BPB) from mean token loss in nats.

    Formula: BPB = loss_nats * total_tokens / (total_utf8_bytes * ln(2)).
    """
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, got {total_tokens}")
    if total_utf8_bytes <= 0:
        raise ValueError(f"total_utf8_bytes must be positive, got {total_utf8_bytes}")
    return float(loss_nats) * float(total_tokens) / (float(total_utf8_bytes) * math.log(2.0))

import numpy as np
import torch
from coqpit import Coqpit

try:
    import torch.distributed as dist
except ImportError:
    dist = None

_PREFETCH_ERROR = object()

_TRANSIENT_ERROR_KEYWORDS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "timeout",
    "timed out",
    "connection",
    "temporarily",
    "reset by peer",
    "broken pipe",
    "rate limit",
    "chunked",
    "remote end closed",
)


def _is_transient_hf_error(exc: Exception) -> bool:
    """Return True if exc looks like a transient network or HF Hub error."""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    # Match requests / urllib3 / httpx / huggingface_hub HTTP/network errors without hard imports
    cls_names = {c.__name__ for c in type(exc).__mro__}
    if cls_names & {
        "RequestException",
        "HTTPError",
        "HfHubHTTPError",
        "LocalEntryNotFoundError",
        "RemoteProtocolError",
        "ReadTimeout",
        "ConnectTimeout",
    }:
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(kw in msg for kw in _TRANSIENT_ERROR_KEYWORDS)
    return False


def print_rank0(*args, **kwargs):
    """Print only on rank 0 (master process) in distributed training."""
    if dist is None or not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, **kwargs)


class DataShard:
    """Handles loading and validation of BPE token data shards."""

    MAGIC_NUMBER = 20240520
    HEADER_SIZE = 256 * 4
    VERSION = 1
    VERSION_UINT32 = 2

    @staticmethod
    def peek_data_shard(filename: str) -> int:
        """Read the token count from a shard file header."""
        with open(filename, "rb") as f:
            header = np.frombuffer(f.read(DataShard.HEADER_SIZE), dtype=np.int32)

        if header[0] != DataShard.MAGIC_NUMBER:
            print_rank0("ERROR: magic number mismatch in the data .bin file!")
            print_rank0("---> HINT: Are you passing in a correct file with --input_bin?")
            print_rank0(
                "---> HINT: Dataset encoding changed recently, re-run data prepro or refer again to README"
            )
            exit(1)
        assert header[1] in (DataShard.VERSION, DataShard.VERSION_UINT32), "Unsupported version"
        return header[2]

    @staticmethod
    def load_data_shard(filename: str) -> np.ndarray:
        """Load tokens from a shard file."""
        with open(filename, "rb") as f:
            header = np.frombuffer(f.read(DataShard.HEADER_SIZE), dtype=np.int32)
            assert header[0] == DataShard.MAGIC_NUMBER, "Magic number mismatch"
            assert header[1] in (DataShard.VERSION, DataShard.VERSION_UINT32), "Unsupported version"
            ntok = header[2]
            dtype = np.uint32 if header[1] == DataShard.VERSION_UINT32 else np.uint16
            tokens = np.frombuffer(f.read(), dtype=dtype)

        assert len(tokens) == ntok, "Token count mismatch"
        return tokens


class ByteDataShard:
    """Handles loading and validation of byte-level data shards."""

    MAGIC_NUMBER = 20240520
    HEADER_SIZE = 256 * 4
    VERSION = 1

    @staticmethod
    def peek_byte_data_shard(filename: str) -> int:
        """Read the byte count from a shard file header."""
        with open(filename, "rb") as f:
            header = np.frombuffer(f.read(ByteDataShard.HEADER_SIZE), dtype=np.int32)

        if header[0] != ByteDataShard.MAGIC_NUMBER:
            print_rank0("ERROR: magic number mismatch in the byte data .bin file!")
            print_rank0("---> HINT: Are you passing in a correct byte-level data file?")
            print_rank0(
                "---> HINT: For byte-level training, use fineweb_bytes.py to generate data"
            )
            exit(1)
        assert header[1] == ByteDataShard.VERSION, "Unsupported version"
        return header[2]

    @staticmethod
    def load_byte_data_shard(filename: str) -> np.ndarray:
        """Load bytes from a shard file."""
        with open(filename, "rb") as f:
            header = np.frombuffer(f.read(ByteDataShard.HEADER_SIZE), dtype=np.int32)
            assert header[0] == ByteDataShard.MAGIC_NUMBER, "Magic number mismatch"
            assert header[1] == ByteDataShard.VERSION, "Unsupported version"
            nbytes = header[2]
            bytes_data = np.frombuffer(f.read(), dtype=np.uint8)

        assert len(bytes_data) == nbytes, "Byte count mismatch"
        return bytes_data


class DistributedDataLoader:
    """Distributed data loader for handling pre-tokenized binary shards."""

    def __init__(
        self,
        filename_pattern: str,
        batch_size: int,
        seq_length: int,
        process_rank: int,
        num_processes: int,
        byte_level_training: bool = False,
    ):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.byte_level_training = byte_level_training

        self.files = sorted(glob.glob(filename_pattern))
        if not self.files:
            raise ValueError(f"No files found matching pattern: {filename_pattern}")

        self.ntok_total = self._validate_shards()
        self.reset()

    def _load_shard_data(self, filename: str) -> np.ndarray:
        """Load data from a shard file based on training mode."""
        if self.byte_level_training:
            if filename.endswith(".bin"):
                return ByteDataShard.load_byte_data_shard(filename)
            else:
                raise ValueError(
                    f"Byte-level training only supports .bin files, got: {filename}"
                )
        else:
            return DataShard.load_data_shard(filename)

    def _get_shard_size(self, filename: str) -> int:
        """Get the size of a shard file based on training mode."""
        if self.byte_level_training:
            if filename.endswith(".bin"):
                return ByteDataShard.peek_byte_data_shard(filename)
            else:
                raise ValueError(
                    f"Byte-level training only supports .bin files, got: {filename}"
                )
        else:
            return DataShard.peek_data_shard(filename)

    def _validate_shards(self) -> int:
        """Validate all shards and return total token count."""
        ntok_total = 0
        min_required = self.num_processes * self.batch_size * self.seq_length + 1

        for fname in self.files:
            shard_ntok = self._get_shard_size(fname)
            assert shard_ntok >= min_required, f"Shard {fname} too small"
            ntok_total += int(shard_ntok)
        return ntok_total

    def set_batch_seq(self, batch_size: int, seq_length: int) -> None:
        """Update batch_size and seq_length for multi-stage context schedules."""
        self.batch_size = int(batch_size)
        self.seq_length = int(seq_length)

    def reset(self):
        """Reset loader to beginning of first shard."""
        self.current_shard = 0
        self.current_position = self.process_rank * self.batch_size * self.seq_length
        self.tokens = self._load_shard_data(self.files[self.current_shard])

    def advance(self):
        """Move to next shard."""
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.batch_size * self.seq_length
        self.tokens = self._load_shard_data(self.files[self.current_shard])

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get next batch of (input, target) tensors."""
        B, T = self.batch_size, self.seq_length
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]

        buf = torch.tensor(buf.astype(np.int32), dtype=torch.long)

        x = (buf[:-1]).view(B, T)
        y = (buf[1:]).view(B, T)

        if self.byte_level_training:
            assert x.max().item() < 256, f"Byte value out of range: {x.max().item()}"

        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.advance()

        return x.cuda(), y.cuda()


@dataclass
class HFDatasetConfig(Coqpit):
    """Configuration for HuggingFace streaming datasets."""

    dataset_name: str = "HuggingFaceFW/fineweb"
    dataset_config: Optional[str] = "sample-10BT"
    split: str = "train"
    text_column: str = "text"
    data_files: Optional[Any] = None
    streaming: bool = True
    shuffle_buffer_size: int = 10000
    seed: int = 42
    # For streaming datasets: skip first N samples (use for training to skip val samples)
    skip_samples: int = 0
    # For streaming datasets: take only first N samples (use for validation)
    take_samples: Optional[int] = None
    # Caching options for validation data
    cache_tokens: bool = False
    cache_dir: Optional[str] = None
    # Background prefetch & retry options
    prefetch_batches: int = 4
    max_retries: int = 5
    retry_base_delay: float = 1.0
    retry_max_delay: float = 60.0


def generate_cache_key(
    config: HFDatasetConfig, tokenizer_backend: str, tokenizer_name: str
) -> str:
    """Generate a deterministic cache key based on dataset and tokenizer config.

    The key includes all parameters that would affect the cached token output,
    ensuring different configurations produce different cache files.
    """
    key_parts = [
        config.dataset_name,
        config.dataset_config or "default",
        config.split,
        str(config.take_samples or "all"),
        tokenizer_backend,
        tokenizer_name,
    ]
    return hashlib.sha256("_".join(key_parts).encode()).hexdigest()[:16]


class HFStreamingDataLoader:
    """Distributed data loader for HuggingFace streaming datasets.

    Tokenizes on-the-fly, overlaps HTTP fetches + tokenization with GPU steps via
    a background prefetch thread/queue, retries transient HF Hub / network errors
    with exponential backoff, and exposes a deterministic checkpointable cursor
    via state_dict() / load_state_dict().
    """

    def __init__(
        self,
        config: HFDatasetConfig,
        tokenizer,  # TokenizerWrapper
        batch_size: int,
        seq_length: int,
        process_rank: int,
        num_processes: int,
        sleep_fn: Optional[Callable[[float], None]] = None,
        device: Optional[str] = None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.process_rank = process_rank
        self.num_processes = num_processes
        self._sleep = sleep_fn if sleep_fn is not None else time.sleep
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

        self._token_buffer: List[int] = []
        self._iterator: Optional[Iterator] = None
        self._dataset = None
        self._base_dataset_template = None
        self._epoch: int = 0
        self._docs_consumed: int = 0
        self.retry_count: int = 0

        # Track tokens seen
        self.ntok_total = 0

        # Prefetch worker state
        self._prefetch_queue: Optional[queue.Queue] = None
        self._prefetch_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._producer_ntok_total: int = 0

        self._init_dataset(epoch=0)
        self._last_cursor: Dict[str, Any] = self._capture_cursor_snapshot(ntok_total=0)
        self._start_prefetch()

    def _call_with_retry(self, fn: Callable[[], Any], op_name: str = "hf_stream") -> Any:
        """Execute fn with exponential backoff on transient HF Hub / network errors."""
        max_retries = max(0, int(self.config.max_retries))
        base_delay = float(self.config.retry_base_delay)
        max_delay = float(self.config.retry_max_delay)

        attempt = 0
        while True:
            try:
                return fn()
            except Exception as exc:
                if not _is_transient_hf_error(exc) or attempt >= max_retries:
                    raise
                delay = min(max_delay, base_delay * (2 ** attempt))
                self.retry_count += 1
                attempt += 1
                print_rank0(
                    f"[HFStreamingDataLoader] transient error during {op_name} "
                    f"(attempt {attempt}/{max_retries}): {exc}; retrying in {delay:.2f}s"
                )
                self._sleep(delay)

    def _build_dataset(self):
        """Load and configure the HuggingFace streaming dataset with retries."""
        from datasets import load_dataset
        from datasets.distributed import split_dataset_by_node

        # Disable progress bars on non-rank-0 processes to avoid cluttered output
        if self.process_rank != 0:
            from datasets import disable_progress_bar

            disable_progress_bar()

        def _load():
            kw: Dict[str, Any] = dict(
                split=self.config.split,
                streaming=self.config.streaming,
            )
            if self.config.data_files is not None:
                kw["data_files"] = self.config.data_files
            if self.config.dataset_config is not None:
                return load_dataset(self.config.dataset_name, self.config.dataset_config, **kw)
            return load_dataset(self.config.dataset_name, **kw)

        if self._base_dataset_template is not None:
            ds = copy.deepcopy(self._base_dataset_template)
        else:
            use_ddp_broadcast = (
                self.num_processes > 1
                and dist is not None
                and dist.is_available()
                and dist.is_initialized()
            )
            if use_ddp_broadcast:
                obj_list = [None]
                if self.process_rank == 0:
                    try:
                        obj_list[0] = self._call_with_retry(_load, op_name="load_dataset")
                    except Exception as e:
                        raise ValueError(
                            f"Failed to load dataset '{self.config.dataset_name}' "
                            f"with config '{self.config.dataset_config}': {e}"
                        ) from e
                dist.broadcast_object_list(obj_list, src=0)
                ds = obj_list[0]
            else:
                try:
                    ds = self._call_with_retry(_load, op_name="load_dataset")
                except Exception as e:
                    raise ValueError(
                        f"Failed to load dataset '{self.config.dataset_name}' "
                        f"with config '{self.config.dataset_config}': {e}"
                    ) from e
            if hasattr(ds, "_ex_iterable"):
                self._base_dataset_template = copy.deepcopy(ds)

        # Apply take/skip for train/val splitting (streaming datasets don't support slice syntax)
        if self.config.take_samples is not None:
            ds = ds.take(self.config.take_samples)
        if self.config.skip_samples > 0:
            ds = ds.skip(self.config.skip_samples)

        # Shard across processes for distributed training
        if self.num_processes > 1:
            ds = split_dataset_by_node(
                ds,
                rank=self.process_rank,
                world_size=self.num_processes,
            )

        # Shuffle with buffer
        if self.config.shuffle_buffer_size > 0:
            ds = ds.shuffle(
                seed=self.config.seed, buffer_size=self.config.shuffle_buffer_size
            )

        return ds

    def _init_dataset(self, epoch: int = 0, docs_to_skip: int = 0, dataset_state: Optional[Dict[str, Any]] = None):
        """Initialize the HuggingFace dataset and position iterator at (epoch, docs_to_skip)."""
        self._dataset = self._build_dataset()
        self._epoch = int(epoch)
        if hasattr(self._dataset, "set_epoch"):
            self._dataset.set_epoch(self._epoch)

        if dataset_state is not None and hasattr(self._dataset, "load_state_dict"):
            self._dataset.load_state_dict(copy.deepcopy(dataset_state))
            self._iterator = iter(self._dataset)
            self._docs_consumed = int(docs_to_skip)
            return

        self._iterator = iter(self._dataset)
        self._docs_consumed = 0
        # Deterministically fast-forward to docs_to_skip
        for _ in range(int(docs_to_skip)):
            try:
                next(self._iterator)
                self._docs_consumed += 1
            except StopIteration:
                self._epoch += 1
                if hasattr(self._dataset, "set_epoch"):
                    self._dataset.set_epoch(self._epoch)
                self._iterator = iter(self._dataset)
                self._docs_consumed = 0

    def _capture_cursor_snapshot(self, ntok_total: int) -> Dict[str, Any]:
        """Capture an immutable cursor snapshot after a batch is produced."""
        ds_state = None
        if self._dataset is not None and hasattr(self._dataset, "state_dict"):
            try:
                ds_state = copy.deepcopy(self._dataset.state_dict())
            except Exception:
                ds_state = None
        return {
            "version": 1,
            "epoch": self._epoch,
            "docs_consumed": self._docs_consumed,
            "token_buffer": list(self._token_buffer),
            "ntok_total": int(ntok_total),
            "batch_size": self.batch_size,
            "seq_length": self.seq_length,
            "process_rank": self.process_rank,
            "num_processes": self.num_processes,
            "dataset_state": ds_state,
        }

    def _stop_prefetch(self) -> None:
        """Stop background prefetch thread and drain queue cleanly."""
        self._stop_event.set()
        if self._prefetch_queue is not None:
            while True:
                try:
                    self._prefetch_queue.get_nowait()
                except queue.Empty:
                    break
        if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=5.0)
        self._prefetch_thread = None
        self._prefetch_queue = None
        self._stop_event.clear()

    def _start_prefetch(self) -> None:
        """Start background prefetch worker thread when prefetch_batches > 0."""
        prefetch_n = int(getattr(self.config, "prefetch_batches", 0))
        if prefetch_n <= 0:
            self._prefetch_queue = None
            self._prefetch_thread = None
            return
        self._stop_event.clear()
        self._prefetch_queue = queue.Queue(maxsize=prefetch_n)
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_worker,
            name=f"hf-prefetch-r{self.process_rank}",
            daemon=True,
        )
        self._prefetch_thread.start()

    def _prefetch_worker(self) -> None:
        """Producer loop: fetches, tokenizes, and packs batches into _prefetch_queue."""
        q = self._prefetch_queue
        assert q is not None
        while not self._stop_event.is_set():
            try:
                item = self._produce_batch()
            except Exception as exc:
                while not self._stop_event.is_set():
                    try:
                        q.put((_PREFETCH_ERROR, exc), timeout=0.05)
                        return
                    except queue.Full:
                        continue
                return
            while not self._stop_event.is_set():
                try:
                    q.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def close(self) -> None:
        """Stop background prefetch worker thread."""
        self._stop_prefetch()

    def __del__(self):
        try:
            self._stop_prefetch()
        except Exception:
            pass

    def reset(self):
        """Reset the data loader to the beginning of the stream."""
        self._stop_prefetch()
        self._token_buffer = []
        self._epoch = 0
        self._docs_consumed = 0
        self.ntok_total = 0
        self._producer_ntok_total = 0
        self._init_dataset(epoch=0)
        self._last_cursor = self._capture_cursor_snapshot(ntok_total=0)
        self._start_prefetch()

    def set_batch_seq(self, batch_size: int, seq_length: int) -> None:
        """Update batch_size/seq_length without dropping prefetched tokens."""
        new_bs = int(batch_size)
        new_seq = int(seq_length)
        if new_bs == self.batch_size and new_seq == self.seq_length:
            return
        cursor = copy.deepcopy(self._last_cursor)
        self.batch_size = new_bs
        self.seq_length = new_seq
        cursor["batch_size"] = new_bs
        cursor["seq_length"] = new_seq
        self.load_state_dict(cursor)

    def state_dict(self) -> Dict[str, Any]:
        """Return a deterministic checkpointable cursor for the last consumed batch."""
        return copy.deepcopy(self._last_cursor)

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore stream cursor so subsequent next_batch() calls continue seamlessly."""
        self._stop_prefetch()
        epoch = int(state.get("epoch", 0))
        docs_consumed = int(state.get("docs_consumed", 0))
        token_buffer = list(state.get("token_buffer", []))
        ntok_total = int(state.get("ntok_total", 0))
        ds_state = state.get("dataset_state", None)

        self._token_buffer = token_buffer
        self.ntok_total = ntok_total
        self._producer_ntok_total = ntok_total
        self._init_dataset(epoch=epoch, docs_to_skip=docs_consumed, dataset_state=ds_state)
        self._last_cursor = self._capture_cursor_snapshot(ntok_total=ntok_total)
        self._start_prefetch()

    def _next_example_with_retry(self) -> Dict[str, Any]:
        """Fetch next document from iterator, retrying transient network/HF errors."""
        max_retries = max(0, int(self.config.max_retries))
        base_delay = float(self.config.retry_base_delay)
        max_delay = float(self.config.retry_max_delay)

        attempt = 0
        need_reinit = False
        target_docs = self._docs_consumed
        while True:
            try:
                if need_reinit:
                    self._init_dataset(epoch=self._epoch, docs_to_skip=target_docs)
                    need_reinit = False
                example = next(self._iterator)
                self._docs_consumed += 1
                return example
            except StopIteration:
                self._epoch += 1
                if hasattr(self._dataset, "set_epoch"):
                    self._dataset.set_epoch(self._epoch)
                self._iterator = iter(self._dataset)
                self._docs_consumed = 0
                target_docs = 0
                need_reinit = False
            except Exception as exc:
                if not _is_transient_hf_error(exc) or attempt >= max_retries:
                    raise
                delay = min(max_delay, base_delay * (2 ** attempt))
                self.retry_count += 1
                attempt += 1
                print_rank0(
                    f"[HFStreamingDataLoader] transient stream error at epoch={self._epoch} "
                    f"doc={target_docs} (attempt {attempt}/{max_retries}): {exc}; "
                    f"retrying in {delay:.2f}s"
                )
                self._sleep(delay)
                need_reinit = True

    def _fill_buffer(self, min_tokens: int):
        """Fill token buffer until we have at least min_tokens."""
        eos_id = self.tokenizer.eos_token_id

        while len(self._token_buffer) < min_tokens:
            example = self._next_example_with_retry()
            text = example.get(self.config.text_column, "")
            if not text:
                continue

            # Tokenize and add EOS
            tokens = self.tokenizer.encode(text)
            tokens.append(eos_id)
            self._token_buffer.extend(tokens)

    def _produce_batch(self) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Produce one CPU (x, y) batch and its exact post-batch cursor snapshot."""
        B, T = self.batch_size, self.seq_length
        needed_tokens = B * T + 1

        self._fill_buffer(needed_tokens)

        # Extract tokens for this batch
        batch_tokens = self._token_buffer[:needed_tokens]
        self._token_buffer = self._token_buffer[needed_tokens - 1 :]  # Keep last token for continuity

        buf = torch.tensor(batch_tokens, dtype=torch.long)
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)

        self._producer_ntok_total += B * T
        cursor = self._capture_cursor_snapshot(ntok_total=self._producer_ntok_total)
        return x, y, cursor

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get next batch of (input, target) tensors."""
        if self._prefetch_queue is not None:
            item = self._prefetch_queue.get()
            if len(item) == 2 and item[0] is _PREFETCH_ERROR:
                raise item[1]
            x, y, cursor = item
        else:
            x, y, cursor = self._produce_batch()

        self._last_cursor = cursor
        self.ntok_total = cursor["ntok_total"]

        if self.device == "cuda":
            return x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        return x, y


class MixedHFStreamingDataLoader:
    """Deterministic, checkpointable multi-source HuggingFace streaming data loader.

    Draws documents from weighted public HF streaming sources, tracks unique vs
    repeated tokens per source (PRETRAINING.md §4.1), skips held-out validation
    documents per source, overlaps HTTP+tokenization with GPU steps via a single
    background prefetch queue, and supports exact state_dict()/load_state_dict().
    """

    def __init__(
        self,
        sources: List[Dict[str, Any]],
        tokenizer,
        batch_size: int,
        seq_length: int,
        process_rank: int,
        num_processes: int,
        seed: int = 1337,
        prefetch_batches: int = 8,
        max_retries: int = 10,
        retry_base_delay: float = 2.0,
        retry_max_delay: float = 60.0,
        sleep_fn: Optional[Callable[[float], None]] = None,
        device: Optional[str] = None,
    ):
        if not sources:
            raise ValueError("MixedHFStreamingDataLoader requires at least one source")
        self.source_specs: List[Dict[str, Any]] = [dict(s) for s in sources]
        self.tokenizer = tokenizer
        self.batch_size = int(batch_size)
        self.seq_length = int(seq_length)
        self.process_rank = int(process_rank)
        self.num_processes = int(num_processes)
        self.seed = int(seed)
        self.prefetch_batches = int(prefetch_batches)
        self._sleep = sleep_fn if sleep_fn is not None else time.sleep
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

        weights = [float(s["weight"]) for s in self.source_specs]
        if any(w <= 0.0 for w in weights):
            raise ValueError(f"All source weights must be > 0, got {weights}")
        total_w = sum(weights)
        self.weights = [w / total_w for w in weights]
        self._cum_weights: List[float] = []
        acc = 0.0
        for w in self.weights:
            acc += w
            self._cum_weights.append(acc)
        self._cum_weights[-1] = 1.0

        self._rng = random.Random(self.seed + self.process_rank * 9973)
        self._sources: List[HFStreamingDataLoader] = []
        self._source_names: List[str] = []
        self._stats: Dict[str, Dict[str, int]] = {}
        for idx, spec in enumerate(self.source_specs):
            name = str(spec.get("name") or f"src_{idx}")
            self._source_names.append(name)
            self._stats[name] = {
                "unique_tokens": 0,
                "repeated_tokens": 0,
                "total_tokens": 0,
                "docs": 0,
                "epochs": 0,
            }
            cfg = HFDatasetConfig(
                dataset_name=str(spec["dataset_name"]),
                dataset_config=spec.get("dataset_config", None),
                split=str(spec.get("split", "train")),
                text_column=str(spec.get("text_column", "text")),
                data_files=spec.get("data_files", None),
                shuffle_buffer_size=int(spec.get("shuffle_buffer_size", 10000)),
                seed=int(spec.get("seed", self.seed + idx * 1009)),
                skip_samples=int(spec.get("skip_samples", 0)),
                prefetch_batches=0,
                max_retries=int(spec.get("max_retries", max_retries)),
                retry_base_delay=float(spec.get("retry_base_delay", retry_base_delay)),
                retry_max_delay=float(spec.get("retry_max_delay", retry_max_delay)),
            )
            loader = HFStreamingDataLoader(
                cfg,
                tokenizer,
                batch_size=self.batch_size,
                seq_length=self.seq_length,
                process_rank=self.process_rank,
                num_processes=self.num_processes,
                sleep_fn=self._sleep,
                device="cpu",
            )
            self._sources.append(loader)

        self._token_buffer: List[int] = []
        self._token_emitted: List[int] = [0] * len(self._sources)
        self.ntok_total: int = 0
        self._producer_ntok_total: int = 0
        self._prefetch_queue: Optional[queue.Queue] = None
        self._prefetch_thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self._worker_lock = threading.Lock()

        self._last_cursor: Dict[str, Any] = self._capture_cursor_snapshot(ntok_total=0)

    def _capture_cursor_snapshot(self, ntok_total: int) -> Dict[str, Any]:
        return {
            "version": 1,
            "mixed": True,
            "rng_state": self._rng.getstate(),
            "token_buffer": list(self._token_buffer),
            "token_emitted": list(self._token_emitted),
            "ntok_total": int(ntok_total),
            "batch_size": self.batch_size,
            "seq_length": self.seq_length,
            "process_rank": self.process_rank,
            "num_processes": self.num_processes,
            "sources": [s._capture_cursor_snapshot(ntok_total=0) for s in self._sources],
            "stats": copy.deepcopy(self._stats),
        }

    def _stop_prefetch(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        q = self._prefetch_queue
        if q is not None:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        t = self._prefetch_thread
        if t is not None and t.is_alive():
            t.join(timeout=30.0)
        # Ensure no previous worker is inside _produce_batch() before mutating iterators
        with self._worker_lock:
            pass
        self._prefetch_thread = None
        self._prefetch_queue = None
        self._stop_event = None

    def _start_prefetch(self) -> None:
        if self.prefetch_batches <= 0:
            self._prefetch_queue = None
            self._prefetch_thread = None
            self._stop_event = None
            return
        stop_event = threading.Event()
        q: queue.Queue = queue.Queue(maxsize=self.prefetch_batches)
        self._stop_event = stop_event
        self._prefetch_queue = q
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_worker,
            args=(stop_event, q),
            name=f"hf-mixed-prefetch-r{self.process_rank}",
            daemon=True,
        )
        self._prefetch_thread.start()

    def _prefetch_worker(self, stop_event: threading.Event, q: queue.Queue) -> None:
        while not stop_event.is_set():
            with self._worker_lock:
                if stop_event.is_set():
                    return
                try:
                    item = self._produce_batch()
                except Exception as exc:
                    while not stop_event.is_set():
                        try:
                            q.put((_PREFETCH_ERROR, exc), timeout=0.05)
                            return
                        except queue.Full:
                            continue
                    return
            while not stop_event.is_set():
                try:
                    q.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def close(self) -> None:
        self._stop_prefetch()

    def __del__(self):
        try:
            self._stop_prefetch()
        except Exception:
            pass

    def reset(self) -> None:
        self._stop_prefetch()
        with self._worker_lock:
            self._token_buffer = []
            self._token_emitted = [0] * len(self._sources)
            self.ntok_total = 0
            self._producer_ntok_total = 0
            self._rng = random.Random(self.seed + self.process_rank * 9973)
            for name, src in zip(self._source_names, self._sources):
                src.reset()
                self._stats[name] = {
                    "unique_tokens": 0,
                    "repeated_tokens": 0,
                    "total_tokens": 0,
                    "docs": 0,
                    "epochs": 0,
                }
            self._last_cursor = self._capture_cursor_snapshot(ntok_total=0)

    def set_batch_seq(self, batch_size: int, seq_length: int) -> None:
        new_bs = int(batch_size)
        new_seq = int(seq_length)
        if new_bs == self.batch_size and new_seq == self.seq_length:
            return
        cursor = copy.deepcopy(self._last_cursor)
        self.batch_size = new_bs
        self.seq_length = new_seq
        cursor["batch_size"] = new_bs
        cursor["seq_length"] = new_seq
        self.load_state_dict(cursor)

    def state_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._last_cursor)

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._stop_prefetch()
        with self._worker_lock:
            self._rng.setstate(state["rng_state"])
            self._token_buffer = list(state.get("token_buffer", []))
            ntok_total = int(state.get("ntok_total", 0))
            self.ntok_total = ntok_total
            self._producer_ntok_total = ntok_total
            src_states = state.get("sources", [])
            if len(src_states) != len(self._sources):
                raise ValueError(
                    f"MixedHFStreamingDataLoader source count mismatch: {len(src_states)} vs {len(self._sources)}"
                )
            for src, ss in zip(self._sources, src_states):
                src.load_state_dict(ss)
            saved_stats = state.get("stats")
            if saved_stats:
                self._stats = copy.deepcopy(saved_stats)
            saved_emitted = state.get("token_emitted")
            if saved_emitted is not None and len(saved_emitted) == len(self._sources):
                self._token_emitted = [int(v) for v in saved_emitted]
            else:
                self._token_emitted = [0] * len(self._sources)
            self._last_cursor = self._capture_cursor_snapshot(ntok_total=ntok_total)

    def _pick_source_idx(self) -> int:
        total_emitted = sum(self._token_emitted)
        if total_emitted > 0:
            deficits = [
                max(0.0, w * total_emitted - e)
                for w, e in zip(self.weights, self._token_emitted)
            ]
            total_deficit = sum(deficits)
            if total_deficit > 0.0:
                r = self._rng.random() * total_deficit
                acc = 0.0
                for idx, d in enumerate(deficits):
                    acc += d
                    if r <= acc and d > 0.0:
                        return idx
                for idx in range(len(deficits) - 1, -1, -1):
                    if deficits[idx] > 0.0:
                        return idx
        r = self._rng.random()
        for idx, cw in enumerate(self._cum_weights):
            if r <= cw:
                return idx
        return len(self._sources) - 1

    def _fill_buffer(self, min_tokens: int) -> None:
        eos_id = self.tokenizer.eos_token_id
        while len(self._token_buffer) < min_tokens:
            idx = self._pick_source_idx()
            src = self._sources[idx]
            name = self._source_names[idx]
            example = src._next_example_with_retry()
            text = example.get(src.config.text_column, "")
            if not text:
                continue
            tokens = self.tokenizer.encode(text)
            tokens.append(eos_id)
            n_tok = len(tokens)
            self._token_buffer.extend(tokens)
            self._token_emitted[idx] += n_tok
            st = self._stats[name]
            st["docs"] += 1
            st["total_tokens"] += n_tok
            st["epochs"] = int(src._epoch)
            if src._epoch == 0:
                st["unique_tokens"] += n_tok
            else:
                st["repeated_tokens"] += n_tok

    def _produce_batch(self) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        B, T = self.batch_size, self.seq_length
        needed_tokens = B * T + 1
        self._fill_buffer(needed_tokens)
        batch_tokens = self._token_buffer[:needed_tokens]
        self._token_buffer = self._token_buffer[needed_tokens - 1 :]
        buf = torch.tensor(batch_tokens, dtype=torch.long)
        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)
        self._producer_ntok_total += B * T
        cursor = self._capture_cursor_snapshot(ntok_total=self._producer_ntok_total)
        return x, y, cursor

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.prefetch_batches > 0 and self._prefetch_queue is None:
            self._start_prefetch()
        if self._prefetch_queue is not None:
            item = self._prefetch_queue.get()
            if len(item) == 2 and item[0] is _PREFETCH_ERROR:
                raise item[1]
            x, y, cursor = item
        else:
            with self._worker_lock:
                x, y, cursor = self._produce_batch()
        self._last_cursor = cursor
        self.ntok_total = cursor["ntok_total"]
        if self.device == "cuda":
            return x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        return x, y

    def format_source_stats(self) -> str:
        stats = self._last_cursor.get("stats", self._stats)
        parts = []
        for name, w in zip(self._source_names, self.weights):
            st = stats.get(name, {})
            u = st.get("unique_tokens", 0)
            r = st.get("repeated_tokens", 0)
            t = st.get("total_tokens", 0)
            ep = st.get("epochs", 0)
            parts.append(f"{name}(w={w:.2f},u={u/1e6:.1f}M,r={r/1e6:.1f}M,t={t/1e6:.1f}M,ep={ep})")
        return " | ".join(parts)


class CachedHFValidationLoader:
    """Cached data loader for HuggingFace streaming validation datasets.

    Caches tokenized validation data (and UTF-8 byte count metadata for exact
    bits-per-byte evaluation) to disk on first run. Subsequent validations load
    directly from cache, avoiding redundant network fetches and tokenization.
    """

    def __init__(
        self,
        config: HFDatasetConfig,
        tokenizer,  # TokenizerWrapper
        batch_size: int,
        seq_length: int,
        process_rank: int,
        num_processes: int,
        tokenizer_backend: str = "tiktoken",
        tokenizer_name: str = "gpt2",
        device: Optional[str] = None,
        base_dataset: Optional[Any] = None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.tokenizer_backend = tokenizer_backend
        self.tokenizer_name = tokenizer_name
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self._base_dataset = base_dataset

        # Generate cache key and paths
        self.cache_key = generate_cache_key(config, tokenizer_backend, tokenizer_name)
        cache_dir = config.cache_dir or "data/hf_cache"
        self.cache_path = os.path.join(cache_dir, f"hf_val_cache_{self.cache_key}.bin")
        self.meta_path = f"{self.cache_path}.meta.json"

        # Token & byte storage
        self._tokens: Optional[np.ndarray] = None
        self._current_position = 0
        self.ntok_total = 0
        self.total_utf8_bytes: Optional[int] = None
        self.num_docs: int = 0

        # Load or create cache
        self._init_cache()
        self.reset()

    def _needs_uint32(self, tokens: Optional[List[int]] = None) -> bool:
        vocab_size = getattr(self.tokenizer, "vocab_size", 0) or 0
        if vocab_size > 65535:
            return True
        if tokens and max(tokens) > 65535:
            return True
        return False

    def _cache_needs_rebuild(self) -> bool:
        if not os.path.exists(self.cache_path):
            return True
        if self._needs_uint32():
            with open(self.cache_path, "rb") as f:
                header = np.frombuffer(f.read(DataShard.HEADER_SIZE), dtype=np.int32)
            if len(header) < 2 or header[1] != DataShard.VERSION_UINT32:
                print_rank0(
                    f"Existing validation cache {self.cache_path} uses uint16 (v{header[1] if len(header) >= 2 else '?'}) "
                    f"with vocab_size={getattr(self.tokenizer, 'vocab_size', '?')} > 65535; rebuilding as uint32."
                )
                return True
        return False

    def _init_cache(self):
        """Initialize cache: load existing or create new."""
        if not self._cache_needs_rebuild():
            self._load_from_cache()
        else:
            self._create_cache()

    def _load_from_cache(self):
        """Load cached tokens and optional BPB byte-count metadata from disk."""
        self._tokens = DataShard.load_data_shard(self.cache_path)
        self.ntok_total = len(self._tokens)
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.total_utf8_bytes = meta.get("total_utf8_bytes")
            self.num_docs = int(meta.get("num_docs", 0))
        print_rank0(
            f"Loaded {self.ntok_total:,} validation tokens "
            f"({self.total_utf8_bytes or 0:,} UTF-8 bytes) from cache: {self.cache_path}"
        )

    def _create_cache(self):
        """Create cache by tokenizing validation data."""
        # Only rank 0 creates the cache
        if self.process_rank == 0:
            print_rank0(f"Creating validation token cache: {self.cache_path}")
            self._fetch_and_cache_tokens()

        # Synchronize across ranks
        if dist is not None and dist.is_initialized():
            dist.barrier()

        # All ranks load from cache
        if self.process_rank != 0:
            self._load_from_cache()

    def _fetch_and_cache_tokens(self):
        """Fetch all validation samples, tokenize, count UTF-8 bytes, and write to cache."""
        if self._base_dataset is not None:
            dataset = copy.deepcopy(self._base_dataset)
        else:
            from datasets import load_dataset

            # Load dataset (streaming)
            dataset = load_dataset(
                self.config.dataset_name,
                self.config.dataset_config,
                split=self.config.split,
                streaming=True,
            )

        # Take only N samples for validation
        if self.config.take_samples is not None:
            dataset = dataset.take(self.config.take_samples)

        # Tokenize all samples and track exact UTF-8 bytes
        all_tokens: List[int] = []
        total_utf8_bytes = 0
        eos_id = self.tokenizer.eos_token_id
        sample_count = 0

        for example in dataset:
            text = example.get(self.config.text_column, "")
            if not text:
                continue

            total_utf8_bytes += len(text.encode("utf-8"))
            tokens = self.tokenizer.encode(text)
            tokens.append(eos_id)
            all_tokens.extend(tokens)
            sample_count += 1

            if sample_count % 100 == 0:
                print_rank0(
                    f"  Tokenized {sample_count} samples, {len(all_tokens):,} tokens, "
                    f"{total_utf8_bytes:,} UTF-8 bytes..."
                )

        print_rank0(
            f"  Completed: {sample_count} samples, {len(all_tokens):,} tokens, "
            f"{total_utf8_bytes:,} UTF-8 bytes"
        )

        # Convert to numpy array (uint32 for vocab > 65535 so token IDs never wrap)
        dtype = np.uint32 if self._needs_uint32(all_tokens) else np.uint16
        self._tokens = np.array(all_tokens, dtype=dtype)
        self.ntok_total = len(self._tokens)
        self.total_utf8_bytes = total_utf8_bytes
        self.num_docs = sample_count

        # Write to cache files
        self._write_cache()

    def _write_cache(self):
        """Write cached tokens in DataShard format and UTF-8 byte metadata sidecar."""
        cache_dir = os.path.dirname(self.cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        # Create header (same format as DataShard)
        header = np.zeros(256, dtype=np.int32)
        header[0] = DataShard.MAGIC_NUMBER
        header[1] = (
            DataShard.VERSION_UINT32
            if self._tokens.dtype == np.uint32
            else DataShard.VERSION
        )
        header[2] = len(self._tokens)

        with open(self.cache_path, "wb") as f:
            f.write(header.tobytes())
            f.write(self._tokens.tobytes())

        meta = {
            "total_tokens": int(self.ntok_total),
            "total_utf8_bytes": int(self.total_utf8_bytes or 0),
            "num_docs": int(self.num_docs),
            "dataset_name": self.config.dataset_name,
            "dataset_config": self.config.dataset_config,
            "split": self.config.split,
            "take_samples": self.config.take_samples,
            "tokenizer_backend": self.tokenizer_backend,
            "tokenizer_name": self.tokenizer_name,
        }
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print_rank0(f"  Cache written to: {self.cache_path}")

    def bpb_from_loss(self, loss_nats: float) -> Optional[float]:
        """Convert mean token cross-entropy loss (nats) to bits per byte (BPB)."""
        if not self.total_utf8_bytes or self.ntok_total <= 0:
            return None
        return compute_bpb(loss_nats, self.ntok_total, self.total_utf8_bytes)

    def num_eval_steps(self, max_steps: Optional[int] = None) -> int:
        """Return non-overlapping evaluation steps covering this cached slice."""
        tokens_per_step = self.batch_size * self.seq_length * self.num_processes
        if tokens_per_step <= 0:
            return 1
        available_steps = max(1, (self.ntok_total - 1) // tokens_per_step)
        if max_steps is not None and max_steps > 0:
            return min(available_steps, max_steps)
        return available_steps

    def reset(self):
        """Reset the data loader to the beginning."""
        self._current_position = self.process_rank * self.batch_size * self.seq_length

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get next batch of (input, target) tensors."""
        B, T = self.batch_size, self.seq_length
        needed_tokens = B * T + 1

        # Handle wrap-around if we reach end of tokens
        if self._current_position + needed_tokens > len(self._tokens):
            self._current_position = self.process_rank * self.batch_size * self.seq_length

        # Extract tokens for this batch
        buf = self._tokens[self._current_position : self._current_position + needed_tokens]
        buf = torch.tensor(buf.astype(np.int64), dtype=torch.long)

        x = buf[:-1].view(B, T)
        y = buf[1:].view(B, T)

        # Advance position (stride by all processes' worth)
        self._current_position += B * T * self.num_processes

        if self.device == "cuda":
            return x.cuda(), y.cuda()
        return x, y


class SLMShardDataLoader:
    """Distributed loader for pre-scored Rho-1 SLM shards (uint16 tokens + fp16 ref_loss).

    Expects paired files in ``slm_data_dir``:
      - ``shard_XXXX_tokens.bin``: raw ``uint16``, shape ``(N, block_size)``
      - ``shard_XXXX_ref_loss.bin``: raw ``float16``, shape ``(N, block_size)``

    Alignment contract (T12 manifest):
      ``ref_loss[b, i]`` is the reference model's cross-entropy (nats) predicting
      ``tokens[b, i + 1]`` from ``tokens[b, :i + 1]`` for ``i in 0..block_size-2``,
      and ``ref_loss[b, block_size - 1] == 0.0`` (no next-token target inside block).

    Accordingly, when emitting a sequence covering ``[off : off + T]`` within a block:
      - ``x = tokens[b, off : off + T]`` (int64)
      - ``ref_loss = ref[b, off : off + T]`` (float16)
      - if ``off + T < block_size``: ``y = tokens[b, off + 1 : off + T + 1]``
      - if ``off + T == block_size``: ``y[:-1] = tokens[b, off + 1 : block_size]``,
        ``y[-1] = -1`` (``ignore_index=-1`` so position ``block_size - 1`` is ignored).
    """

    def __init__(
        self,
        slm_data_dir: str,
        batch_size: int,
        seq_length: int,
        process_rank: int,
        num_processes: int,
        block_size: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.slm_data_dir = slm_data_dir
        self.batch_size = int(batch_size)
        self.seq_length = int(seq_length)
        self.process_rank = int(process_rank)
        self.num_processes = int(num_processes)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if block_size is None:
            manifest_path = os.path.join(slm_data_dir, "manifest.json")
            if os.path.exists(manifest_path):
                with open(manifest_path, "r") as f:
                    manifest = json.load(f)
                block_size = int(manifest.get("block_size", 4096))
            else:
                block_size = 4096
        self.block_size = int(block_size)

        if self.seq_length <= 0 or self.block_size % self.seq_length != 0:
            raise ValueError(
                f"block_size ({self.block_size}) must be a positive multiple of "
                f"seq_length ({self.seq_length})"
            )

        self.token_files = sorted(
            glob.glob(os.path.join(slm_data_dir, "shard_*_tokens.bin"))
        )
        if not self.token_files:
            raise ValueError(
                f"No SLM token shards matching shard_*_tokens.bin found in {slm_data_dir}"
            )

        self.ref_files: List[str] = []
        self.shard_blocks: List[int] = []
        self.shard_offsets: List[int] = []
        row_bytes = self.block_size * 2  # uint16 / float16 = 2 bytes per element
        offset = 0
        for tok_path in self.token_files:
            ref_path = tok_path.replace("_tokens.bin", "_ref_loss.bin")
            if not os.path.exists(ref_path):
                raise ValueError(f"Missing paired ref_loss shard for {tok_path}: {ref_path}")
            tok_size = os.path.getsize(tok_path)
            ref_size = os.path.getsize(ref_path)
            if tok_size != ref_size:
                raise ValueError(
                    f"Shard size mismatch for {tok_path}: tokens={tok_size} bytes, "
                    f"ref_loss={ref_size} bytes"
                )
            if tok_size == 0 or tok_size % row_bytes != 0:
                raise ValueError(
                    f"Shard {tok_path} size ({tok_size} bytes) is not a positive "
                    f"multiple of block row size ({row_bytes} bytes)"
                )
            n_blocks = tok_size // row_bytes
            self.ref_files.append(ref_path)
            self.shard_blocks.append(n_blocks)
            self.shard_offsets.append(offset)
            offset += n_blocks

        self.total_blocks = offset
        self.ntok_total = self.total_blocks * self.block_size
        self.seqs_per_block = self.block_size // self.seq_length
        self.total_seqs = self.total_blocks * self.seqs_per_block
        self._shard_ends = np.cumsum(self.shard_blocks, dtype=np.int64)

        self._open_shard_idx: int = -1
        self._tok_mm: Optional[np.memmap] = None
        self._ref_mm: Optional[np.memmap] = None

        self.reset()

    def _get_shard_memmaps(self, shard_idx: int) -> Tuple[np.memmap, np.memmap]:
        """Open (and cache a single active) memmap pair for ``shard_idx``."""
        if self._open_shard_idx != shard_idx:
            # Drop previous memmaps so only one shard stays mapped in page cache
            self._tok_mm = None
            self._ref_mm = None
            n_blocks = self.shard_blocks[shard_idx]
            self._tok_mm = np.memmap(
                self.token_files[shard_idx],
                dtype=np.uint16,
                mode="r",
                shape=(n_blocks, self.block_size),
            )
            self._ref_mm = np.memmap(
                self.ref_files[shard_idx],
                dtype=np.float16,
                mode="r",
                shape=(n_blocks, self.block_size),
            )
            self._open_shard_idx = shard_idx
        return self._tok_mm, self._ref_mm

    def set_batch_seq(self, batch_size: int, seq_length: int) -> None:
        """Update batch_size and seq_length."""
        if seq_length <= 0 or self.block_size % seq_length != 0:
            raise ValueError(
                f"block_size ({self.block_size}) must be a positive multiple of "
                f"seq_length ({seq_length})"
            )
        self.batch_size = int(batch_size)
        self.seq_length = int(seq_length)
        self.seqs_per_block = self.block_size // self.seq_length
        self.total_seqs = self.total_blocks * self.seqs_per_block

    def reset(self) -> None:
        """Reset cursor to the start of this rank's partition."""
        self.global_seq_idx = self.process_rank * self.batch_size

    def state_dict(self) -> Dict[str, Any]:
        """Return deterministic cursor state for checkpointing."""
        return {
            "loader_type": "slm_shard",
            "global_seq_idx": int(self.global_seq_idx),
            "batch_size": int(self.batch_size),
            "seq_length": int(self.seq_length),
            "process_rank": int(self.process_rank),
            "num_processes": int(self.num_processes),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore deterministic cursor state from checkpoint."""
        if not isinstance(state, dict) or "global_seq_idx" not in state:
            raise ValueError(
                f"Incompatible dataloader state for SLMShardDataLoader: keys={list(state.keys()) if isinstance(state, dict) else type(state)}"
            )
        self.global_seq_idx = int(state["global_seq_idx"])

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return next aligned ``(x, y, ref_loss)`` batch of shape ``(B, T)``."""
        B, T = self.batch_size, self.seq_length
        x_np = np.empty((B, T), dtype=np.int64)
        y_np = np.empty((B, T), dtype=np.int64)
        ref_np = np.empty((B, T), dtype=np.float16)

        base_seq = self.global_seq_idx
        for i in range(B):
            seq_id = (base_seq + i) % self.total_seqs
            block_g = seq_id // self.seqs_per_block
            sub_idx = seq_id % self.seqs_per_block
            off = sub_idx * T

            shard_idx = int(np.searchsorted(self._shard_ends, block_g, side="right"))
            local_block = block_g - self.shard_offsets[shard_idx]
            tok_mm, ref_mm = self._get_shard_memmaps(shard_idx)

            tok_row = tok_mm[local_block]
            ref_row = ref_mm[local_block]

            x_np[i] = tok_row[off : off + T]
            ref_np[i] = ref_row[off : off + T]
            if off + T < self.block_size:
                y_np[i] = tok_row[off + 1 : off + T + 1]
            else:
                if T > 1:
                    y_np[i, :-1] = tok_row[off + 1 : self.block_size]
                y_np[i, -1] = -1

        self.global_seq_idx += B * self.num_processes

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)
        ref_loss = torch.from_numpy(ref_np)

        if self.device == "cuda":
            return (
                x.cuda(non_blocking=True),
                y.cuda(non_blocking=True),
                ref_loss.cuda(non_blocking=True),
            )
        return x, y, ref_loss


class TokenShardDataLoader:
    """Distributed loader for pre-tokenized uint16 binary shards (``shard_XXXX_tokens.bin``).

    Expects ``shard_XXXX_tokens.bin`` files in ``data_dir`` containing raw ``uint16``
    token IDs of shape ``(N, block_size)`` (default ``block_size=4096``, read from
    ``manifest.json`` if present). Supports DDP disjoint partitioning, shard-boundary
    crossing, single-shard memmap caching (flat cgroup RAM), and exact cursor
    checkpointing via ``state_dict`` / ``load_state_dict``.
    """

    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        seq_length: int,
        process_rank: int,
        num_processes: int,
        block_size: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.data_dir = data_dir
        self.batch_size = int(batch_size)
        self.seq_length = int(seq_length)
        self.process_rank = int(process_rank)
        self.num_processes = int(num_processes)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if block_size is None:
            manifest_path = os.path.join(data_dir, "manifest.json")
            if os.path.exists(manifest_path):
                with open(manifest_path, "r") as f:
                    manifest = json.load(f)
                block_size = int(manifest.get("block_size", 4096))
            else:
                block_size = 4096
        self.block_size = int(block_size)

        if self.seq_length <= 0 or self.block_size % self.seq_length != 0:
            raise ValueError(
                f"block_size ({self.block_size}) must be a positive multiple of "
                f"seq_length ({self.seq_length})"
            )

        self.token_files = sorted(
            glob.glob(os.path.join(data_dir, "shard_*_tokens.bin"))
        )
        if not self.token_files:
            raise ValueError(
                f"No token shards matching shard_*_tokens.bin found in {data_dir}"
            )

        self.shard_blocks: List[int] = []
        self.shard_offsets: List[int] = []
        row_bytes = self.block_size * 2  # uint16 = 2 bytes per token
        offset = 0
        for tok_path in self.token_files:
            tok_size = os.path.getsize(tok_path)
            if tok_size == 0 or tok_size % row_bytes != 0:
                raise ValueError(
                    f"Shard {tok_path} size ({tok_size} bytes) is not a positive "
                    f"multiple of block row size ({row_bytes} bytes)"
                )
            n_blocks = tok_size // row_bytes
            self.shard_blocks.append(n_blocks)
            self.shard_offsets.append(offset)
            offset += n_blocks

        self.total_blocks = offset
        self.ntok_total = self.total_blocks * self.block_size
        self.seqs_per_block = self.block_size // self.seq_length
        self.total_seqs = self.total_blocks * self.seqs_per_block
        self._shard_ends = np.cumsum(self.shard_blocks, dtype=np.int64)
        self._open_shard_idx: int = -1
        self._tok_mm: Optional[np.memmap] = None
        self.reset()

    def _get_shard_memmap(self, shard_idx: int) -> np.memmap:
        if self._open_shard_idx != shard_idx:
            self._tok_mm = None
            n_blocks = self.shard_blocks[shard_idx]
            self._tok_mm = np.memmap(
                self.token_files[shard_idx],
                dtype=np.uint16,
                mode="r",
                shape=(n_blocks, self.block_size),
            )
            self._open_shard_idx = shard_idx
        return self._tok_mm

    def set_batch_seq(self, batch_size: int, seq_length: int) -> None:
        if seq_length <= 0 or self.block_size % seq_length != 0:
            raise ValueError(
                f"block_size ({self.block_size}) must be a positive multiple of "
                f"seq_length ({seq_length})"
            )
        self.batch_size = int(batch_size)
        self.seq_length = int(seq_length)
        self.seqs_per_block = self.block_size // self.seq_length
        self.total_seqs = self.total_blocks * self.seqs_per_block

    def reset(self) -> None:
        self.global_seq_idx = self.process_rank * self.batch_size

    def state_dict(self) -> Dict[str, Any]:
        return {
            "global_seq_idx": int(self.global_seq_idx),
            "process_rank": int(self.process_rank),
            "num_processes": int(self.num_processes),
            "seq_length": int(self.seq_length),
            "batch_size": int(self.batch_size),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or "global_seq_idx" not in state:
            raise ValueError(
                f"Incompatible dataloader state for TokenShardDataLoader: "
                f"keys={list(state.keys()) if isinstance(state, dict) else type(state)}"
            )
        self.global_seq_idx = int(state["global_seq_idx"])

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return next aligned ``(x, y)`` batch of shape ``(B, T)``."""
        B, T = self.batch_size, self.seq_length
        x_np = np.empty((B, T), dtype=np.int64)
        y_np = np.empty((B, T), dtype=np.int64)

        base_seq = self.global_seq_idx
        for i in range(B):
            seq_id = (base_seq + i) % self.total_seqs
            block_g = seq_id // self.seqs_per_block
            sub_idx = seq_id % self.seqs_per_block
            off = sub_idx * T

            shard_idx = int(np.searchsorted(self._shard_ends, block_g, side="right"))
            local_block = block_g - self.shard_offsets[shard_idx]
            tok_mm = self._get_shard_memmap(shard_idx)
            tok_row = tok_mm[local_block]

            x_np[i] = tok_row[off : off + T]
            if off + T < self.block_size:
                y_np[i] = tok_row[off + 1 : off + T + 1]
            else:
                if T > 1:
                    y_np[i, :-1] = tok_row[off + 1 : self.block_size]
                y_np[i, -1] = -1

        self.global_seq_idx += B * self.num_processes

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)
        if self.device == "cuda":
            return x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        return x, y


def render_chatml_with_mask(
    messages: List[Dict[str, str]],
    tokenizer: Any,
) -> Tuple[List[int], List[int]]:
    """Render a ChatML conversation into (token_ids, loss_mask).

    Uses the exact HuggingFaceTB/cosmo2-tokenizer ChatML template:
        <|im_start|>{role}\n{content}<|im_end|>\n
    Sets loss_mask=1 ONLY on assistant content tokens and the assistant's
    <|im_end|> token, and 0 on all system/user/template/trailing-newline tokens.
    """
    tokens: List[int] = []
    mask: List[int] = []
    im_end_ids = tokenizer.encode("<|im_end|>")
    nl_ids = tokenizer.encode("\n")

    for msg in messages:
        role = msg["role"]
        content = msg.get("content") or ""
        header_ids = tokenizer.encode(f"<|im_start|>{role}\n")
        content_ids = tokenizer.encode(content) if content else []

        tokens.extend(header_ids)
        mask.extend([0] * len(header_ids))

        is_assistant = role == "assistant"
        tokens.extend(content_ids)
        mask.extend([1 if is_assistant else 0] * len(content_ids))

        tokens.extend(im_end_ids)
        mask.extend([1 if is_assistant else 0] * len(im_end_ids))

        tokens.extend(nl_ids)
        mask.extend([0] * len(nl_ids))

    return tokens, mask


def pack_sft_sequences(
    samples: Any,
    seq_len: int,
    eos_token_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack (tokens, mask) samples into fixed (N, seq_len + 1) blocks separated by EOS.

    Each block has length ``seq_len + 1`` so ``x = block[:-1]`` and
    ``y = block[1:]`` (masked to ``-1`` wherever ``mask[1:] == 0``).
    Blocks with zero unmasked target tokens are dropped to prevent NaN loss.
    """
    block_len = int(seq_len) + 1
    buf_toks: List[int] = []
    buf_mask: List[int] = []
    blocks_toks: List[List[int]] = []
    blocks_mask: List[List[int]] = []

    for toks, msk in samples:
        if len(toks) != len(msk):
            raise ValueError(f"Token/mask length mismatch: {len(toks)} vs {len(msk)}")
        if not toks:
            continue
        buf_toks.extend(toks)
        buf_mask.extend(msk)
        buf_toks.append(int(eos_token_id))
        buf_mask.append(0)

        while len(buf_toks) >= block_len:
            bt = buf_toks[:block_len]
            bm = buf_mask[:block_len]
            buf_toks = buf_toks[block_len:]
            buf_mask = buf_mask[block_len:]
            if any(bm[1:]):
                blocks_toks.append(bt)
                blocks_mask.append(bm)

    if not blocks_toks:
        return (
            np.empty((0, block_len), dtype=np.uint16),
            np.empty((0, block_len), dtype=np.uint8),
        )
    return (
        np.asarray(blocks_toks, dtype=np.uint16),
        np.asarray(blocks_mask, dtype=np.uint8),
    )


class SFTPackedDataLoader:
    """Distributed packed SFT dataloader with assistant-only loss mask and optional replay.

    Expects ``sft_tokens.bin`` (uint16) and ``sft_mask.bin`` (uint8) in ``sft_data_dir``,
    both shaped ``(N_sft, seq_length + 1)``. When ``replay_data_dir`` and
    ``replay_ratio > 0`` are set, deterministically mixes full-token-loss pretraining
    sequences from ``shard_*_tokens.bin`` in ``replay_data_dir`` at the exact target
    sequence/token fraction ``replay_ratio`` using a stateless Bresenham schedule.
    """

    def __init__(
        self,
        sft_data_dir: str,
        batch_size: int,
        seq_length: int,
        process_rank: int,
        num_processes: int,
        replay_data_dir: Optional[str] = None,
        replay_ratio: float = 0.0,
        device: Optional[str] = None,
    ):
        self.sft_data_dir = sft_data_dir
        self.batch_size = int(batch_size)
        self.seq_length = int(seq_length)
        self.block_len = self.seq_length + 1
        self.process_rank = int(process_rank)
        self.num_processes = int(num_processes)
        self.replay_data_dir = replay_data_dir
        self.replay_ratio = float(replay_ratio)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if not (0.0 <= self.replay_ratio < 1.0):
            raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {self.replay_ratio}")

        tok_path = os.path.join(sft_data_dir, "sft_tokens.bin")
        mask_path = os.path.join(sft_data_dir, "sft_mask.bin")
        if not os.path.exists(tok_path) or not os.path.exists(mask_path):
            raise ValueError(
                f"SFTPackedDataLoader requires sft_tokens.bin and sft_mask.bin in {sft_data_dir}"
            )

        tok_bytes = os.path.getsize(tok_path)
        mask_bytes = os.path.getsize(mask_path)
        row_tok_bytes = self.block_len * 2
        row_mask_bytes = self.block_len
        if tok_bytes == 0 or tok_bytes % row_tok_bytes != 0:
            raise ValueError(
                f"{tok_path} size ({tok_bytes}) is not a positive multiple of {row_tok_bytes}"
            )
        n_tok_rows = tok_bytes // row_tok_bytes
        if mask_bytes != n_tok_rows * row_mask_bytes:
            raise ValueError(
                f"Mask size mismatch: expected {n_tok_rows * row_mask_bytes}, got {mask_bytes}"
            )

        self.num_sft_seqs = n_tok_rows
        self._sft_tok_mm = np.memmap(
            tok_path, dtype=np.uint16, mode="r", shape=(self.num_sft_seqs, self.block_len)
        )
        self._sft_mask_mm = np.memmap(
            mask_path, dtype=np.uint8, mode="r", shape=(self.num_sft_seqs, self.block_len)
        )
        self.ntok_total = self.num_sft_seqs * self.seq_length

        # Optional pretraining replay shards (SLMShardDataLoader uint16 format)
        self.replay_files: List[str] = []
        self.replay_shard_blocks: List[int] = []
        self.replay_shard_offsets: List[int] = []
        self.replay_block_size: int = 4096
        self.replay_seqs_per_block: int = 1
        self.total_replay_seqs: int = 0
        self._open_replay_shard: int = -1
        self._replay_mm: Optional[np.memmap] = None

        if self.replay_data_dir and self.replay_ratio > 0.0:
            manifest_path = os.path.join(self.replay_data_dir, "manifest.json")
            if os.path.exists(manifest_path):
                with open(manifest_path, "r") as f:
                    self.replay_block_size = int(json.load(f).get("block_size", 4096))
            if self.replay_block_size % self.seq_length != 0:
                raise ValueError(
                    f"replay_block_size ({self.replay_block_size}) must be a multiple of "
                    f"seq_length ({self.seq_length})"
                )
            self.replay_seqs_per_block = self.replay_block_size // self.seq_length
            self.replay_files = sorted(
                glob.glob(os.path.join(self.replay_data_dir, "shard_*_tokens.bin"))
            )
            if not self.replay_files:
                raise ValueError(
                    f"No replay shards matching shard_*_tokens.bin in {self.replay_data_dir}"
                )
            row_bytes = self.replay_block_size * 2
            offset = 0
            for path in self.replay_files:
                sz = os.path.getsize(path)
                if sz == 0 or sz % row_bytes != 0:
                    raise ValueError(
                        f"Replay shard {path} size ({sz}) not a multiple of {row_bytes}"
                    )
                n_blocks = sz // row_bytes
                self.replay_shard_blocks.append(n_blocks)
                self.replay_shard_offsets.append(offset)
                offset += n_blocks
            self._replay_shard_ends = np.cumsum(self.replay_shard_blocks)
            self.total_replay_seqs = offset * self.replay_seqs_per_block

        self.reset()

    def _get_replay_memmap(self, shard_idx: int) -> np.memmap:
        if self._open_replay_shard != shard_idx:
            self._replay_mm = None
            n_blocks = self.replay_shard_blocks[shard_idx]
            self._replay_mm = np.memmap(
                self.replay_files[shard_idx],
                dtype=np.uint16,
                mode="r",
                shape=(n_blocks, self.replay_block_size),
            )
            self._open_replay_shard = shard_idx
        return self._replay_mm

    def is_replay_seq(self, seq_id: int) -> bool:
        """Stateless deterministic Bresenham selector for replay sequences."""
        if self.total_replay_seqs <= 0 or self.replay_ratio <= 0.0:
            return False
        return int((seq_id + 1) * self.replay_ratio) > int(seq_id * self.replay_ratio)

    def num_eval_steps(self, max_steps: Optional[int] = None) -> int:
        seqs_per_step = self.batch_size * self.num_processes
        if seqs_per_step <= 0:
            return 1
        available = max(1, self.num_sft_seqs // seqs_per_step)
        if max_steps is not None and max_steps > 0:
            return min(available, max_steps)
        return available

    def reset(self) -> None:
        self.global_seq_idx = self.process_rank * self.batch_size

    def state_dict(self) -> Dict[str, Any]:
        return {
            "global_seq_idx": int(self.global_seq_idx),
            "batch_size": self.batch_size,
            "seq_length": self.seq_length,
            "replay_ratio": self.replay_ratio,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or "global_seq_idx" not in state:
            raise ValueError(f"Incompatible dataloader state for SFTPackedDataLoader: {state!r}")
        self.global_seq_idx = int(state["global_seq_idx"])

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = self.batch_size, self.seq_length
        x_np = np.empty((B, T), dtype=np.int64)
        y_np = np.empty((B, T), dtype=np.int64)

        base_seq = self.global_seq_idx
        for i in range(B):
            seq_id = base_seq + i
            if self.is_replay_seq(seq_id):
                r_idx = int(seq_id * self.replay_ratio) % self.total_replay_seqs
                block_g = r_idx // self.replay_seqs_per_block
                sub_idx = r_idx % self.replay_seqs_per_block
                off = sub_idx * T
                shard_idx = int(np.searchsorted(self._replay_shard_ends, block_g, side="right"))
                local_block = block_g - self.replay_shard_offsets[shard_idx]
                row = self._get_replay_memmap(shard_idx)[local_block]
                x_np[i] = row[off : off + T]
                if off + T < self.replay_block_size:
                    y_np[i] = row[off + 1 : off + T + 1]
                else:
                    if T > 1:
                        y_np[i, :-1] = row[off + 1 : self.replay_block_size]
                    y_np[i, -1] = -1
            else:
                s_idx = (seq_id - int(seq_id * self.replay_ratio)) % self.num_sft_seqs
                tok_row = self._sft_tok_mm[s_idx]
                mask_row = self._sft_mask_mm[s_idx]
                x_np[i] = tok_row[:T]
                y_row = tok_row[1 : T + 1].astype(np.int64)
                y_row[mask_row[1 : T + 1] == 0] = -1
                y_np[i] = y_row

        self.global_seq_idx += B * self.num_processes

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)
        if self.device == "cuda":
            return x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        return x, y


def save_bucketed_sft_dataset(
    samples: Any,
    out_dir: str,
    max_seq_len: int = 4096,
    buckets: Tuple[int, ...] = (512, 1024, 2048, 4096),
    pad_token_id: int = 0,
) -> Dict[str, Any]:
    """Save single-conversation (tokens, mask) samples as CSR binary shards for SFTBucketedDataLoader.

    Filters out conversations whose input length ``len(toks) - 1`` exceeds ``max_seq_len``,
    whose length is < 2, or that have zero unmasked assistant target tokens.
    Writes ``sft_tokens.bin`` (uint16), ``sft_mask.bin`` (uint8), ``sft_offsets.bin`` (int64),
    and ``sft_active_counts.bin`` (int32).
    """
    os.makedirs(out_dir, exist_ok=True)
    sorted_buckets = tuple(sorted(int(b) for b in buckets))
    max_len = min(int(max_seq_len), sorted_buckets[-1])

    flat_toks: List[np.ndarray] = []
    flat_mask: List[np.ndarray] = []
    offsets: List[int] = [0]
    active_counts: List[int] = []
    bucket_counts: Dict[int, int] = {b: 0 for b in sorted_buckets}
    dropped_too_long = 0
    dropped_no_asst = 0
    total_tokens = 0
    total_active = 0

    for toks, msk in samples:
        if len(toks) != len(msk):
            raise ValueError(f"Token/mask length mismatch: {len(toks)} vs {len(msk)}")
        if len(toks) < 2:
            dropped_no_asst += 1
            continue
        seq_len_x = len(toks) - 1
        if seq_len_x > max_len:
            dropped_too_long += 1
            continue
        act = int(sum(1 for m in msk[1:] if m))
        if act <= 0:
            dropped_no_asst += 1
            continue
        t_arr = np.asarray(toks, dtype=np.uint16)
        m_arr = np.asarray(msk, dtype=np.uint8)
        flat_toks.append(t_arr)
        flat_mask.append(m_arr)
        total_tokens += len(toks)
        total_active += act
        offsets.append(total_tokens)
        active_counts.append(act)
        for b in sorted_buckets:
            if seq_len_x <= b:
                bucket_counts[b] += 1
                break

    if flat_toks:
        toks_cat = np.concatenate(flat_toks)
        mask_cat = np.concatenate(flat_mask)
    else:
        toks_cat = np.empty((0,), dtype=np.uint16)
        mask_cat = np.empty((0,), dtype=np.uint8)

    offsets_arr = np.asarray(offsets, dtype=np.int64)
    active_arr = np.asarray(active_counts, dtype=np.int32)

    toks_cat.tofile(os.path.join(out_dir, "sft_tokens.bin"))
    mask_cat.tofile(os.path.join(out_dir, "sft_mask.bin"))
    offsets_arr.tofile(os.path.join(out_dir, "sft_offsets.bin"))
    active_arr.tofile(os.path.join(out_dir, "sft_active_counts.bin"))

    num_convs = len(active_counts)
    return {
        "format": "bucketed_v1",
        "max_seq_len": max_len,
        "buckets": list(sorted_buckets),
        "pad_token_id": int(pad_token_id),
        "num_conversations": num_convs,
        "dropped_too_long": dropped_too_long,
        "dropped_no_asst": dropped_no_asst,
        "total_tokens": total_tokens,
        "total_assistant_tokens": total_active,
        "mean_assistant_tokens_per_conv": round(total_active / max(num_convs, 1), 2),
        "bucket_counts": {str(k): v for k, v in bucket_counts.items()},
    }


class SFTBucketedDataLoader:
    """Length-bucketed single-conversation SFT dataloader with active-token-weighted replay.

    Each row contains exactly ONE conversation, right-padded to its bucket length with
    ``pad_token_id`` (targets padded with ``-1``). This eliminates all 4 BlaGPT
    cross-document leak paths (attention, RoPE, Latent Lattice recurrence, Engram 3-grams).

    All DDP ranks receive the same bucket length on every microbatch, with
    ``per_rank_bs = max(1, micro_token_budget // bucket_len)`` to keep tokens per
    microbatch approximately constant.

    When ``replay_data_dir`` and ``replay_ratio > 0`` are set, mixes full-token-loss
    replay microbatches so that replay accounts for ``replay_ratio`` of **active (non-masked)
    loss tokens**, synchronized deterministically across all ranks.
    """

    def __init__(
        self,
        sft_data_dir: str,
        micro_token_budget: int,
        max_seq_len: int,
        process_rank: int,
        num_processes: int,
        buckets: Tuple[int, ...] = (512, 1024, 2048, 4096),
        pad_token_id: int = 0,
        replay_data_dir: Optional[str] = None,
        replay_ratio: float = 0.0,
        seed: int = 1337,
        device: Optional[str] = None,
    ):
        self.sft_data_dir = sft_data_dir
        self.micro_token_budget = int(micro_token_budget)
        self.max_seq_len = int(max_seq_len)
        self.seq_length = self.max_seq_len
        self.batch_size = max(1, self.micro_token_budget // self.max_seq_len)
        self.process_rank = int(process_rank)
        self.num_processes = int(num_processes)
        self.buckets = tuple(sorted(int(b) for b in buckets if int(b) <= self.max_seq_len))
        if not self.buckets:
            self.buckets = (self.max_seq_len,)
        self.pad_token_id = int(pad_token_id)
        self.replay_data_dir = replay_data_dir
        self.replay_ratio = float(replay_ratio)
        self.seed = int(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if not (0.0 <= self.replay_ratio < 1.0):
            raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {self.replay_ratio}")

        tok_path = os.path.join(sft_data_dir, "sft_tokens.bin")
        mask_path = os.path.join(sft_data_dir, "sft_mask.bin")
        off_path = os.path.join(sft_data_dir, "sft_offsets.bin")
        act_path = os.path.join(sft_data_dir, "sft_active_counts.bin")
        for p in (tok_path, mask_path, off_path):
            if not os.path.exists(p):
                raise ValueError(f"SFTBucketedDataLoader missing required file: {p}")

        self._sft_tok_mm = np.memmap(tok_path, dtype=np.uint16, mode="r")
        self._sft_mask_mm = np.memmap(mask_path, dtype=np.uint8, mode="r")
        self._offsets = np.fromfile(off_path, dtype=np.int64)
        if len(self._offsets) < 2:
            raise ValueError(f"SFTBucketedDataLoader: empty offsets in {off_path}")
        self.num_sft_convs = len(self._offsets) - 1
        self.num_sft_seqs = self.num_sft_convs
        self.ntok_total = int(self._offsets[-1])

        if os.path.exists(act_path):
            self._active_counts = np.fromfile(act_path, dtype=np.int32)
        else:
            counts = np.empty(self.num_sft_convs, dtype=np.int32)
            for c in range(self.num_sft_convs):
                s0, s1 = int(self._offsets[c]), int(self._offsets[c + 1])
                counts[c] = int(self._sft_mask_mm[s0 + 1 : s1].sum()) if s1 > s0 + 1 else 0
            self._active_counts = counts

        self.total_sft_active_tokens = int(self._active_counts.sum())

        # Optional pretraining replay shards (SLMShardDataLoader uint16 format)
        self.replay_files: List[str] = []
        self.replay_shard_blocks: List[int] = []
        self.replay_shard_offsets: List[int] = []
        self.replay_block_size: int = 4096
        self.replay_seq_len: int = self.max_seq_len
        self.replay_per_rank_bs: int = max(1, self.micro_token_budget // self.max_seq_len)
        self.replay_seqs_per_block: int = 1
        self.total_replay_seqs: int = 0
        self._open_replay_shard: int = -1
        self._replay_mm: Optional[np.memmap] = None

        if self.replay_data_dir and self.replay_ratio > 0.0:
            manifest_path = os.path.join(self.replay_data_dir, "manifest.json")
            if os.path.exists(manifest_path):
                with open(manifest_path, "r") as f:
                    self.replay_block_size = int(json.load(f).get("block_size", 4096))
            self.replay_seq_len = min(self.max_seq_len, self.replay_block_size)
            if self.replay_block_size % self.replay_seq_len != 0:
                raise ValueError(
                    f"replay_block_size ({self.replay_block_size}) must be a multiple of "
                    f"replay_seq_len ({self.replay_seq_len})"
                )
            self.replay_seqs_per_block = self.replay_block_size // self.replay_seq_len
            self.replay_per_rank_bs = max(1, self.micro_token_budget // self.replay_seq_len)
            self.replay_files = sorted(
                glob.glob(os.path.join(self.replay_data_dir, "shard_*_tokens.bin"))
            )
            if not self.replay_files:
                raise ValueError(
                    f"No replay shards matching shard_*_tokens.bin in {self.replay_data_dir}"
                )
            row_bytes = self.replay_block_size * 2
            offset = 0
            for path in self.replay_files:
                sz = os.path.getsize(path)
                if sz == 0 or sz % row_bytes != 0:
                    raise ValueError(
                        f"Replay shard {path} size ({sz}) not a multiple of {row_bytes}"
                    )
                n_blocks = sz // row_bytes
                self.replay_shard_blocks.append(n_blocks)
                self.replay_shard_offsets.append(offset)
                offset += n_blocks
            self._replay_shard_ends = np.cumsum(self.replay_shard_blocks)
            self.total_replay_seqs = offset * self.replay_seqs_per_block

        self.last_batch_meta: List[Dict[str, Any]] = []
        self._sft_microbatches: List[Tuple[int, int, np.ndarray, int]] = []
        self.reset()

    def _build_epoch_microbatches(self, epoch: int) -> None:
        """Partition conversations into length-bucketed global microbatches for ``epoch``."""
        lengths_x = np.diff(self._offsets) - 1
        bucket_ids: Dict[int, List[int]] = {b: [] for b in self.buckets}
        for c in range(self.num_sft_convs):
            lx = int(lengths_x[c])
            if lx <= 0 or lx > self.buckets[-1] or int(self._active_counts[c]) <= 0:
                continue
            for b in self.buckets:
                if lx <= b:
                    bucket_ids[b].append(c)
                    break

        rng = np.random.default_rng(self.seed + int(epoch) * 1000003)
        microbatches: List[Tuple[int, int, np.ndarray, int]] = []
        for b in self.buckets:
            ids = bucket_ids[b]
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.int64)
            rng.shuffle(arr)
            per_rank_bs = max(1, self.micro_token_budget // b)
            global_bs = per_rank_bs * self.num_processes
            if len(arr) < global_bs:
                # Wrap small buckets (e.g. tiny unit tests) so at least 1 global microbatch exists
                reps = (global_bs + len(arr) - 1) // len(arr)
                arr = np.tile(arr, reps)[:global_bs]
            n_mb = len(arr) // global_bs
            for m in range(n_mb):
                sl = arr[m * global_bs : (m + 1) * global_bs]
                global_act = int(self._active_counts[sl].sum())
                microbatches.append((b, per_rank_bs, sl, global_act))

        if not microbatches:
            raise ValueError(
                f"SFTBucketedDataLoader built 0 microbatches from {self.sft_data_dir}"
            )
        order = rng.permutation(len(microbatches))
        self._sft_microbatches = [microbatches[int(i)] for i in order]

    def _get_replay_memmap(self, shard_idx: int) -> np.memmap:
        if self._open_replay_shard != shard_idx:
            self._replay_mm = None
            n_blocks = self.replay_shard_blocks[shard_idx]
            self._replay_mm = np.memmap(
                self.replay_files[shard_idx],
                dtype=np.uint16,
                mode="r",
                shape=(n_blocks, self.replay_block_size),
            )
            self._open_replay_shard = shard_idx
        return self._replay_mm

    def num_eval_steps(self, max_steps: Optional[int] = None) -> int:
        available = max(1, len(self._sft_microbatches))
        if max_steps is not None and max_steps > 0:
            return min(available, max_steps)
        return available

    def reset(self) -> None:
        self.epoch = 0
        self.sft_mb_cursor = 0
        self.replay_seq_cursor = 0
        self.sft_active_tokens_emitted = 0
        self.replay_active_tokens_emitted = 0
        self._build_epoch_microbatches(self.epoch)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "epoch": int(self.epoch),
            "sft_mb_cursor": int(self.sft_mb_cursor),
            "replay_seq_cursor": int(self.replay_seq_cursor),
            "sft_active_tokens_emitted": int(self.sft_active_tokens_emitted),
            "replay_active_tokens_emitted": int(self.replay_active_tokens_emitted),
            "micro_token_budget": self.micro_token_budget,
            "replay_ratio": self.replay_ratio,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict) or "sft_mb_cursor" not in state:
            raise ValueError(
                f"Incompatible dataloader state for SFTBucketedDataLoader: {state!r}"
            )
        self.epoch = int(state.get("epoch", 0))
        self._build_epoch_microbatches(self.epoch)
        self.sft_mb_cursor = int(state["sft_mb_cursor"])
        self.replay_seq_cursor = int(state.get("replay_seq_cursor", 0))
        self.sft_active_tokens_emitted = int(state.get("sft_active_tokens_emitted", 0))
        self.replay_active_tokens_emitted = int(state.get("replay_active_tokens_emitted", 0))

    def _should_emit_replay(self) -> bool:
        if self.total_replay_seqs <= 0 or self.replay_ratio <= 0.0:
            return False
        total = self.sft_active_tokens_emitted + self.replay_active_tokens_emitted
        if total <= 0:
            return False
        return self.replay_active_tokens_emitted < self.replay_ratio * total

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._should_emit_replay():
            T = self.replay_seq_len
            B = self.replay_per_rank_bs
            global_bs = B * self.num_processes
            x_np = np.empty((B, T), dtype=np.int64)
            y_np = np.empty((B, T), dtype=np.int64)
            base_r = self.replay_seq_cursor
            rank_start = base_r + self.process_rank * B
            meta: List[Dict[str, Any]] = []

            for i in range(B):
                r_idx = (rank_start + i) % self.total_replay_seqs
                block_g = r_idx // self.replay_seqs_per_block
                sub_idx = r_idx % self.replay_seqs_per_block
                off = sub_idx * T
                shard_idx = int(np.searchsorted(self._replay_shard_ends, block_g, side="right"))
                local_block = block_g - self.replay_shard_offsets[shard_idx]
                row = self._get_replay_memmap(shard_idx)[local_block]
                x_np[i] = row[off : off + T]
                if off + T < self.replay_block_size:
                    y_np[i] = row[off + 1 : off + T + 1]
                    act_i = T
                else:
                    if T > 1:
                        y_np[i, :-1] = row[off + 1 : self.replay_block_size]
                    y_np[i, -1] = -1
                    act_i = max(0, T - 1)
                meta.append(
                    {
                        "is_replay": True,
                        "conv_idx": int(r_idx),
                        "conv_len": T,
                        "active_tokens": int(act_i),
                        "bucket_len": T,
                    }
                )

            # Compute exact global active tokens for this replay microbatch (identical across ranks)
            global_act = 0
            for j in range(global_bs):
                r_j = (base_r + j) % self.total_replay_seqs
                sub_j = r_j % self.replay_seqs_per_block
                global_act += T if (sub_j * T + T < self.replay_block_size) else max(0, T - 1)

            self.replay_seq_cursor += global_bs
            self.replay_active_tokens_emitted += global_act
            self.last_batch_meta = meta
        else:
            if self.sft_mb_cursor >= len(self._sft_microbatches):
                self.epoch += 1
                self._build_epoch_microbatches(self.epoch)
                self.sft_mb_cursor = 0

            bucket_len, per_rank_bs, global_conv_ids, global_act = self._sft_microbatches[
                self.sft_mb_cursor
            ]
            self.sft_mb_cursor += 1
            self.sft_active_tokens_emitted += global_act

            B, T = per_rank_bs, bucket_len
            x_np = np.full((B, T), self.pad_token_id, dtype=np.int64)
            y_np = np.full((B, T), -1, dtype=np.int64)
            rank_ids = global_conv_ids[
                self.process_rank * B : (self.process_rank + 1) * B
            ]
            meta = []
            for i, c_idx in enumerate(rank_ids):
                c = int(c_idx)
                s0, s1 = int(self._offsets[c]), int(self._offsets[c + 1])
                lx = s1 - s0 - 1
                tok_slice = self._sft_tok_mm[s0:s1]
                msk_slice = self._sft_mask_mm[s0:s1]
                x_np[i, :lx] = tok_slice[:lx]
                y_slice = tok_slice[1 : lx + 1].astype(np.int64)
                y_slice[msk_slice[1 : lx + 1] == 0] = -1
                y_np[i, :lx] = y_slice
                meta.append(
                    {
                        "is_replay": False,
                        "conv_idx": c,
                        "conv_len": lx,
                        "active_tokens": int(self._active_counts[c]),
                        "bucket_len": T,
                    }
                )
            self.last_batch_meta = meta

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)
        if self.device == "cuda":
            return x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        return x, y
