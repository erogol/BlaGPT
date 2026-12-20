"""Unit tests for BlaGPT v2 (T40) architecture config and T44 optimizer integration."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bla_gpt"))

import model_registers  # noqa: F401
from best_model_config import BlaGPTV2Config
from bla_gpt import GPT, GPTConfig
from optimizers import describe_update_paths, get_optimizer
from optimizers.aurora import Aurora, aurora, sinkhorn_momentum_update
from utils import get_model


def _tiny_v2_config(**overrides) -> GPTConfig:
    kw = dict(
        n_layer=4,
        n_embd=128,
        n_head=8,
        n_kv_head=2,
        vocab_size=256,
        block_size=32,
        bias=False,
        attention="regular",
        activation="primer",
        mlp_expand=6,
        norm_layer="rmsnorm",
        rmsnorm_before_qk=True,
        pos_encoding="rotary",
        rope_theta=1_000_000,
        tie_embed_weights=True,
        zero_init_proj_layers=True,
        use_value_residual=True,
        use_unet_skips=True,
        unet_skip_init=0.25,
        use_depth_mup=True,
        depth_mup_alpha=1.0,
        depth_mup_scale_lr=False,
        z_loss_weight=1e-4,
        fp32_lm_head=False,
        rove=False,
        hisa=False,
        use_goat_sink_prior=False,
        use_composable_gated_attn=False,
        use_gated_norm=False,
        use_hybrid_norm=False,
        use_attn_res=False,
        lattice_enabled=False,
        use_engram=False,
    )
    kw.update(overrides)
    return GPTConfig(**kw)


def test_blagpt_v2_registered_config():
    cfg, cls = get_model("blagpt_v2")
    assert isinstance(cfg, BlaGPTV2Config)
    assert cls is GPT
    assert cfg.n_layer == 18
    assert cfg.n_embd == 2048
    assert cfg.n_head == 16
    assert cfg.n_kv_head == 4
    assert cfg.vocab_size == 151936
    assert cfg.tokenizer_name == "Qwen/Qwen3-1.7B"
    assert cfg.block_size == 4096
    assert cfg.bias is False
    assert cfg.attention == "regular"
    assert cfg.activation == "primer"
    assert cfg.mlp_expand == 6
    assert cfg.tie_embed_weights is True
    assert cfg.use_engram is False
    assert cfg.lattice_enabled is False
    assert cfg.use_attn_res is False
    assert cfg.hisa is False
    assert cfg.rove is False
    assert cfg.fp32_lm_head is False
    assert cfg.z_loss_weight == pytest.approx(1e-4)
    assert cfg.optimizer_args["headwise_qk_aurora"] is True
    assert cfg.optimizer_args["sinkhorn_emb"] is True
    assert cfg.optimizer_args["sinkhorn_gamma"] == pytest.approx(0.0221)


def test_headwise_qk_aurora_tagging_and_update():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1337)
    for scale_lr in (False, True):
        m = GPT(_tiny_v2_config(depth_mup_scale_lr=scale_lr)).to(device)
        opt = get_optimizer(
            "Aurora",
            dict(
                weight_decay=0.008,
                mu=0.95,
                nesterov=True,
                pp_iterations=2,
                pp_beta=0.5,
                headwise_qk_aurora=True,
                sinkhorn_emb=True,
                sinkhorn_gamma=0.0221,
            ),
            lr=0.01,
            model=m,
        )
        n_q = sum(
            1 for p in m.parameters() if opt._headwise_meta.get(p, (None,))[0] == "q"
        )
        n_kv = sum(
            1 for p in m.parameters() if opt._headwise_meta.get(p, (None,))[0] == "kv"
        )
        assert n_q == 4 and n_kv == 4

        x = torch.randint(0, 256, (2, 16), device=device)
        y = torch.randint(0, 256, (2, 16), device=device)
        _, loss = m(x, y)
        loss = loss["total"] if isinstance(loss, dict) else loss
        loss.backward()
        opt.step()
        for name, p in m.named_parameters():
            assert torch.isfinite(p).all(), f"Non-finite param {name}"

    # Verify headwise Q update differs from full-matrix Aurora while matching RMS
    G_ref = torch.randn(128, 128, device=device)
    W0 = torch.zeros(128, 128, device=device)
    W1 = torch.zeros(128, 128, device=device)
    aurora(W0, G_ref.clone(), torch.zeros_like(W0), eta=0.01, weight_decay=0.0)
    aurora(
        W1,
        G_ref.clone(),
        torch.zeros_like(W1),
        eta=0.01,
        weight_decay=0.0,
        headwise_mode="q",
        headwise_n_heads=8,
        headwise_head_dim=16,
    )
    assert (W0 - W1).abs().max().item() > 1e-4
    r0 = W0.pow(2).mean().sqrt().item()
    r1 = W1.pow(2).mean().sqrt().item()
    assert abs(r0 - r1) / r0 < 0.05


def test_sinkhorn_emb_tied_weights_and_state_resume():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1337)
    W = torch.zeros(64, 32, device=device)
    G = torch.randn(64, 32, device=device)
    G[:4] = 0.0
    M = torch.zeros_like(W)
    sinkhorn_momentum_update(W, G, M, eta=0.01, gamma=0.18, beta=0.95, K=11, tau=1e-3, eps=1e-20)
    assert (W[:4] == 0.0).all()
    row_rms = (-W[4:] / (0.01 * 0.18)).pow(2).mean(dim=1).sqrt()
    assert (row_rms - 1.0).abs().max().item() < 1e-3

    m = GPT(_tiny_v2_config()).to(device)
    assert m.transformer.wte.weight is m.lm_head.weight
    opt = get_optimizer(
        "Aurora",
        dict(
            weight_decay=0.008,
            mu=0.95,
            nesterov=True,
            pp_iterations=2,
            pp_beta=0.5,
            headwise_qk_aurora=True,
            sinkhorn_emb=True,
            sinkhorn_gamma=0.0221,
        ),
        lr=0.01,
        model=m,
    )
    x = torch.randint(0, 256, (2, 16), device=device)
    y = torch.randint(0, 256, (2, 16), device=device)
    _, loss = m(x, y)
    loss = loss["total"] if isinstance(loss, dict) else loss
    loss.backward()
    opt.step()

    wte_state = opt.state[m.transformer.wte.weight]
    assert list(wte_state.keys()) == ["sinkhorn_momentum_buffer"]
    probe_lines = describe_update_paths(m, opt)
    assert any("path=sinkhorn" in line for line in probe_lines)

    # Checkpoint / resume round-trip preserves Sinkhorn + headwise state
    sd = opt.state_dict()
    m2 = GPT(_tiny_v2_config()).to(device)
    m2.load_state_dict(m.state_dict())
    opt2 = get_optimizer(
        "Aurora",
        dict(
            weight_decay=0.008,
            mu=0.95,
            nesterov=True,
            pp_iterations=2,
            pp_beta=0.5,
            headwise_qk_aurora=True,
            sinkhorn_emb=True,
            sinkhorn_gamma=0.0221,
        ),
        lr=0.01,
        model=m2,
    )
    opt2.load_state_dict(sd)
    assert opt2._headwise_meta[m2.transformer.h[0].attn.q_proj.weight] == ("q", 8, 16)
    assert opt2._headwise_meta[m2.transformer.h[0].attn.kv_proj.weight] == ("kv", 2, 16)
    assert "sinkhorn_momentum_buffer" in opt2.state[m2.transformer.wte.weight]
    # Step after resume must succeed and remain finite
    _, loss2 = m2(x, y)
    loss2 = loss2["total"] if isinstance(loss2, dict) else loss2
    loss2.backward()
    opt2.step()
    for name, p in m2.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param after resume step: {name}"


def test_aurora_rejects_unknown_kwargs():
    p = torch.nn.Parameter(torch.randn(8, 8))
    with pytest.raises(TypeError, match="unknown keyword"):
        Aurora(lr=0.01, aurora_params=[p], nonexistent_flag=123)


def test_mixed_hf_streaming_loader_determinism_and_stats(monkeypatch):
    from data_loaders import HFStreamingDataLoader, MixedHFStreamingDataLoader

    class _FakeTokenizer:
        eos_token_id = 0
        def encode(self, text):
            return [1 + (ord(c) % 200) for c in text]

    class _FakeDataset:
        def __init__(self, docs):
            self._docs = list(docs)
            self._epoch = 0
        def set_epoch(self, ep):
            self._epoch = ep
        def skip(self, n):
            return _FakeDataset(self._docs[n:])
        def __iter__(self):
            return iter(self._docs)

    datasets_by_name = {
        "ds_a": [{"text": f"alpha document number {i} " * 4} for i in range(10)],
        "ds_b": [{"text": f"beta math code {i} " * 4} for i in range(6)],
    }

    def _fake_build(self):
        return _FakeDataset(datasets_by_name[self.config.dataset_name])

    monkeypatch.setattr(HFStreamingDataLoader, "_build_dataset", _fake_build)

    specs = [
        {"name": "src_a", "dataset_name": "ds_a", "weight": 0.6, "skip_samples": 0},
        {"name": "src_b", "dataset_name": "ds_b", "weight": 0.4, "skip_samples": 0},
    ]
    tok = _FakeTokenizer()
    loader1 = MixedHFStreamingDataLoader(
        specs, tok, batch_size=2, seq_length=16, process_rank=0, num_processes=1,
        seed=1337, prefetch_batches=2, device="cpu",
    )
    x1, y1 = loader1.next_batch()
    state = loader1.state_dict()
    x2_ref, y2_ref = loader1.next_batch()
    x3_ref, y3_ref = loader1.next_batch()
    # Run enough batches to wrap at least one source into epoch >= 1
    for _ in range(60):
        loader1.next_batch()
    stats_str = loader1.format_source_stats()
    assert "src_a(" in stats_str and "src_b(" in stats_str
    st = loader1.state_dict()["stats"]
    assert st["src_a"]["unique_tokens"] > 0 and st["src_b"]["unique_tokens"] > 0
    assert (st["src_a"]["repeated_tokens"] + st["src_b"]["repeated_tokens"]) > 0
    loader1.close()

    # Exact resume from state after batch 1
    loader2 = MixedHFStreamingDataLoader(
        specs, tok, batch_size=2, seq_length=16, process_rank=0, num_processes=1,
        seed=1337, prefetch_batches=2, device="cpu",
    )
    loader2.load_state_dict(state)
    x2_res, y2_res = loader2.next_batch()
    x3_res, y3_res = loader2.next_batch()
    loader2.close()
    assert torch.equal(x2_ref, x2_res) and torch.equal(y2_ref, y2_res)
    assert torch.equal(x3_ref, x3_res) and torch.equal(y3_ref, y3_res)


def test_mixed_hf_streaming_loader_lazy_prefetch_and_safe_resume(monkeypatch):
    """Regression test: __init__ must not start prefetch before load_state_dict,
    and load_state_dict while a slow generator is active must never raise
    'generator already executing'."""
    import time
    from data_loaders import HFStreamingDataLoader, MixedHFStreamingDataLoader

    class _FakeTokenizer:
        eos_token_id = 0
        def encode(self, text):
            return [1 + (ord(c) % 200) for c in text]

    class _SlowGenDataset:
        def __init__(self, docs):
            self._docs = list(docs)
        def set_epoch(self, ep):
            pass
        def skip(self, n):
            return _SlowGenDataset(self._docs[n:])
        def __iter__(self):
            for d in self._docs:
                time.sleep(0.05)
                yield d

    docs = [{"text": f"doc {i} " * 8} for i in range(40)]
    monkeypatch.setattr(HFStreamingDataLoader, "_build_dataset", lambda self: _SlowGenDataset(docs))

    specs = [{"name": "src_a", "dataset_name": "ds_a", "weight": 1.0, "skip_samples": 0}]
    tok = _FakeTokenizer()
    loader = MixedHFStreamingDataLoader(
        specs, tok, batch_size=2, seq_length=16, process_rank=0, num_processes=1,
        seed=1337, prefetch_batches=2, device="cpu",
    )
    # Before first next_batch(), prefetch thread must not be running yet (safe for --resume)
    assert loader._prefetch_thread is None
    x1, y1 = loader.next_batch()
    state = loader.state_dict()
    x2_ref, y2_ref = loader.next_batch()
    # Now prefetch thread is actively iterating the slow generator; load_state_dict must serialize cleanly
    loader.load_state_dict(state)
    x2_res, y2_res = loader.next_batch()
    loader.close()
    assert torch.equal(x2_ref, x2_res) and torch.equal(y2_ref, y2_res)


def test_cached_hf_val_loader_uint32_for_large_vocab(tmp_path):
    """CachedHFValidationLoader must store token IDs > 65535 as uint32 (v2)
    without uint16 wrap-around, and automatically rebuild stale uint16 caches."""
    import numpy as np
    from data_loaders import CachedHFValidationLoader, DataShard, HFDatasetConfig

    class _LargeVocabTokenizer:
        vocab_size = 151669
        eos_token_id = 151643

        def encode(self, text):
            # Mix low and high (> 65535) token IDs
            return [100, 70000, 120000, 151640, 42, 99999]

    class _FakeValDataset:
        def __init__(self, n=10):
            self._docs = [{"text": f"sample text {i}"} for i in range(n)]

        def take(self, n):
            return self._docs[:n]

        def __iter__(self):
            return iter(self._docs)

    cfg = HFDatasetConfig(
        dataset_name="fake/ds",
        dataset_config="default",
        split="train",
        take_samples=10,
        cache_dir=str(tmp_path),
    )
    tok = _LargeVocabTokenizer()
    loader = CachedHFValidationLoader(
        cfg, tok, batch_size=2, seq_length=8, process_rank=0, num_processes=1,
        tokenizer_backend="huggingface", tokenizer_name="Qwen/Qwen3-1.7B",
        device="cpu", base_dataset=_FakeValDataset(10),
    )
    assert loader._tokens.dtype == np.uint32
    assert int(loader._tokens.max()) == 151643
    x, y = loader.next_batch()
    assert int(x.max().item()) > 65535 and int(y.max().item()) > 65535

    # Reload from disk preserves uint32 values
    loader_reload = CachedHFValidationLoader(
        cfg, tok, batch_size=2, seq_length=8, process_rank=0, num_processes=1,
        tokenizer_backend="huggingface", tokenizer_name="Qwen/Qwen3-1.7B",
        device="cpu", base_dataset=_FakeValDataset(10),
    )
    assert loader_reload._tokens.dtype == np.uint32
    assert np.array_equal(loader._tokens, loader_reload._tokens)

    # Simulate a stale v1 uint16 cache on disk; loader must auto-rebuild to uint32
    stale_header = np.zeros(256, dtype=np.int32)
    stale_header[0] = DataShard.MAGIC_NUMBER
    stale_header[1] = DataShard.VERSION
    stale_header[2] = len(loader._tokens)
    with open(loader.cache_path, "wb") as f:
        f.write(stale_header.tobytes())
        f.write(loader._tokens.astype(np.uint16).tobytes())

    loader_rebuilt = CachedHFValidationLoader(
        cfg, tok, batch_size=2, seq_length=8, process_rank=0, num_processes=1,
        tokenizer_backend="huggingface", tokenizer_name="Qwen/Qwen3-1.7B",
        device="cpu", base_dataset=_FakeValDataset(10),
    )
    assert loader_rebuilt._tokens.dtype == np.uint32
    assert int(loader_rebuilt._tokens.max()) == 151643


def test_mixed_hf_streaming_loader_token_weighted_and_v1_cursor_compat(monkeypatch):
    """MixedHFStreamingDataLoader must balance emitted tokens (not document counts)
    when sources have wildly different document lengths, and resume cleanly from
    legacy v1 cursors lacking 'token_emitted'."""
    from data_loaders import HFStreamingDataLoader, MixedHFStreamingDataLoader

    class _LenTokenizer:
        eos_token_id = 0

        def encode(self, text):
            return [1] * len(text)

    class _FakeDataset:
        def __init__(self, docs):
            self._docs = list(docs)

        def set_epoch(self, ep):
            pass

        def skip(self, n):
            return _FakeDataset(self._docs[n:])

        def __iter__(self):
            return iter(self._docs)

    # Short-doc source (weight 0.80, 10-char docs) vs long-doc source (weight 0.20, 200-char docs)
    short_docs = [{"text": "a" * 9} for _ in range(500)]   # 10 tokens/doc incl eos
    long_docs = [{"text": "b" * 199} for _ in range(500)]  # 200 tokens/doc incl eos

    def _fake_build(self):
        return _FakeDataset(short_docs if self.config.dataset_name == "ds_short" else long_docs)

    monkeypatch.setattr(HFStreamingDataLoader, "_build_dataset", _fake_build)
    specs = [
        {"name": "short", "dataset_name": "ds_short", "weight": 0.80, "skip_samples": 0},
        {"name": "long", "dataset_name": "ds_long", "weight": 0.20, "skip_samples": 0},
    ]
    tok = _LenTokenizer()
    loader = MixedHFStreamingDataLoader(
        specs, tok, batch_size=2, seq_length=64, process_rank=0, num_processes=1,
        seed=42, prefetch_batches=0, device="cpu",
    )
    for _ in range(150):
        loader.next_batch()
    st = loader.state_dict()["stats"]
    short_toks = st["short"]["total_tokens"]
    long_toks = st["long"]["total_tokens"]
    long_share = long_toks / (short_toks + long_toks)
    # Document-weighted sampling would give long ~83% of tokens; token-weighted must stay near 20%
    assert 0.16 <= long_share <= 0.24, f"Expected ~0.20 token share for long source, got {long_share:.3f}"

    # Backward-compatible resume from legacy v1 cursor (no 'token_emitted' key)
    legacy_state = loader.state_dict()
    legacy_state.pop("token_emitted", None)
    loader2 = MixedHFStreamingDataLoader(
        specs, tok, batch_size=2, seq_length=64, process_rank=0, num_processes=1,
        seed=42, prefetch_batches=0, device="cpu",
    )
    loader2.load_state_dict(legacy_state)
    assert loader2._token_emitted == [0, 0]
    x_next, y_next = loader2.next_batch()
    assert x_next.shape == (2, 64) and y_next.shape == (2, 64)
    loader.close()
    loader2.close()


