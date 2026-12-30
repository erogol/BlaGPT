"""T46: Falcon-1 memory in selected layers of the Fast Core model."""
import sys
import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bla_gpt"))

import model_registers  # noqa: F401,E402
from bla_gpt import GPT, GPTConfig, get_attention  # noqa: E402
from falcon import FalconAttention  # noqa: E402

HYBRIDS = {"hybrid3": [3, 9, 15], "hybrid6": [1, 4, 7, 10, 13, 16]}


def _tiny(attention="regular", **overrides) -> GPTConfig:
    kw = dict(
        n_layer=18, n_embd=64, n_head=8, n_kv_head=2, vocab_size=97, block_size=64,
        bias=False, attention=attention, activation="primer", mlp_expand=2,
        norm_layer="rmsnorm", rmsnorm_before_qk=True, pos_encoding="rotary",
        rope_theta=1_000_000, tie_embed_weights=True, zero_init_proj_layers=False,
        use_value_residual=True, use_unet_skips=True, unet_skip_init=0.25,
        use_depth_mup=True, depth_mup_alpha=1.0, depth_mup_scale_lr=False,
        z_loss_weight=1e-4, falcon_chunk_size=8,
    )
    kw.update(overrides)
    return GPTConfig(**kw)


def _model(seed=1337, **overrides) -> GPT:
    torch.manual_seed(seed)
    return GPT(_tiny(**overrides))


def _tokens(B=2, T=21, seed=3):
    return torch.randint(0, 97, (B, T), generator=torch.Generator().manual_seed(seed))


def _total(loss):
    return loss["total"] if isinstance(loss, dict) else loss


def test_default_is_bit_identical_to_t45_fastcore():
    default = GPTConfig()
    assert default.falcon_layers == []
    assert default.falcon_layer_variant == "falcon1"
    baseline = _model()
    hybrid_off = _model(falcon_layers=[], falcon_layer_variant="falcon1")
    assert baseline.get_num_params() == hybrid_off.get_num_params()
    assert dict(baseline.named_parameters()).keys() == dict(hybrid_off.named_parameters()).keys()
    for (name, a), b in zip(baseline.named_parameters(), hybrid_off.parameters()):
        assert torch.equal(a, b), name
    idx = _tokens()
    with torch.no_grad():
        a, _ = baseline(idx, targets=idx)
        b, _ = hybrid_off(idx, targets=idx)
    assert torch.equal(a, b)


@pytest.mark.parametrize("arm,layers", HYBRIDS.items())
def test_exact_layer_types_and_parameter_delta(arm, layers):
    model = _model(falcon_layers=layers)
    assert [i for i, b in enumerate(model.transformer.h) if type(b.attn) is FalconAttention] == layers
    assert all(type(b.attn).__name__ == "Attention" for i, b in enumerate(model.transformer.h) if i not in layers)
    baseline = _model()
    pure = _model(attention="falcon1")
    per_layer = (pure.get_num_params() - baseline.get_num_params()) // 18
    assert model.get_num_params() == baseline.get_num_params() + per_layer * len(layers)
    for depth in layers:
        assert type(get_attention(model.config, depth)) is FalconAttention
    for depth in set(range(18)) - set(layers):
        assert type(get_attention(model.config, depth)).__name__ == "Attention"


def test_pure_t45_falcon_behavior_is_unchanged():
    model = _model(attention="falcon1")
    assert all(type(b.attn) is FalconAttention for b in model.transformer.h)
    assert all(b.attn.shift and b.attn.regression for b in model.transformer.h)


@pytest.mark.parametrize("bad", [-1, 18, 100, 1.5, True])
def test_invalid_layer_index_rejected_at_config_time(bad):
    with pytest.raises(ValueError, match="falcon_layers"):
        GPTConfig(falcon_layers=[bad])


def test_duplicate_layer_rejected_at_config_time():
    with pytest.raises(ValueError, match="falcon_layers"):
        GPTConfig(falcon_layers=[3, 3])


def test_unknown_variant_rejected_at_config_time():
    with pytest.raises(ValueError, match="falcon_layer_variant"):
        GPTConfig(falcon_layers=[3], falcon_layer_variant="unknown")


@pytest.mark.parametrize("layers", HYBRIDS.values())
def test_forward_backward_finite(layers):
    model = _model(falcon_layers=layers)
    idx = _tokens(T=19)
    logits, loss = model(idx, targets=(idx + 1) % 97)
    assert torch.isfinite(logits).all()
    _total(loss).backward()
    assert torch.isfinite(_total(loss))
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name


def test_cached_generation_equals_full_forward_for_hybrid():
    model = _model(falcon_layers=HYBRIDS["hybrid3"]).eval()
    idx = _tokens(T=19)
    with torch.no_grad():
        full, _ = model(idx[:1], targets=idx[:1])
        cache, parts, start = model.create_kv_cache(batch_size=1), [], 0
        for size in (5, 1, 1, 9, 1, 2):
            step = idx[:1, start:start + size].contiguous()
            logits, _, cache = model(step, targets=step, kv_cache=cache, use_cache=True)
            parts.append(logits)
            start += size
    torch.testing.assert_close(torch.cat(parts, dim=1), full, rtol=1e-4, atol=1e-5)
    assert set(cache.falcon_states) == set(HYBRIDS["hybrid3"])


def test_generate_cached_matches_uncached_for_hybrid():
    model = _model(falcon_layers=HYBRIDS["hybrid6"]).eval()
    idx = _tokens(B=1, T=9, seed=4)
    cached = model.generate(idx, 6, temperature=0.0, use_cache=True)
    uncached = model.generate(idx, 6, temperature=0.0, use_cache=False)
    assert torch.equal(cached, uncached)


def _script(path):
    spec = importlib.util.spec_from_file_location("t46_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    if path.name == "t46_runner.py":
        config_path = path.parent.parent / "make_configs.py"
        configs = _script(config_path)
        previous = sys.modules.get("make_configs")
        sys.modules["make_configs"] = configs
        try:
            spec.loader.exec_module(module)
        finally:
            if previous is None:
                sys.modules.pop("make_configs")
            else:
                sys.modules["make_configs"] = previous
    else:
        spec.loader.exec_module(module)
    return module


def test_fixed_benchmark_configs(tmp_path):
    make_configs = _script(ROOT / "ar" / "falcon_t46" / "make_configs.py")
    make_configs.main([str(tmp_path), "--steps", "60", "--seed", "2027"])
    import json
    arms = {p.stem: json.loads(p.read_text()) for p in tmp_path.glob("*.json")}
    assert sorted(arms) == sorted(HYBRIDS | {"fastcore": []})
    for arm, layers in HYBRIDS.items():
        assert arms[arm]["falcon_layers"] == layers
        assert arms[arm]["falcon_layer_variant"] == "falcon1"
        different = {key for key in set(arms[arm]) | set(arms["fastcore"])
                     if arms[arm].get(key) != arms["fastcore"].get(key)}
        assert different == {"falcon_layers", "run_name"}
    common = arms["fastcore"]
    assert common["falcon_layers"] == []
    assert common["attention"] == "regular"
    assert (common["n_layer"], common["n_embd"], common["n_head"], common["n_kv_head"]) == (18, 2048, 16, 4)
    assert (common["batch_size"], common["sequence_length"], common["device_batch_size"]) == (256, 4096, 8)
    assert (common["seed"], common["learning_rate"], common["warmup_iters"]) == (2027, 0.01, 50)
    assert (common["slm_keep_ratio"], common["num_iterations"], common["val_loss_every"]) == (1.0, 60, 125)
    assert common["optimizer_args"]["weight_decay"] == 0.008
    assert common["optimizer_args"]["headwise_qk_aurora"] and common["optimizer_args"]["sinkhorn_emb"]


def _decision_record(mean, ok=True, oom=False):
    return {"ok": ok, "final_mean_bpb": mean, "oom": oom, "nonfinite": 0}


def test_decision_confirms_only_the_better_candidate():
    runner = _script(ROOT / "ar" / "falcon_t46" / "m2" / "t46_runner.py")
    summary = {"run": {
        "fastcore": _decision_record(1.10000),
        "hybrid3": _decision_record(1.09000),
        "hybrid6": _decision_record(1.08000),
    }}
    decision = runner.decide(summary)
    assert decision["confirm_arms"] == ["fastcore", "hybrid6"]
    assert decision["best_candidate"] == "hybrid6"
    assert all(item["candidate"] for item in decision["versus_fastcore"].values())
    summary["run"]["hybrid6"]["final_mean_bpb"] = 1.12000
    decision = runner.decide(summary)
    assert decision["confirm_arms"] == ["fastcore", "hybrid3"]
    summary["run"]["hybrid3"]["final_mean_bpb"] = 1.09900
    assert runner.decide(summary)["confirm_arms"] == []


def test_confirmation_needs_any_positive_gain():
    finalize = _script(ROOT / "ar" / "falcon_t46" / "m2" / "finalize.py")
    run = {"fastcore": _decision_record(1.10000), "hybrid3": _decision_record(1.09000),
           "hybrid6": _decision_record(1.20000)}
    confirm = {"fastcore": _decision_record(1.10000), "hybrid3": _decision_record(1.09999)}
    decision = finalize.decide(run, confirm)
    assert decision["versus_fastcore"]["hybrid3"]["verdict"] == "candidate worth adopting"
    confirm["hybrid3"]["final_mean_bpb"] = 1.10000
    assert finalize.decide(run, confirm)["versus_fastcore"]["hybrid3"]["verdict"] == "unconfirmed"
    run["hybrid3"]["final_mean_bpb"] = 1.09999
    assert finalize.decide(run, {})["versus_fastcore"]["hybrid3"]["verdict"] == "no signal; do not adopt"
