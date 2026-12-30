"""T45: Falcon next-latent memory writes (arXiv:2608.27763v1) in BlaGPT v2.

The reference below is a deliberately slow token-by-token loop that follows
Eq. (3.3), Eq. (3.4) and Eq. (4.8) of the paper. It exists only in tests.
"""
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bla_gpt"))

import model_registers  # noqa: F401,E402
from bla_gpt import GPT, GPTConfig, get_attention  # noqa: E402
from optimizers import get_optimizer  # noqa: E402

VARIANTS = ["delta_unshifted", "falcon1", "inner_unshifted", "falcon1a"]
SHIFTED = {"delta_unshifted": False, "falcon1": True, "inner_unshifted": False, "falcon1a": True}
REGRESSION = {"delta_unshifted": True, "falcon1": True, "inner_unshifted": False, "falcon1a": False}
EPS = 1e-6
EPS_GAMMA = 1e-4


def _falcon():
    import falcon

    return falcon


def _scan(variant, q, k, v, beta, lam_bar, chunk_size=4, **kwargs):
    return _falcon().falcon_scan(
        q, k, v, beta, lam_bar, shift=SHIFTED[variant], regression=REGRESSION[variant],
        chunk_size=chunk_size, **kwargs,
    )


def _inputs(B=2, H=2, G=3, T=13, d=5, dv=4, seed=0, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=dtype)

    q = rand(B, H * G, T, d)
    k = rand(B, H, T, d)
    v = rand(B, H, T, dv)
    beta = 2 * torch.sigmoid(rand(B, H, T))
    lam_bar = torch.sigmoid(rand(B, H, T) - 2)
    return q, k, v, beta, lam_bar


def _reference(variant, q, k, v, beta, lam_bar, state0=None):
    """Token-by-token recurrence, read after write, no write/decay at position 0."""
    B, H, T, d = k.shape
    dv = v.shape[-1]
    G = q.shape[1] // H
    out = torch.zeros(B, H * G, T, dv, dtype=torch.float64)
    final = torch.zeros(B, H, d, dv, dtype=torch.float64)
    q, k, v, beta, lam_bar = (t.double() for t in (q, k, v, beta, lam_bar))
    for b in range(B):
        for h in range(H):
            S = torch.zeros(d, dv, dtype=torch.float64) if state0 is None else state0[b, h].double()
            for t in range(T):
                if t > 0:
                    x = k[b, h, t - 1] if SHIFTED[variant] else k[b, h, t]
                    energy = x @ x
                    lam = lam_bar[b, h, t] * energy
                    eta = beta[b, h, t] / (energy + lam + EPS)
                    gamma = 1 - torch.clamp(eta * lam, max=1 - EPS_GAMMA)
                    target = v[b, h, t] - S.T @ x if REGRESSION[variant] else v[b, h, t]
                    S = gamma * S + eta * torch.outer(x, target)
                for g in range(G):
                    out[b, h * G + g, t] = S.T @ q[b, h * G + g, t]
            final[b, h] = S
    return out, final


def _tiny(attention="falcon1", **overrides) -> GPTConfig:
    kw = dict(
        n_layer=4, n_embd=64, n_head=8, n_kv_head=2, vocab_size=97, block_size=64, bias=False,
        attention=attention, activation="primer", mlp_expand=2, norm_layer="rmsnorm",
        rmsnorm_before_qk=True, pos_encoding="rotary", rope_theta=1_000_000,
        tie_embed_weights=True, zero_init_proj_layers=False, use_value_residual=True,
        use_unet_skips=True, unet_skip_init=0.25, use_depth_mup=True, depth_mup_alpha=1.0,
        depth_mup_scale_lr=False, z_loss_weight=1e-4,
    )
    if attention != "regular":
        kw["falcon_chunk_size"] = 8
    kw.update(overrides)
    return GPTConfig(**kw)


def _model(attention="falcon1", seed=1337, **overrides) -> GPT:
    torch.manual_seed(seed)
    return GPT(_tiny(attention, **overrides))


def _tokens(B=2, T=21, seed=3):
    return torch.randint(0, 97, (B, T), generator=torch.Generator().manual_seed(seed))


def _total(loss):
    return loss["total"] if isinstance(loss, dict) else loss


# --- equations -------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("chunk_size", [1, 4, 13, 32])
def test_chunk_parallel_equals_recurrent(variant, chunk_size):
    q, k, v, beta, lam_bar = _inputs()
    out, (state, _, _) = _scan(variant, q, k, v, beta, lam_bar, chunk_size=chunk_size)
    ref_out, ref_state = _reference(variant, q, k, v, beta, lam_bar)
    torch.testing.assert_close(out, ref_out, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(state, ref_state, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("variant", VARIANTS)
def test_long_sequence_float32_matches_float64_recurrence(variant):
    q, k, v, beta, lam_bar = _inputs(B=1, H=1, G=1, T=2048, d=8, dv=8, seed=5)
    beta[:, :, 100:400] = 1.99  # strong decay: global decay products underflow float32
    lam_bar[:, :, 100:400] = 0.999
    ref_out, _ = _reference(variant, q, k, v, beta, lam_bar)
    out, _ = _scan(variant, q.float(), k.float(), v.float(), beta.float(), lam_bar.float(), chunk_size=128)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    scale = ref_out.abs().max().item()
    assert (out.double() - ref_out).abs().max().item() < 1e-4 * scale


@pytest.mark.parametrize("variant", VARIANTS)
def test_one_step_is_gradient_descent_on_local_objective(variant):
    """S_1 = S_0 - eta * grad(loss)(S_0), with grad from central finite differences."""
    torch.manual_seed(7)
    d, dv = 4, 3
    S0 = torch.randn(d, dv, dtype=torch.float64)
    k = torch.randn(1, 1, 2, d, dtype=torch.float64)
    v = torch.randn(1, 1, 2, dv, dtype=torch.float64)
    q = torch.randn(1, 1, 2, d, dtype=torch.float64)
    beta = torch.full((1, 1, 2), 0.7, dtype=torch.float64)
    lam_bar = torch.full((1, 1, 2), 0.2, dtype=torch.float64)
    x = k[0, 0, 0] if SHIFTED[variant] else k[0, 0, 1]
    y = v[0, 0, 1]
    energy = (x @ x).item()
    lam = 0.2 * energy
    eta = 0.7 / (energy + lam + EPS)

    def loss(S):
        fit = 0.5 * (S.T @ x - y).pow(2).sum() if REGRESSION[variant] else -(S.T @ x) @ y
        return (fit + 0.5 * lam * S.pow(2).sum()).item()

    h = 1e-6
    grad = torch.zeros_like(S0)
    for i in range(d):
        for j in range(dv):
            step = torch.zeros_like(S0)
            step[i, j] = h
            grad[i, j] = (loss(S0 + step) - loss(S0 - step)) / (2 * h)
    state = (S0[None, None], torch.zeros(1, 1, d, dtype=torch.float64), torch.zeros(1, dtype=torch.bool))
    _, (S1, _, _) = _scan(variant, q, k, v, beta, lam_bar, state=state)
    torch.testing.assert_close(S1[0, 0], S0 - eta * grad, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("shifted,variant", [(True, "falcon1"), (True, "falcon1a"),
                                             (False, "delta_unshifted"), (False, "inner_unshifted")])
def test_shifted_pairing(shifted, variant):
    """Orthonormal keys: the previous key (shifted) or the same key (unshifted) recalls v_t."""
    T, d = 6, 8
    k = torch.eye(d, dtype=torch.float64)[:T][None, None]
    v = torch.randn(1, 1, T, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    q = torch.zeros(1, 1, T, d, dtype=torch.float64)
    t = 3
    q[0, 0, t] = k[0, 0, t - 1] if shifted else k[0, 0, t]
    beta = torch.ones(1, 1, T, dtype=torch.float64)
    lam_bar = torch.zeros(1, 1, T, dtype=torch.float64)
    out, _ = _scan(variant, q, k, v, beta, lam_bar)
    torch.testing.assert_close(out[0, 0, t], v[0, 0, t] / (1 + EPS))


@pytest.mark.parametrize("shifted,unshifted", [("falcon1", "delta_unshifted"), ("falcon1a", "inner_unshifted")])
def test_arms_differ_only_in_write_index(shifted, unshifted):
    q, k, v, beta, lam_bar = _inputs()
    k_previous = torch.cat([torch.zeros_like(k[:, :, :1]), k[:, :, :-1]], dim=2)
    a, _ = _scan(shifted, q, k, v, beta, lam_bar)
    b, _ = _scan(unshifted, q, k_previous, v, beta, lam_bar)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    c, _ = _scan(unshifted, q, k, v, beta, lam_bar)
    assert not torch.allclose(a, c)


@pytest.mark.parametrize("variant", VARIANTS)
def test_position_zero_has_no_write_and_no_decay(variant):
    q, k, v, beta, lam_bar = _inputs()
    fresh, _ = _scan(variant, q, k, v, beta, lam_bar)
    assert fresh[:, :, 0].abs().max() == 0

    changed = v.clone()
    changed[:, :, 0] += 100
    again, _ = _scan(variant, q, k, changed, beta, lam_bar)
    torch.testing.assert_close(again, fresh, rtol=0, atol=0)

    B, H, _, d = k.shape
    S0 = torch.randn(B, H, d, v.shape[-1], dtype=torch.float64)
    state = (S0, torch.zeros(B, H, d, dtype=torch.float64), torch.zeros(B, dtype=torch.bool))
    _, (S1, _, seen) = _scan(variant, q[:, :, :1], k[:, :, :1], v[:, :, :1], beta[:, :, :1], lam_bar[:, :, :1],
                             state=state)
    torch.testing.assert_close(S1, S0, rtol=0, atol=0)
    assert seen.all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_split_stream_equals_one_pass(variant):
    q, k, v, beta, lam_bar = _inputs(T=17)
    full, (full_state, _, _) = _scan(variant, q, k, v, beta, lam_bar)
    state, parts = None, []
    for start, end in [(0, 1), (1, 2), (2, 9), (9, 17)]:
        out, state = _scan(variant, q[:, :, start:end], k[:, :, start:end], v[:, :, start:end],
                           beta[:, :, start:end], lam_bar[:, :, start:end], state=state)
        parts.append(out)
    torch.testing.assert_close(torch.cat(parts, dim=2), full, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(state[0], full_state, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("variant", VARIANTS)
def test_padding_neither_writes_nor_decays(variant):
    """Left padding and a hole: real tokens give the same result as the packed stream."""
    q, k, v, beta, lam_bar = _inputs(B=1, T=9)
    real = torch.ones(1, 12, dtype=torch.bool)
    real[0, [0, 1, 7]] = False

    def spread(t):
        full = torch.randn(*t.shape[:2], 12, *t.shape[3:], dtype=t.dtype).abs()
        full[:, :, real[0]] = t
        return full

    packed, (packed_state, _, _) = _scan(variant, q, k, v, beta, lam_bar)
    padded, (padded_state, _, _) = _scan(variant, spread(q), spread(k), spread(v), spread(beta),
                                         spread(lam_bar), real=real)
    torch.testing.assert_close(padded[:, :, real[0]], packed, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(padded_state, packed_state, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("variant", VARIANTS)
def test_kernel_causality(variant):
    q, k, v, beta, lam_bar = _inputs()
    base, _ = _scan(variant, q, k, v, beta, lam_bar)
    for tensor in (q, k, v, beta, lam_bar):
        tensor[:, :, 7:] = tensor[:, :, 7:] * 0.5 + 0.1
    changed, _ = _scan(variant, q, k, v, beta, lam_bar)
    torch.testing.assert_close(changed[:, :, :7], base[:, :, :7], rtol=1e-12, atol=1e-12)
    assert not torch.allclose(changed[:, :, 7:], base[:, :, 7:])


@pytest.mark.parametrize("variant", VARIANTS)
def test_kernel_gradients(variant):
    q, k, v, beta, lam_bar = _inputs(B=1, H=1, G=2, T=7, d=3, dv=2)

    def run(q_, k_, v_, beta_, lam_):
        out, state = _scan(variant, q_, k_, v_, beta_, lam_, chunk_size=3)
        return out, state[0]

    leaves = tuple(t.requires_grad_(True) for t in (q, k, v, beta, lam_bar))
    assert torch.autograd.gradcheck(run, leaves, eps=1e-6, atol=1e-5, rtol=1e-4)


# --- model -----------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_layer_is_recurrent_and_keeps_fast_core_names(variant):
    model = _model(variant)
    FalconAttention = _falcon().FalconAttention
    assert all(type(b.attn) is FalconAttention for b in model.transformer.h)
    attn = model.transformer.h[0].attn
    assert isinstance(get_attention(_tiny(variant)), FalconAttention)
    assert attn.q_proj.weight.shape == (64, 64)
    assert attn.kv_proj.weight.shape == (32, 64)
    assert attn.gate_proj.weight.abs().max() == 0
    horizon = 1 + 1 / torch.sigmoid(attn.gate_proj.bias[2:])
    torch.testing.assert_close(horizon, torch.tensor([16.0, 4096.0]), rtol=1e-3, atol=0)
    assert attn.gate_proj.bias[:2].abs().max() == 0
    for name in ("q_conv", "k_conv", "v_conv"):
        conv = getattr(attn, name)
        assert isinstance(conv, torch.nn.Conv1d)
        assert conv.kernel_size == (4,)
        assert conv.groups == conv.in_channels == conv.out_channels
        assert conv.padding == (3,)


def test_short_convolutions_are_causal():
    model = _model("falcon1a").eval()
    idx = _tokens()
    other = idx.clone()
    other[:, 11:] = (other[:, 11:] + 1) % 97
    with torch.no_grad():
        a, _ = model(idx, targets=idx)
        b, _ = model(other, targets=other)
    torch.testing.assert_close(a[:, :11], b[:, :11], rtol=0, atol=1e-6)
    assert not torch.allclose(a[:, 11:], b[:, 11:])


def test_arms_share_init_and_fastcore_has_no_falcon_parts():
    states = [_model(v).state_dict() for v in VARIANTS]
    for other in states[1:]:
        assert states[0].keys() == other.keys()
        for name, value in states[0].items():
            assert torch.equal(value, other[name]), name
    fastcore = _model("regular")
    assert not any("gate_proj" in n for n, _ in fastcore.named_parameters())
    assert not any(type(b.attn).__name__ == "FalconAttention" for b in fastcore.transformer.h)


def test_unsupported_attention_options_are_rejected():
    for bad in (dict(rmsnorm_before_qk=False), dict(falcon_chunk_size=0),
                dict(falcon_horizon_min=1.5), dict(rove=True)):
        with pytest.raises(ValueError):
            _model("falcon1", **bad)


def test_meta_device_construction():
    with torch.device("meta"):
        model = GPT(_tiny("falcon1"))
    assert model.get_num_params() > 0


@pytest.mark.parametrize("variant", VARIANTS)
def test_model_causality(variant):
    model = _model(variant).eval()
    idx = _tokens()
    other = idx.clone()
    other[:, 11:] = (other[:, 11:] + 1) % 97
    with torch.no_grad():
        a, _ = model(idx, targets=idx)
        b, _ = model(other, targets=other)
    torch.testing.assert_close(a[:, :11], b[:, :11], rtol=0, atol=1e-6)
    assert not torch.allclose(a[:, 11:], b[:, 11:])


@pytest.mark.parametrize("variant", VARIANTS)
def test_model_gradients_reach_every_parameter(variant):
    model = _model(variant)
    idx = _tokens()
    _, loss = model(idx, targets=(idx + 1) % 97)
    _total(loss).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        if "gate_proj" in name:
            assert p.grad.abs().max() > 0, name


@pytest.mark.parametrize("variant", VARIANTS)
def test_bf16_autocast_and_compiled_graph(variant):
    model = _model(variant)
    idx = _tokens()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        plain = _total(model(idx, targets=idx)[1])
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = _total(compiled(idx, targets=idx)[1])
    loss.backward()
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, plain, rtol=1e-3, atol=1e-3)


def _kept_bytes(model, idx):
    """Bytes that autograd keeps for backward (parameters excluded)."""
    params = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen, keep = {}, []

    def pack(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in params:
            seen[storage.data_ptr()] = storage.nbytes()
            keep.append(t)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = _total(model(idx, targets=(idx + 1) % 97)[1])
    loss.backward()
    return sum(seen.values()), loss.item()


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpointed_kernel_is_exact_and_keeps_less(variant):
    plain = _model(variant, falcon_checkpoint=False)
    saving = _model(variant)
    assert saving.config.falcon_checkpoint
    idx = _tokens(T=48)
    plain_bytes, plain_loss = _kept_bytes(plain, idx)
    saving_bytes, saving_loss = _kept_bytes(saving, idx)
    assert saving_loss == plain_loss
    for (name, a), b in zip(plain.named_parameters(), saving.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0, msg=name)
    assert saving_bytes < 0.7 * plain_bytes


def _optimizer(model):
    args = dict(weight_decay=0.008, mu=0.95, nesterov=True, pp_iterations=2, pp_beta=0.5,
                headwise_qk_aurora=True, sinkhorn_emb=True, sinkhorn_gamma=0.0221)
    return get_optimizer("Aurora", args, 0.01, model)


def _train_step(model, opt, seed):
    idx = _tokens(seed=seed)
    opt.zero_grad(set_to_none=True)
    _, loss = model(idx, targets=(idx + 1) % 97)
    _total(loss).backward()
    opt.step()
    return _total(loss).item()


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoint_resume_is_exact(variant, tmp_path):
    model = _model(variant)
    opt = _optimizer(model)
    for seed in (1, 2):
        _train_step(model, opt, seed)
    path = tmp_path / "state.pt"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, path)
    resumed = _model(variant, seed=99)
    resumed_opt = _optimizer(resumed)
    saved = torch.load(path, weights_only=False)
    resumed.load_state_dict(saved["model"])
    resumed_opt.load_state_dict(saved["optimizer"])
    assert _train_step(model, opt, 3) == _train_step(resumed, resumed_opt, 3)
    for (name, a), b in zip(model.named_parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("variant", VARIANTS)
def test_cached_decode_equals_full_forward(variant):
    model = _model(variant).eval()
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

    mask = torch.tensor([[True, True, False, True, True, False, True, False, True, True]])
    masked = idx[:1, :10]
    packed = masked[:, mask[0]]
    full_packed, _ = model(packed, targets=packed)
    cache = model.create_kv_cache(batch_size=1)
    state, _, _ = model(masked, targets=masked, kv_cache=cache, use_cache=True, attention_mask=mask)
    history = cache.falcon_states[0][3]
    assert all(count.item() == 3 for _, count in history)
    torch.testing.assert_close(state[:, mask[0]], full_packed, rtol=1e-4, atol=1e-5)
    cache.reset()
    with torch.no_grad():
        again, _, _ = model(idx[:1, :5], targets=idx[:1, :5].contiguous(), kv_cache=cache, use_cache=True)
    torch.testing.assert_close(again, parts[0], rtol=0, atol=0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_generate_cached_uncached_and_left_padded(variant):
    model = _model(variant).eval()
    long, short = _tokens(B=1, T=9, seed=4), _tokens(B=1, T=5, seed=8)
    cached = model.generate(long, 6, temperature=0.0, use_cache=True)
    uncached = model.generate(long, 6, temperature=0.0, use_cache=False)
    assert torch.equal(cached, uncached)

    batch = torch.cat([long, torch.cat([torch.zeros(1, 4, dtype=torch.long), short], 1)])
    mask = torch.ones_like(batch, dtype=torch.bool)
    mask[1, :4] = False
    out = model.generate(batch, 6, temperature=0.0, attention_mask=mask)
    assert torch.equal(out[:1], cached)
    assert torch.equal(out[1:, 4:], model.generate(short, 6, temperature=0.0))


# --- benchmark configs -----------------------------------------------------


def test_benchmark_configs(tmp_path):
    sys.path.insert(0, str(ROOT / "ar" / "falcon_t45"))
    import make_configs

    make_configs.main([str(tmp_path), "--steps", "60", "--seed", "2027"])
    arms = {p.stem: json.loads(p.read_text()) for p in tmp_path.glob("*.json")}
    assert sorted(arms) == sorted(["fastcore"] + VARIANTS)
    assert arms["fastcore"]["attention"] == "regular"
    for name in VARIANTS:
        assert arms[name]["attention"] == name
        different = {key for key in set(arms[name]) | set(arms["fastcore"])
                     if arms[name].get(key) != arms["fastcore"].get(key)}
        assert different == {"attention", "run_name"}
    common = arms["fastcore"]
    assert (common["n_layer"], common["n_embd"], common["n_head"], common["n_kv_head"]) == (18, 2048, 16, 4)
    assert (common["batch_size"], common["sequence_length"], common["device_batch_size"]) == (256, 4096, 8)
    assert (common["seed"], common["learning_rate"], common["warmup_iters"]) == (2027, 0.01, 50)
    assert (common["slm_keep_ratio"], common["num_iterations"], common["val_loss_every"]) == (1.0, 60, 125)
    assert common["optimizer_args"]["weight_decay"] == 0.008
    assert common["optimizer_args"]["headwise_qk_aurora"] and common["optimizer_args"]["sinkhorn_emb"]
    assert math.isclose(common["z_loss_weight"], 1e-4) and common["grad_clip"] == 1.0


def test_benchmark_configs_build_full_model(tmp_path):
    """train_flex.py path: get_model("best_1b"), load_json, then the 18-layer model (meta device)."""
    from utils import get_model

    sys.path.insert(0, str(ROOT / "ar" / "falcon_t45"))
    import make_configs

    make_configs.main([str(tmp_path), "--steps", "60"])
    params = {}
    for arm in ["fastcore"] + VARIANTS:
        config, model_cls = get_model("best_1b")
        config.load_json(str(tmp_path / f"{arm}.json"))
        with torch.device("meta"):
            model = model_cls(config)
        assert len(model.transformer.h) == 18
        kinds = {type(b.attn).__name__ for b in model.transformer.h}
        assert kinds == ({"Attention"} if arm == "fastcore" else {"FalconAttention"})
        params[arm] = model.get_num_params()
    gates = 18 * (2 * 4) * (2048 + 1)
    convs = 18 * (4 * (2048 + 512 + 512) + 2048 + 512 + 512)
    assert {params[v] - params["fastcore"] for v in VARIANTS} == {gates + convs}
