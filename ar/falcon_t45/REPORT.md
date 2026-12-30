# T45 M1 — Falcon next-latent writes in BlaGPT v2: implementation report

Date: 2026-12-30. Branch: `falcon/blagpt-v2-t45`. Base: `1923dec181b8d59383b31facbc61c7791d844e79`.
Paper: Zhang et al., *Fast Weight Attention for Continual Learning*, arXiv:2608.27763v1.
Official repository (`yifanzhang-pro/fast-weight-attention`, head `ace3b0e`): it has no model code
(`model/README.md` is a stub). This implementation follows the paper equations only.

No GPU run, no pod change, no merge, no change to T40.

## Files

| File | Change |
|---|---|
| `bla_gpt/falcon.py` | New. `falcon_scan` (chunk-parallel kernel) and `FalconAttention`. |
| `bla_gpt/bla_gpt.py` | 4 config fields, 4 attention names, gate init after the global init. |
| `bla_gpt/kv_cache.py` | `falcon_states` for cached generation. |
| `tests/test_t45_falcon.py` | New targeted tests. |
| `ar/falcon_t45/make_configs.py` | New. Writes the five arm configs. |

`fastcore` (`attention="regular"`) is unchanged: base and branch give identical losses, weights and
greedy tokens after 4 Aurora steps (51 tensors, small model, CPU).

## Arms

| `attention` | Write key x_t | Write rule |
|---|---|---|
| `regular` (fastcore) | — | SDPA, unchanged |
| `delta_unshifted` | k_t | regression (Eq. 3.3) |
| `falcon1` | k_{t-1} | regression (Eq. 3.3, 3.6) |
| `inner_unshifted` | k_t | inner product (Eq. 4.7, scalar gain) |
| `falcon1a` | k_{t-1} | inner product (Eq. 4.7, 4.8) |

Shared by all four: `eta = beta / (||x||^2 + lambda + 1e-6)`, `gamma = 1 - eta*lambda`,
`lambda = lam_bar * ||x||^2` (App. C.1), read after write `o_t = S_t^T q_t`, QK RMSNorm,
no write and no decay at position 0, `S_0 = 0`.

The two unshifted arms are controls for the shift. They do not claim to reproduce any historical
DeltaNet implementation.

## Kernel

Each chunk has local log decay sums in fp32. All decay factors are exponentials of non-positive
numbers. The inner-product arms use a decay-masked product. The regression arms solve one
unit-lower-triangular system per chunk for the residual writes (all chunks in one batched call).
Only the `d x d` state goes from chunk to chunk, in a loop of `ceil(T/128)` steps per layer (32 at
T=4096). There is no token loop. The kernel runs with autocast off.

## Choices that PLAN.md did not fix (PM must accept or change these before M2)

1. **No short convolution.** The paper's language models use short convolutions on the attention
   projections (Sec. 5.1). PLAN.md does not list them and forbids extra architecture changes.
   Risk: a shifted write gives previous-token information that a convolution also gives. The
   shifted-minus-unshifted gap can thus be larger here than in a model with convolutions.
2. **No RoPE in the recurrent arms.** The paper equations use plain q and k. `fastcore` keeps RoPE.
3. **Gates.** `beta = 2*sigmoid(.)` and `lam_bar = sigmoid(.)` come from one linear layer on the
   layer input, one pair per KV head. The weight starts at zero. `beta` starts at 1. The memory
   horizon starts log-spaced from 16 to 4096 tokens over the 4 KV heads. `lambda` is not detached.
   This adds 295,056 parameters (18 x 8 x 2049).
4. **State per KV head.** GQA 16/4 gives 4 states of 128 x 128 per layer; 4 query heads read each.
5. **QK RMSNorm** is the Fast Core module, with its learned scale.
6. **Activation checkpoint** of the kernel is on in training (`falcon_checkpoint=True`). It does not
   change the loss or the gradients (tested).
7. **Optimizer.** `gate_proj.weight` is a 2D matrix, so Aurora updates it (wd 0.008). The bias uses
   the AdamW backup with zero weight decay.

## Data path: conflict to resolve

PLAN.md names `slm_1b`. The T44 runner, which gives the baseline setup, uses the 10B shard
directory. `make_configs.py` keeps the T44 runner path. At the T44 speed (447k tok/s), 45 minutes
is about 1.2B tokens, so a 1B set does not last one arm. Confirm the path on VAST before launch;
`--slm-data-dir` overrides it.

## Memory (estimate, not a GPU measurement)

Bytes that autograd keeps for one full-width attention layer on CPU, scaled to 18 layers and
device batch 8 at T=4096:

| Case | Eager, T=1024 | Inductor, T=256 |
|---|---|---|
| regular | 30.2 GiB | 64.2 GiB |
| falcon1, no checkpoint | 79.5 GiB | 74.9 GiB |
| falcon1, checkpoint | 27.6 GiB | 53.0 GiB |
| falcon1a, no checkpoint | not measured | 65.4 GiB |
| falcon1a, checkpoint | not measured | 53.0 GiB |

The inductor column has fixed per-layer costs that the linear scale multiplies, so compare rows
only inside one column. With the checkpoint, a recurrent layer keeps less than the SDPA layer.
The T44 `fastcore` peak was 88 GiB. The 60-step probe must measure the real peak for each arm.
If an arm does not fit, reduce `--chunk-size` or the device batch for all recurrent arms together.
The chunk size does not change the result.

## Tests and commands

Run from the worktree root (CPU; CUDA is not necessary):

```sh
OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE python3 -m pytest -q -p no:cacheprovider tests/test_t45_falcon.py
OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE python3 -m pytest -q -p no:cacheprovider tests/test_t40_blagpt_v2.py tests/test_kv_cache.py
ruff check --select F821 bla_gpt/falcon.py tests/test_t45_falcon.py ar/falcon_t45/make_configs.py
```

The tests cover: parity with a token-by-token fp64 recurrence (chunk sizes 1, 4, 13, 32), a
2048-token fp32 run with strong decay, the finite-difference gradient of each local objective,
shifted pairing, the index-only difference between arms, the position-0 boundary, split streams,
left padding, causality (kernel and model), `gradcheck`, gradients for every parameter, bf16
autocast with `torch.compile(aot_eager, fullgraph=True)`, checkpoint/resume with head-wise Aurora
and Sinkhorn, cached decoding, greedy generation and the benchmark configs on the trainer's path.

The first run of the new tests, before the code, failed 82 of 82. The checkpoint test failed 4 of 4
before the checkpoint code. Seven deliberate kernel errors (shift off, write at position 0, decayed
state in the residual, no history decay, non-causal read, lost boundary state, additive write in
the regression arm) each made tests fail.

A separate CPU check used the trainer's wrapping order: `torch.compile` (inductor), DDP (gloo,
1 rank, `find_unused_parameters=False`), bf16 autocast, `no_sync` accumulation and Aurora. For all
four recurrent arms, the losses differ from the eager model by at most 4.4e-4 over 6 micro-steps.

## M2 commands (not run)

```sh
# repository root on the pod
python3 ar/falcon_t45/make_configs.py /nvme/t45_configs/probe --steps 60
cd bla_gpt
torchrun --standalone --nproc_per_node=8 train_flex.py --model_name best_1b --config /nvme/t45_configs/probe/falcon1.json
# 45-minute runs: num_iterations from the measured steady step time of each arm
python3 ../ar/falcon_t45/make_configs.py /nvme/t45_configs/run \
  --arm-steps fastcore=N1 delta_unshifted=N2 falcon1=N3 inner_unshifted=N4 falcon1a=N5
```

Confirmation pairs: add `--seed 2027`. Log parsing and early stop on NaN: reuse
`phase2_runner.py` from the T44 task folder.

## PM convolution and cache completion, 2026-12-30

The paper specifies short convolutions. The final implementation applies a depthwise causal kernel of size 4 plus SiLU to Q, K and V after projection and before QK RMSNorm. This follows the existing KDA implementation convention. The paper does not specify these hyperparameters. All four arms use them identically.

Generation keeps a per-row three-token raw-projection history for each Q/K/V convolution. Padding is excluded from this history. The batch loop runs only for cached generation. Training checkpoints the convolutions and scan together to avoid storing their intermediates.

The initial gate horizon was chosen before results: beta=1 and log-spaced horizons 16 to 4096 across the four KV heads. The paper does not publish these values. RoPE is disabled for the recurrent arms. Convolution plus gates add 571,536 parameters (about 0.05%); every recurrent arm has the same count.

Final PM test gate: `OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE python3 -m pytest -q -p no:cacheprovider tests/test_t45_falcon.py tests/test_exclusive_self_attention.py` => 93 passed. `ruff check --select F821 bla_gpt/falcon.py tests/test_t45_falcon.py` => passed. The numerical, finite-difference, long-sequence, cache and generation tests cover the convolution changes.

## Limitations

- Nothing ran on CUDA. The step time, MFU, peak VRAM and logit norm are unknown. `train_flex.py`
  asserts CUDA, so the trainer itself did not run; its model, optimizer and config calls did.
- The pod's PyTorch version must support `torch.linalg.solve_triangular` and non-reentrant
  checkpoint under `torch.compile`. Local version: 2.13.0.
- The first compile can be slow: the 32-chunk loop unrolls in each of 18 layers.
- The T44 MFU formula (6N per token) does not count the recurrence work.
- Cached generation supports left padding only, and stops at `block_size` like `fastcore`.
- The split-QKV AttnRes and cross-attention inputs are not supported; Fast Core does not use them.
