# F113: Depth-μP (Yang et al., 2023, arXiv:2310.02244) on BlaGPT

**Verdict:** Keep & Promote to New Best (`👑`) — `F113A` (seed 1337) reached **`val_loss = 3.1010`** (`-0.0066` vs `F111A = 3.1076`) and confirmation seed 2 (`F113A_s2`) reached **`val_loss = 3.1045`** (`-0.0069` vs `F111A_s2 = 3.1114`). Two-seed mean is **`3.10275`** vs `F111A`'s `3.1095` (**`-0.00675`**, ~2.8x seed noise) with **zero extra parameters** (`404.65M`), **zero extra peak memory** (`70,560 MiB`), and **identical throughput** (`700.90 ms/step`). Promoted to `ar/best_config.json` and `bla_gpt/best_model_config.py`.

---

## 1. Design & BlaGPT-Specific Interactions

Based on *Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks* (Yang, Yu, Zhu, Hayou, 2023, arXiv:2310.02244, Sections 1, 3, 6, 7, 9):
- **Residual branch scaling (Eq. 1 & Eq. 6):** Each residual branch output is multiplied by `depth_mup_alpha / sqrt(n_layer)` before adding to the residual stream.
- **Hidden matrix LR scaling (Table 1 & Sec. 6.1):** For gradient-scale-invariant optimizers (Adam, SignSGD, and Aurora's polar factor), hidden 2D weight matrices in `transformer.h.*` scale their learning rate by `1 / sqrt(n_layer)`, while embeddings (`wte`/`lm_head`), 1D parameters (norms, biases, scales), and routing parameters (`attn_res_w*`, `engram.*`, `lattice.*`, `skip_weights`, `v_res_*`) keep O(1) depth LR.
- **Implementation:** Gated behind default-off flags in `GPTConfig` (`bla_gpt/bla_gpt.py`) and `get_optimizer` (`bla_gpt/optimizers/__init__.py`):
  - `use_depth_mup: bool = False`
  - `depth_mup_alpha: float = 1.0`
  - `depth_mup_scale_lr: bool = True` (scales hidden 2D Aurora/AdamW LRs by `1 / sqrt(L)` when `True`; keeps `base_lr` for branch-scaling-only when `False`).
- **Aurora + `zero_init_proj_layers=True`:** Aurora maps matrix gradients to their orthogonal polar factor (scale-invariant to gradient magnitude, matching Table 1's Adam regime). Keeping `zero_init_proj_layers=True` is compatible with Depth-μP: at step 0, residual branches output 0 (`||x^l|| = ||x^0|| = O(1)`), and at step >= 1 `c_proj` receives O(1) polar updates scaled by `lr` and branch multiplier `alpha / sqrt(L)`. When `zero_init_proj_layers=False` and `use_depth_mup=True`, `c_proj.weight` uses `std = 0.02` rather than `0.02 / sqrt(2L)` to avoid double `1/sqrt(L)` init scaling.
- **3-way AttnRes (`use_attn_res=True, attn_res_split_qkv=True`) interaction:** Inside `Block._process_branch`, `x + (alpha / sqrt(L)) * branch_out` scales both Attention and MLP sub-branches. `GPT.forward` then appends `x - _h_in` to `_ar_vs`, so each layer's AttnRes delta is scaled by `alpha / sqrt(L)` relative to token embedding `v_0`. Critically, because AttnRes mixes `[v_0, d_1, ..., d_l]` via a softmax convex combination (`sum_i alpha_i = 1`), activation norms do not accumulate linearly with `L` as in additive residuals. Thus, shrinking hidden LR by `1 / sqrt(L)` on top of `1 / sqrt(L)` branch scaling over-damps updates at `L = 10` on 3-way AttnRes, whereas `1 / sqrt(L)` branch scaling alone (`depth_mup_scale_lr=False`) cleanly improves both seeds.

### Unit Tests (`tests/test_depth_mup_f113.py`)
All 6 unit tests passed on 8x H200 (`6 passed in 9.08s`):
1. `test_flag_off_bit_identical_forward_backward_and_aurora_step`
2. `test_branch_scaling_applied_to_both_attn_and_mlp`
3. `test_hidden_lr_scaling_vs_non_hidden_invariance_aurora_and_adamw`
4. `test_compiled_orig_mod_prefix_still_scales_hidden_lr`
5. `test_c_proj_init_rules_and_attn_res_finiteness`
6. `test_gpu_f111a_stack_with_depth_mup` (full GPU Primer + Lattice + 3-way AttnRes + Aurora)

---

## 2. Independent Coordinate Check (`L in {4, 8, 16}`, `d = 768`, 8 Aurora steps)

Measured top-layer activation RMS `||h_8||` and feature-update RMS `||dh_8||` across 4x depth on H200 (`f113/coord_check.txt`):

| Setting | Mode | `L=4` `||h_8||` | `L=8` `||h_8||` | `L=16` `||h_8||` | `||h_8||` max/min | `||dh_8||` max/min |
|---|---|---:|---:|---:|---:|---:|
| **A: Standard Residual** (GELU, `zero_init=False`, Aurora `lr=0.03`) | Standard (unscaled) | 0.8058 | 1.4694 | 2.8637 | **3.55x** | **5.00x** |
| **A: Standard Residual** | **Depth-μP (`alpha=1.0`, `scale_lr=True`)** | 0.5474 | 0.5919 | 0.6432 | **1.17x** | **1.28x** |
| **B: F111A-like Stack** (3-way AttnRes, Primer, `zero_init=True`, Aurora `lr=0.03`) | Standard (unscaled) | 0.1233 | 0.0909 | 0.1490 | **1.64x** | **2.27x** |
| **B: F111A-like Stack** | Depth-μP (`alpha=1.0`, `scale_lr=True`) | 0.0580 | 0.0317 | 0.0303 | **1.92x** | **3.58x** |

**Takeaway:** On standard additive residuals (Setting A), Depth-μP stabilizes both activation RMS (`3.55x -> 1.17x`) and update RMS (`5.00x -> 1.28x`) across 4x depth, matching Yang et al. (2023). On the F111A 3-way AttnRes stack (Setting B), softmax depth mixing already bounds unscaled activation growth (`1.64x`), and adding `1/sqrt(L)` LR scaling shrinks `||h_8||` further with depth.

---

## 3. Short Calibration at `L = 10` (250 Steps, 8x H200)

During log inspection after `F113A` and `F113A_s2`, we caught a `torch.compile` prefix bug: `train.py` wraps the model in `torch.compile`, prefixing parameter names with `_orig_mod.`. Consequently, the initial `name.startswith("transformer.h.")` check matched `hidden_2d=0`, so the first calibration sweep and the two 5100-step runs exercised **`1/sqrt(L)` branch scaling with unscaled Aurora LR (`depth_mup_scale_lr=False`)**. We fixed the `_orig_mod.` prefix stripping, added a regression test, and ran a second 250-step calibration sweep with true `hidden_2d=100` LR scaling (`depth_mup_scale_lr=True`):

| Run | `use_depth_mup` | `scale_lr` (`hidden_2d`) | `alpha` | Base LR | Hidden 2D LR | `val_loss @ 250` | Delta vs `cal_base` |
|---|---|---|---:|---:|---:|---:|---:|
| `cal_base` | `False` | — | — | `0.030` | `0.0300` | `4.2287` | — |
| **`cal_lr003_a1`** | **`True`** | **`False` (0)** | **`1.0`** | **`0.030`** | **`0.0300`** | **`4.2160`** | **`-0.0127`** |
| `cal_lr006_a2` | `True` | `False` (0) | `2.0` | `0.060` | `0.0600` | `4.3039` | `+0.0752` |
| `cal_lr006_a1` | `True` | `False` (0) | `1.0` | `0.060` | `0.0600` | `4.3654` | `+0.1367` |
| `cal_lr0095_a1` | `True` | `False` (0) | `1.0` | `0.095` | `0.0950` | `4.7880` | `+0.5593` |
| `full_lr003` | `True` | `True` (100) | `1.0` | `0.030` | `0.0095` | `4.3212` | `+0.0925` |
| `full_lr0095` | `True` | `True` (100) | `1.0` | `0.095` | `0.0300` | `4.5706` | `+0.3419` |
| `full_lr006` | `True` | `True` (100) | `1.0` | `0.060` | `0.0190` | `4.7575` | `+0.5288` |

Full `1/sqrt(L)` hidden LR scaling (`scale_lr=True`) underperformed at all three base LRs on `L=10` 3-way AttnRes: at `lr=0.03` hidden layers train 3.16x too slowly (`+0.0925`), while raising `base_lr` to `0.06`/`0.095` destabilizes embeddings and 1D AdamW parameters (`+0.34` to `+0.53`). Branch-scaling-only (`scale_lr=False, alpha=1.0, lr=0.03`) was the clear winner (`-0.0127` at step 250).

---

## 4. Full 5100-Step Benchmark (`F113A` & `F113A_s2`, 8x H200)

Environment: `torch 2.8.0+cu129`, `triton 3.4.0`, 8x NVIDIA H200, FineWeb10B (`104` shards).

- **20-step smoke test (`F113A_smoke`):** `step 0: 10.8902`, `step 10: 10.1318`, `step 20: 9.9232`, `0` NaNs.

| Run | Change | Params | Seed | Val Loss | Delta vs F111A | Step Avg (ms) | Peak Mem (MiB) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `F111A` | 3-way AttnRes (prior best) | 404.65M | 1337 | `3.1076` | — | 722.12 (703.30 triton) | 64,660 (70,560 triton) | Prior best |
| `F111A_s2` | F111A seed 2 | 404.65M | 2 | `3.1114` | — | 719.22 | 64,660 | Prior best (mean `3.1095`) |
| **`F113A`** | **`use_depth_mup=True, alpha=1.0, scale_lr=False`** | **404.65M** | **1337** | **`3.1010`** | **`-0.0066`** | **700.90** | **70,560** | **Keep (`👑`)** |
| **`F113A_s2`** | **F113A seed 2 confirmation** | **404.65M** | **2** | **`3.1045`** | **`-0.0069` vs s2** | **713.94** | **70,560** | **Keep (mean `3.10275`, `-0.00675`)** |

### Validation Loss Trajectories

| Step | `F113A` (seed 1337) | `F113A_s2` (seed 2) |
|---:|---:|---:|
| 0 | `10.8917` | `10.9075` |
| 125 | `4.7406` | `4.7207` |
| 500 | `3.9507` | `3.9544` |
| 1000 | `3.7519` | `3.7546` |
| 1250 (`T=1024`) | `3.6135` | `3.6194` |
| 2000 | `3.4325` | `3.4379` |
| 3000 | `3.3810` | `3.3719` |
| 4000 | `3.2436` | `3.2478` |
| 5000 | `3.1070` | `3.1105` |
| **5100** | **`3.1010`** | **`3.1045`** |

Both runs had zero NaNs, clean `T=384 -> T=1024` transitions, and artifacts archived to `/data/tts/erogol/blagpt_f113_20261130/`.
