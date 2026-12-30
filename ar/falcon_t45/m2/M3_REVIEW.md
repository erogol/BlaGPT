# T45 M3 independent review

Date: 2026-12-30. Source commit: `7ff0d6a7`.

## Verdict: VERIFIED

The numbers and the decision are correct: keep `fastcore`, `do not adopt` all four recurrent arms, and `no signal` for both shift pairs.
I found no defect that invalidates the comparison.
Finding 1 is a small report error. It does not block the verdict.

Paths: `R/` = `/root/.keche/files/falcon_t45/m2/results/`. `W/` = `/opt/worktrees/blagpt-falcon-t45/`.
`REPORT` = `M2_REPORT.md` in the T45 task folder.

## Findings (ranked)

### 1. Minor: the report gives a wrong cause for "+4 Aurora tensors per layer"
- REPORT, "Limits", item 3, puts all +4 under the conv weights.
- The model has three conv weights per layer (`W/bla_gpt/falcon.py`, `FalconAttention.set_layers`).
- The fourth tensor is `gate_proj.weight`. It is 2D and has a zero initial value.
- `W/bla_gpt/optimizers/__init__.py` (aurora branch) sends each tensor with `ndim >= 2` to Aurora.
- `W/ar/falcon_t45/REPORT.md:63` says that Aurora updates `gate_proj.weight` with wd 0.008. REPORT omits this.
- Correction: "+4 per layer: three conv weights and `gate_proj.weight`".

### 2. Limit of interpretation: the gap to fastcore belongs to the full recurrent package
- The package includes the recurrence, the conv, Aurora on conv and gate weights, the gate initial values, and no RoPE.
- `W/bla_gpt/optimizers/aurora.py` (`step`) views each conv weight as `(C, 4)` with `p.data.view(p.size(0), -1)`.
- `R/runs/run/*.log`, `[depth_mup]` line: `non_hidden_2d` is 90 for fastcore and 162 for each recurrent arm.
- The run does not isolate the effect of each part. The shift pairs stay matched.

### 3. Limit: one seed
- `R/decision.json`: each `gain_s2027` is null. The fixed rule calls for no confirmation run.
- "no signal" means "below 0.0048". It does not prove that the shift has no effect.

### 4. Open: the inner-product arms are slower than the regression arms
- Step time: 3742/3793 ms against 3008/3028 ms (`R/runs/summary.json`). The cause is unknown.
- Each shift pair has similar speed, so the pair contrast stays valid.
- The inner-product arms also lose at equal step 625, so speed alone does not explain their loss.

## Independent recomputation
Script: `m2/m3_recompute.py`. Source: `R/runs/run/*_s1337.log`, last `val_loss` line of each log.

| Arm | Steps | Atlantic-CC | FineWeb | Mean BPB | fastcore minus arm |
|---|---|---|---|---|---|
| fastcore | 1134 | 1.1121 | 1.1066 | 1.10935 | - |
| delta_unshifted | 890 | 1.1807 | 1.1644 | 1.17255 | -0.06320 |
| falcon1 | 885 | 1.1798 | 1.1637 | 1.17175 | -0.06240 |
| inner_unshifted | 720 | 1.2651 | 1.2071 | 1.23610 | -0.12675 |
| falcon1a | 711 | 1.2591 | 1.2092 | 1.23415 | -0.12480 |

| Shift pair (control minus shifted) | Gain | Against 0.0048 |
|---|---|---|
| delta_unshifted - falcon1 | +0.00080 | below |
| inner_unshifted - falcon1a | +0.00195 | below |

- The values agree with REPORT and `R/decision.json`.
- The interpolated values at 44.44 min and the step-625 values also agree.
- Step time, tok/s, MFU, memory, logit norm, NaN/Inf and OOM agree with `R/runs/summary.json`.
- The validation lines in `R/trainer_logs/` agree with the stdout logs. The trainer logs hold each line two times.
- `sha256sum -c SHA256SUMS` in `R/` reported no failure.

## Comparison checks
- **Configs:** the five run configs differ only in `attention`, `num_iterations` and `run_name` (`R/configs/run/`).
- **Data:** the logs show the same SLM folder, keep ratio and validation caches. The logs do not record training batch hashes.
- **Initial state:** the four recurrent arms have the same step-0 BPB (15.4401 / 13.6608) and step-1 loss (40.6875).
- **Shift controls:** `falcon_scan` changes only the write key. Both forms skip the write at position 0.
- **Kernel:** `m2/m3_parity.py` compares it with a plain token loop in fp64. Maximum error: 5.3e-15, four variants, chunks 1/7/128.
  This check does not cover padding or cached state.
- **Tests:** `tests/test_t45_falcon.py` gave 88 passed on the server CPU.
- **Optimizer:** all five logs show head-wise Q/K Aurora on 18 `q_proj` and 18 `kv_proj` tensors.
- **Time:** `W/bla_gpt/train_flex.py` (`train`) excludes validation and the first 10 steps from `train_time`.
  Pure time is 44.44 to 44.94 min. The difference favors the recurrent arms.
- **Stability:** all five runs reached the target step. `nonfinite` is 0 and `oom` is false.

## Not checked
- GPU behavior, the VAST copy, the S3 upload and the pod deletion.
- The paper text. I checked the code against the equations in `PLAN.md`.
