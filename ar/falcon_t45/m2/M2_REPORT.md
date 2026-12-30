# T45 M2 report: Falcon next-latent writes in BlaGPT v2

Date: 2026-12-30. Mission ee6eae3f4e3a (the follow-up of e7c8501e623c).

## Verdict

- **Keep `fastcore`.** All four recurrent arms get the result `do not adopt`.
- **Shift (Falcon write):** `no signal` in both pairs. The gains are smaller than the seed spread of 0.0024.
- The recurrent arms are also worse at the same number of tokens. Thus, speed is not the only cause.
- The fixed rule calls for **no seed-2027 run**. All values below are from seed 1337 only.

## Setup

| Item | Value |
|---|---|
| Model | BlaGPT v2 Fast Core, 18 layers, d=2048, GQA 16/4, context 4096, about 1.2B parameters |
| Data | `slm_10b` pre-scored shards, keep ratio 1.0, batch 256 x 4096 tokens, device batch 8 |
| Optimizer | Aurora lr 0.01, wd 0.008, warmup 50, constant lr, z-loss 1e-4, grad clip 1.0 |
| Hardware | one pod, 8x H200, `erogol-blagpt-falcon-t45` |
| Source | `falcon/blagpt-v2-t45`, commit `7ff0d6a7a14a640222d846c2da3715e54a98e1a9` |
| Target time | 45 minutes of training for each arm; the 60-step probe set the step count |
| Primary metric | mean of Atlantic-CC BPB and FineWeb BPB at the end (lower is better) |

The `delta_unshifted` and `inner_unshifted` arms are controls for the shift.
They do not reproduce a historical DeltaNet implementation.

## Primary results (seed 1337)

| Arm | Steps | Train min | Atlantic-CC BPB | FineWeb BPB | Mean BPB | Against fastcore |
|---|---|---|---|---|---|---|
| fastcore | 1134 | 44.44 | 1.1121 | 1.1066 | 1.10935 | - |
| delta_unshifted | 890 | 44.62 | 1.1807 | 1.1644 | 1.17255 | 0.06320 worse |
| falcon1 | 885 | 44.66 | 1.1798 | 1.1637 | 1.17175 | 0.06240 worse |
| inner_unshifted | 720 | 44.91 | 1.2651 | 1.2071 | 1.23610 | 0.12675 worse |
| falcon1a | 711 | 44.94 | 1.2591 | 1.2092 | 1.23415 | 0.12480 worse |

## Speed, memory and stability (45-minute runs)

| Arm | Step ms | tok/s | Active MFU % | Peak alloc MiB | Peak used MiB | Max logit norm | NaN/Inf | OOM |
|---|---|---|---|---|---|---|---|---|
| fastcore | 2351 | 446k | 40.4 | 90127 | 95720 | 14.10 | 0 | no |
| delta_unshifted | 3008 | 349k | 31.6 | 83720 | 89488 | 9.82 | 0 | no |
| falcon1 | 3028 | 346k | 31.4 | 83719 | 89382 | 10.05 | 0 | no |
| inner_unshifted | 3742 | 280k | 25.4 | 83720 | 92328 | 6.69 | 0 | no |
| falcon1a | 3793 | 276k | 25.1 | 83720 | 92348 | 6.73 | 0 | no |

The MFU formula does not count the work of the recurrence.

## Fixed decision rule

Signal = a difference of at least 0.0048 mean BPB at equal wall time.

| Shift pair | Gain seed 1337 | Verdict |
|---|---|---|
| falcon1 against delta_unshifted | +0.00080 | no signal |
| falcon1a against inner_unshifted | +0.00195 | no signal |

A positive gain is good for the shift.
The pod runner and `finalize.py` give the same decision independently.

## Secondary views (not for the decision)

| Arm | Mean BPB at 44.44 min (interpolated) | Mean BPB at step 625 (0.66B tokens) |
|---|---|---|
| fastcore | 1.10935 | 1.18195 |
| delta_unshifted | 1.17301 | 1.23140 |
| falcon1 | 1.17223 | 1.23250 |
| inner_unshifted | 1.23782 | 1.25805 |
| falcon1a | 1.23605 | 1.25455 |

- At step 125, `delta_unshifted` (1.7087) and `falcon1` (1.7133) are better than `fastcore` (1.7688).
- From step 250, `fastcore` is better than all recurrent arms.
- At step 625 the shift gain is -0.0011 (falcon1) and +0.0035 (falcon1a). Both are below 0.0048.

## Limits of this result

1. One seed. The result says nothing about seed spread inside this task.
2. The test measures pretraining BPB at context 4096 for 45 minutes. It does not test continual learning or long context.
3. **Conv and gate weights use Aurora.** The 3D depthwise conv weights go to Aurora as a `C x 4` matrix. The 2D `gate_proj.weight` also goes to Aurora with weight decay 0.008.
   - The log count `non_hidden_2d` is 90 for `fastcore` and 162 for the recurrent arms (+4 per layer: three conv weights and `gate_proj.weight`).
   - The plan did not fix this choice. It is the same in all four recurrent arms.
   - Thus, the shift pairs stay matched. The effect on the gap to `fastcore` is unknown.
4. The short convolution gives the unshifted arms some previous-token input. This can make the shift gap smaller (not tested).
5. The recurrent arms have no RoPE. The gate horizons (16 to 4096 tokens) are our choice, not from the paper.
6. **Open question:** the inner-product arms do less math, but each step is 24% to 25% slower than in the regression arms. The cause is unknown.
7. `fastcore` got 0.2 to 0.5 minutes less training than the other arms. This helps the recurrent arms and does not change the verdict.
8. `bla_gpt/falcon.py` has a first `forward` definition in `FalconAttention` that the second one replaces. It has no effect.

## Run history

- Pod tests (torch 2.8): 92 passed and 1 failed because `.git` was absent. After the fix, the 2 selected config tests passed.
- The first `fastcore` probe failed for the same cause. The second probe is the valid one.
- The five 45-minute runs ran from 16:20 to 20:21 CET without a failure or a restart.

## Archive

| Place | Content |
|---|---|
| `/root/.keche/files/falcon_t45/m2/results/` | logs, trainer logs, configs, summary, tables, decision, runner, source bundle, `SHA256SUMS` |
| VAST `/data/tts/erogol/blagpt-atlantic-1b/t45/` | runs, configs, trainer logs, this report, tables, decision, source bundle |

The runs saved no checkpoints.
The copy check found 0 hash differences for the pod files, the VAST files and the source files.
The mission deleted only the pod `erogol-blagpt-falcon-t45` after this check. `m2/STATE.md` records the result.

## Open item

**S3 upload is not done.** The server and the pod have no AWS credentials. `m2/upload_s3.py` uploads `m2/archive` from a session with access.

The independent M3 review verified the code, raw logs and arithmetic. The PM applied its one report correction. The branch contains the benchmark evidence and README entry. T45 is complete. Nothing is merged to main.
