# T46 report: Falcon-1 hybrid layers in BlaGPT v2

Date: 2026-12-31. Mission: `b214001f61db`.

> **PM correction (2026-12-31): verdict withdrawn. Do not adopt.** `fastcore` trained only 37.14 min because the probe step time included warm-up. The full-time T45 `fastcore` (same config and seed, 1.10935) beats `hybrid3` by 0.0119 and `hybrid6` by 0.0151. See `PM_VERDICT.md`.

## Verdict (mission, withdrawn)

**`hybrid3` is a candidate worth adopting.** It uses Falcon-1 at layers 3, 9 and 15.

- Seed 1337: mean BPB 1.11125 against 1.12425 for `fastcore`. Gain: 0.01300.
- Seed 2027: mean BPB 1.10995 against 1.12510 for `fastcore`. Gain: 0.01515.
- Both runs had no NaN/Inf and no OOM. The fixed decision rule selects `hybrid3`.
- `hybrid6` gained 0.00980 on seed 1337. It passed the first gate, but the rule selected only the better hybrid for confirmation.
- This is a two-seed benchmark result. The PM must decide whether to make it the default.

**Important limit:** `fastcore` received less pure training time than the hybrids. At its actual end time, both hybrids were worse on seed 1337. The main result therefore does not show a consistent win at equal tokens or at the shorter time.

## Setup

| Item | Value |
|---|---|
| Model | BlaGPT v2 Fast Core, 18 layers, d=2048, GQA 16/4, context 4096 |
| Falcon layers | `hybrid3`: 3, 9, 15; `hybrid6`: 1, 4, 7, 10, 13, 16 |
| Data | `slm_10b`, keep ratio 1.0, batch 256 x 4096 tokens, device batch 8 |
| Optimizer | Aurora, lr 0.01, weight decay 0.008, warmup 50 |
| Hardware | One pod, 8x H200, `erogol-blagpt-falcon-t46` |
| Benchmark source | Bundle at commit `220af2a31c9fcddcd979e488166060aa2148d2d5` |
| Target | 45 minutes of pure training for each arm; 60-step probes set the target steps |
| Primary metric | Final mean of Atlantic-CC BPB and FineWeb BPB; lower is better |

The Falcon-1 implementation and optimizer treatment are unchanged from T45. The other layers use softmax attention with RoPE.

## Primary results, seed 1337

A negative gap is better than `fastcore`.

| Arm | Steps | Pure train min | Atlantic-CC BPB | FineWeb BPB | Mean BPB | Gap to fastcore |
|---|---|---|---|---|---|---|
| fastcore | 950 | 37.14 | 1.1238 | 1.1247 | 1.12425 | - |
| hybrid3 | 1096 | 44.61 | 1.1139 | 1.1086 | 1.11125 | -0.01300 |
| hybrid6 | 1049 | 44.62 | 1.1154 | 1.1135 | 1.11445 | -0.00980 |

## Confirmation, seed 2027

The rule required only `fastcore` and the better candidate, `hybrid3`.

| Arm | Steps | Pure train min | Atlantic-CC BPB | FineWeb BPB | Mean BPB | Gap to fastcore |
|---|---|---|---|---|---|---|
| fastcore | 950 | 37.05 | 1.1255 | 1.1247 | 1.12510 | - |
| hybrid3 | 1096 | 44.59 | 1.1123 | 1.1076 | 1.10995 | -0.01515 |

## Fixed decision rule

The initial signal threshold is 0.0048 mean BPB. Confirmation requires a positive gain on seed 2027.

| Arm | Gain seed 1337 | Gain seed 2027 | Decision |
|---|---|---|---|
| hybrid3 | +0.01300 | +0.01515 | candidate worth adopting |
| hybrid6 | +0.00980 | - | candidate; not selected for confirmation |

The pod runner and `finalize.py` independently selected the same confirmation arms and final verdict.

## Speed, memory and stability, seed 1337

| Arm | Step ms | tok/s | Active MFU % | Peak alloc MiB | Peak used MiB | Max logit norm | NaN/Inf | OOM |
|---|---|---|---|---|---|---|---|---|
| fastcore | 2346 | 447k | 40.5 | 90127 | 95718 | 12.08 | 0 | no |
| hybrid3 | 2442 | 429k | 38.9 | 89065 | 94736 | 13.76 | 0 | no |
| hybrid6 | 2552 | 411k | 37.3 | 88002 | 93554 | 13.96 | 0 | no |

## Speed, memory and stability, seed 2027

| Arm | Step ms | tok/s | Active MFU % | Peak alloc MiB | Peak used MiB | Max logit norm | NaN/Inf | OOM |
|---|---|---|---|---|---|---|---|---|
| fastcore | 2340 | 448k | 40.6 | 90127 | 95718 | 12.05 | 0 | no |
| hybrid3 | 2441 | 430k | 38.9 | 89065 | 94736 | 13.84 | 0 | no |

The MFU calculation does not include the recurrence work. It is not a complete efficiency measure for the hybrids.

## Matched-step and matched-time views

These views are secondary. They do not replace the fixed primary metric.

| Seed | View | fastcore | hybrid3 | hybrid6 |
|---|---|---|---|---|
| 1337 | Step 875 | 1.13085 | 1.13315 | 1.13255 |
| 1337 | 37.14 min, interpolated | 1.12425 | 1.12901 | 1.13331 |
| 2027 | Step 875 | 1.13280 | 1.13035 | - |
| 2027 | 37.05 min, interpolated | 1.12510 | 1.12666 | - |

Step 875 is 917,504,000 training tokens.

- Seed 1337, step 875: `hybrid3` was 0.00230 worse; `hybrid6` was 0.00170 worse.
- Seed 2027, step 875: `hybrid3` was 0.00245 better. This is below the 0.0048 signal threshold.
- Seed 1337 at 37.14 minutes: `hybrid3` was 0.00476 worse; `hybrid6` was 0.00906 worse.
- Seed 2027 at 37.05 minutes: `hybrid3` was 0.00156 worse.

## Fastcore rerun against T45

T45 `fastcore` had mean BPB 1.10935 at 1134 steps.

| Run | Steps | Mean BPB | Difference from T45 |
|---|---|---|---|
| T46 seed 1337 | 950 | 1.12425 | +0.01490 |
| T46 seed 2027 | 950 | 1.12510 | +0.01575 |

T46 `fastcore` was worse and ran fewer steps. This is a reproducibility check only, not a like-for-like step comparison.

## Limits

1. Only `fastcore` and `hybrid3` have two seeds. `hybrid6` has one seed.
2. Probe-derived step targets did not give equal pure training time. `fastcore` stopped after about 37 minutes; the hybrids ran about 44.6 minutes.
3. The primary gains include more optimization steps and more training time for the hybrids.
4. Matched-token results do not show a consistent gain above the signal threshold.
5. This tests 45-minute pretraining at context 4096. It does not test downstream tasks, long context or continual learning.
6. Only the fixed layer positions and counts were tested. This experiment does not tune them.
7. The result supports a follow-up candidate. It does not prove a new default for longer training.
8. No checkpoints were kept.

## Run history

- Before implementation, the new tests gave 14 failures and 1 pass.
- The final targeted run passed all 16 tests on the server and on the pod. No full suite ran.
- The first pod test command lacked the pytest parallel plugin. The same two files then ran serially and passed.
- Three 60-step probes ran from 20:46:44 to 21:05:49 UTC on 2026-12-30. All passed.
- Seed-1337 runs ran from 21:05:52 to 23:19:16 UTC. All three passed.
- Seed-2027 runs ran from 23:19:16 UTC to 00:45:23 UTC on 2026-12-31. Both passed.
- No training run had NaN/Inf, OOM or a restart.

## Archive

| Place | Content |
|---|---|
| `/root/.keche/files/falcon_t46/results/` | Logs, trainer logs, configs, summary, tables, decision, report, source bundle and `SHA256SUMS` |
| VAST `/data/tts/erogol/blagpt-atlantic-1b/t46/` | The same result set and `SHA256SUMS` |
| Branch `falcon/blagpt-v2-t46-hybrid` | Code, tests, scripts, configs, summary, decision and report |

The raw-copy check covered 30 pod files, 29 VAST files and 2 source files. Every check found 0 hash mismatches. The final manifest checks are recorded in `archive_verification.json`.

The mission deletes only `erogol-blagpt-falcon-t46` after these checks. The final deletion result is recorded separately in `pod_cleanup.json`.

## Open item

**S3 upload is not done.** No AWS credentials exist on the server or pod. No credential search was performed.

The PM review, branch publication, README update and task close remain separate steps. Nothing was pushed or merged to main.
