# T46 — Falcon hybrid in BlaGPT v2: PM verdict

Date: 2026-12-31. Mission b214001f61db; PM review by session 12fc5eca.

## Verdict

**Do not adopt.** No hybrid beats a full-time `fastcore`. The mission verdict "hybrid3 is a candidate worth adopting" is wrong and is withdrawn.

## Fault in the mission run

- The runner set step targets from 60-step probes. The probe average includes the slow first steps (compile and warm-up).
- `fastcore` probe: 2843.06 ms per step. Real run: 2345.76 ms. Thus `fastcore` got 950 steps, 37.14 min of training.
- The hybrids got about 44.6 min. The hybrid "gains" came from 7.5 more minutes of training, not from Falcon.
- The mission report recorded this limit but still gave the adoption verdict.

## Correct comparison

T45 ran the same `fastcore` config, seed 1337, data, batch and 8x H200 hardware for the full time. T46 code with `falcon_layers=[]` is bit-identical to it (test `test_default_is_bit_identical_to_t45_fastcore`).

Reproduction check at step 875 (mean BPB): T45 `fastcore` 1.13145, T46 `fastcore` 1.13085. Difference 0.0006, below the 0.0024 seed spread.

| Arm (seed 1337) | Steps | Train min | Mean BPB | Gap to full-time fastcore |
|---|---:|---:|---:|---:|
| fastcore (T45, full time) | 1134 | 44.44 | **1.10935** | — |
| hybrid3 (T46) | 1096 | 44.61 | 1.11125 | +0.01190 worse |
| hybrid6 (T46) | 1049 | 44.62 | 1.11445 | +0.01510 worse |

- At step 1000: `fastcore` 1.11800, `hybrid3` 1.11905. Equal tokens give no gain.
- At equal time in T46 (37.14 min): `hybrid3` 0.00476 worse, `hybrid6` 0.00906 worse.
- The fixed rule needs a gain of at least 0.0048. Both hybrids lose. The rule calls for no seed-2027 confirmation. The seed-2027 runs that the mission made are not valid evidence for a win.

## Why

The hybrids are 4% to 9% slower per step (2442 and 2552 ms against 2346 ms). They get fewer steps in the same time, and per step they are not better.

## What stays useful

- Code: per-layer `falcon_layers` and `falcon_layer_variant` config, default off and bit-identical. 16 targeted tests passed.
- Branch `falcon/blagpt-v2-t46-hybrid`. Nothing merged to main.
- Results: `/root/.keche/files/falcon_t46/results/` and VAST `/data/tts/erogol/blagpt-atlantic-1b/t46/`, 0 hash mismatches.
- Pod `erogol-blagpt-falcon-t46` deleted. No other pod changed.

## Fix for future benchmarks

Set step targets from the steady step time of a run (after warm-up), not from a short probe average. A check must stop a run set when the arms' planned training times differ by more than 1%.

## Open item

S3 upload: no AWS credentials on the server or pod.
