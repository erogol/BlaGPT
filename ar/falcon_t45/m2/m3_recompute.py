#!/usr/bin/env python3
"""M3: recompute T45 results from raw logs only."""
import json
import re
from pathlib import Path

R = Path("/root/.keche/files/falcon_t45/m2/results")
ARMS = ["fastcore", "delta_unshifted", "falcon1", "inner_unshifted", "falcon1a"]
VAL = re.compile(r"step:(\d+)/(\d+).*?val_atlantic_cc_bpb:([\d.]+).*?val_fineweb_bpb:([\d.]+)\s+train_time:([\d.]+)ms\s+step_avg:([\d.]+)ms")
STEP = re.compile(r"step:(\d+)/(\d+)\s+lr:(\S+)\s+train_loss:(\S+)\s+train_time:([\d.]+)ms")

mean: dict[str, float] = {}
configs = {}
for arm in ARMS:
    stdout = (R / f"runs/run/{arm}_s1337.log").read_text(errors="replace")
    tl = R / f"trainer_logs/t45_run_{arm}_s1337_0.txt"
    raw = tl.read_text(errors="replace")
    a, b = VAL.findall(stdout), VAL.findall(raw)
    last = a[-1]
    mean[arm] = (float(last[2]) + float(last[3])) / 2
    steps = STEP.findall(stdout)
    ids = [int(s[0]) for s in steps]
    times = [float(s[4]) for s in steps]
    resets = [(ids[i], times[i - 1], times[i]) for i in range(1, len(times)) if times[i] < times[i - 1]]
    print(arm, "stdout_vals", len(a), "trainer_vals", len(b), "same", a == b,
          "last", last, "mean", mean[arm])
    print("  steplines", len(ids), ids[:3], ids[-2:], "timeresets", resets,
          "nan", len(re.findall(r"(?:loss|norm|bpb):\s*(?:nan|inf)", stdout, re.I)),
          "lrs", sorted({s[2] for s in steps})[-3:])
    print("  val steps", [int(v[0]) for v in a])
    for pat in ("non_hidden", "arameter", "ptimiz", "seed", "Traceback", "resum", "WARN", "arning"):
        hits = [x[:220] for x in stdout.splitlines() if pat in x]
        for h in dict.fromkeys(hits[:4]):
            print("   |", h)
    configs[arm] = json.loads((R / f"configs/run/{arm}_s1337.json").read_text())

base = configs["fastcore"]
for arm in ARMS[1:]:
    keys = set(base) | set(configs[arm])
    print("cfgdiff", arm, {k: (base.get(k), configs[arm].get(k)) for k in keys if base.get(k) != configs[arm].get(k)})
for s, c in (("falcon1", "delta_unshifted"), ("falcon1a", "inner_unshifted")):
    g = mean[c] - mean[s]
    print("pair", s, f"{g:+.5f}", g >= 0.0048 - 1e-9)
for arm in ARMS[1:]:
    print("vs_fastcore", arm, f"{mean['fastcore'] - mean[arm]:+.5f}")
