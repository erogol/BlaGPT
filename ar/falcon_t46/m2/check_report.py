#!/usr/bin/env python3
"""Check each T46 report row against raw-log values in summary.json."""
import json
import sys
from pathlib import Path

report = Path(sys.argv[1]).read_text()
summary = json.loads(Path(sys.argv[2]).read_text())
rows = [line for line in report.splitlines() if line.startswith("| ")]
errors = []
base = summary["run"]["fastcore"]["final_mean_bpb"]
for arm, r in summary["run"].items():
    gap = r["final_mean_bpb"] - base
    expected = [
        f"| {arm} | {r['final_step']} | {r['final_step'] * r['step_ms'] / 60000:.2f} | "
        f"{r['final_atlantic_cc_bpb']:.4f} | {r['final_fineweb_bpb']:.4f} | {r['final_mean_bpb']:.5f} | "
        + ("-" if arm == "fastcore" else f"{gap:+.5f}") + " |",
        f"| {arm} | {r['step_ms']:.0f} | {r['tok_per_s'] / 1000:.0f}k | {r['active_mfu_pct']:.1f} | "
        f"{r['peak_allocated_mib']} | {r['gpu_peak_used_mib']} | {r['logit_norm_max']:.2f} | "
        f"{r['nonfinite']} | {'yes' if r['oom'] else 'no'} |",
    ]
    errors += [e for e in expected if e not in rows]
for arm, item in summary["decision"]["versus_fastcore"].items():
    expected = f"| {arm} | {item['gain_over_fastcore_bpb']:+.5f} |"
    if expected not in rows:
        errors.append(expected)
print("rows checked:", 2 * len(summary["run"]) + len(summary["decision"]["versus_fastcore"]))
print("missing rows:", errors if errors else "none")
sys.exit(1 if errors else 0)