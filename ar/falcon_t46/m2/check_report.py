#!/usr/bin/env python3
"""Check all T46 report tables against the raw-log summary and fixed decision."""
import json
import sys
from pathlib import Path

report = Path(sys.argv[1]).read_text()
summary = json.loads(Path(sys.argv[2]).read_text())
rows = set(report.splitlines())
errors = []
for phase in ("run", "confirm"):
    base = summary[phase]["fastcore"]["final_mean_bpb"]
    for arm, r in summary[phase].items():
        gap = r["final_mean_bpb"] - base
        expected = [
            f"| {arm} | {r['final_step']} | {r['final_step'] * r['step_ms'] / 60000:.2f} | "
            f"{r['final_atlantic_cc_bpb']:.4f} | {r['final_fineweb_bpb']:.4f} | {r['final_mean_bpb']:.5f} | "
            + ("-" if arm == "fastcore" else f"{gap:+.5f}") + " |",
            f"| {arm} | {r['step_ms']:.0f} | {r['tok_per_s'] / 1000:.0f}k | {r['active_mfu_pct']:.1f} | "
            f"{r['peak_allocated_mib']} | {r['gpu_peak_used_mib']} | {r['logit_norm_max']:.2f} | "
            f"{r['nonfinite']} | {'yes' if r['oom'] else 'no'} |",
        ]
        errors += [f"{phase}: {e}" for e in expected if e not in rows]
for arm, item in summary["decision"]["versus_fastcore"].items():
    prefix = f"| {arm} | {item['gain_over_fastcore_bpb']:+.5f} |"
    if not any(row.startswith(prefix) for row in rows):
        errors.append(prefix)
print("rows checked:", sum(2 * len(summary[p]) for p in ("run", "confirm")) + 2)
print("missing rows:", errors if errors else "none")
sys.exit(1 if errors else 0)
