#!/usr/bin/env python3
"""Make the T45 M2 tables and apply the fixed PLAN.md rules to summary.json.

The script computes the decision again, independent of the pod runner.
Usage: finalize.py <summary.json> <tables.md> <decision.json>
"""
import json
import sys
from pathlib import Path

SIGNAL = 0.0048
EPS = 1e-9
ARMS = ("fastcore", "delta_unshifted", "falcon1", "inner_unshifted", "falcon1a")
PAIRS = (("falcon1", "delta_unshifted"), ("falcon1a", "inner_unshifted"))
WARM_STEPS = 10  # train_flex.py starts the training clock again at step 10


def pure_seconds(record: dict) -> float:
    return record["final_step"] * record["step_ms"] / 1000.0


def timed_curve(record: dict) -> list:
    """(pure training seconds, mean BPB) for each validation point after the warm steps."""
    offset = WARM_STEPS * record["step_ms"] / 1000.0
    return [
        (v["train_time_s"] + offset, v["mean_bpb"])
        for v in record["val_trajectory"]
        if v["step"] > WARM_STEPS
    ]


def interpolate(curve: list, t: float) -> float:
    if t >= curve[-1][0]:
        return curve[-1][1]
    for (t0, y0), (t1, y1) in zip(curve, curve[1:]):
        if t0 <= t <= t1:
            return y0 + (y1 - y0) * (t - t0) / (t1 - t0)
    raise ValueError(f"time {t} is before the first validation point")


def table(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def run_rows(records: dict) -> list:
    rows = []
    for arm in ARMS:
        r = records.get(arm)
        if not r:
            continue
        rows.append([
            arm, "yes" if r["ok"] else "NO", r["final_step"], f"{pure_seconds(r) / 60:.2f}",
            f"{r['final_atlantic_cc_bpb']:.4f}", f"{r['final_fineweb_bpb']:.4f}", f"{r['final_mean_bpb']:.5f}",
            f"{r['step_ms']:.0f}", f"{r['tok_per_s'] / 1000:.0f}k", f"{r['active_mfu_pct']:.1f}",
            r["peak_allocated_mib"], r["gpu_peak_used_mib"], f"{r['logit_norm_max']:.2f}", r["nonfinite"],
            "yes" if r["oom"] else "no", r["device_batch"],
        ])
    return rows


RUN_HEADER = [
    "Arm", "OK", "Steps", "Pure train min", "Atlantic-CC BPB", "FineWeb BPB", "Mean BPB", "Step ms",
    "tok/s", "Active MFU %", "Peak alloc MiB", "Peak used MiB", "Max logit norm", "NaN/Inf", "OOM",
    "Device batch",
]


def decide(run: dict, confirm: dict) -> dict:
    ok = lambda d, a: d.get(a, {}).get("ok")
    mean = lambda d, a: d[a]["final_mean_bpb"]
    pairs = {}
    for shifted, control in PAIRS:
        if not (ok(run, shifted) and ok(run, control)):
            pairs[shifted] = {"control": control, "verdict": "missing run"}
            continue
        gain = mean(run, control) - mean(run, shifted)
        item = {"control": control, "gain_s1337": gain, "gain_s2027": None}
        if gain >= SIGNAL - EPS:
            if ok(confirm, shifted) and ok(confirm, control):
                again = mean(confirm, control) - mean(confirm, shifted)
                item["gain_s2027"] = again
                item["verdict"] = "signal, confirmed" if again > 0 else "unconfirmed"
            else:
                item["verdict"] = "signal at seed 1337, confirmation missing"
        elif gain <= -(SIGNAL - EPS):
            item["verdict"] = "no gain: the shifted arm is worse by a signal size (seed 1337 only)"
        else:
            item["verdict"] = "no signal"
        pairs[shifted] = item
    versus = {}
    for arm in ARMS[1:]:
        if not (ok(run, arm) and ok(run, "fastcore")):
            versus[arm] = {"verdict": "missing run"}
            continue
        gain = mean(run, "fastcore") - mean(run, arm)
        item = {"gain_s1337": gain, "gain_s2027": None, "verdict": "do not adopt"}
        if gain >= SIGNAL - EPS:
            if ok(confirm, arm) and ok(confirm, "fastcore"):
                again = mean(confirm, "fastcore") - mean(confirm, arm)
                item["gain_s2027"] = again
                clean = run[arm]["nonfinite"] == 0 and confirm[arm]["nonfinite"] == 0
                if again >= SIGNAL - EPS and clean:
                    item["verdict"] = "candidate worth adopting"
            else:
                item["verdict"] = "win at seed 1337, confirmation missing"
        versus[arm] = item
    return {"pairs": pairs, "versus_fastcore": versus}


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:+.5f}"


def main() -> None:
    summary = json.loads(Path(sys.argv[1]).read_text())
    probe, run, confirm = summary["probe"], summary["run"], summary.get("confirm", {})
    out = []

    out.append("### Probe (60 steps, seed 1337)\n")
    out.append(table(RUN_HEADER[:2] + ["Step ms", "tok/s", "Active MFU %", "Peak used MiB", "Max logit norm",
                                       "NaN/Inf", "45-min steps"], [
        [a, "yes" if probe[a]["ok"] else "NO", f"{probe[a]['step_ms']:.0f}", f"{probe[a]['tok_per_s'] / 1000:.0f}k",
         f"{probe[a]['active_mfu_pct']:.1f}", probe[a]["gpu_peak_used_mib"], f"{probe[a]['logit_norm_max']:.2f}",
         probe[a]["nonfinite"], summary["steps"][a]]
        for a in ARMS if a in probe
    ]))

    out.append("\n### 45-minute runs, seed 1337 (primary values)\n")
    out.append(table(RUN_HEADER, run_rows(run)))
    if confirm:
        out.append("\n### 45-minute confirmation runs, seed 2027\n")
        out.append(table(RUN_HEADER, run_rows(confirm)))

    decision = decide(run, confirm)
    out.append("\n### Shift pairs (gain = control minus shifted; positive is good for the shift)\n")
    out.append(table(["Pair", "Gain seed 1337", "Gain seed 2027", "Verdict"], [
        [f"{s} vs {p['control']}", fmt(p.get("gain_s1337")), fmt(p.get("gain_s2027")), p["verdict"]]
        for s, p in decision["pairs"].items()
    ]))
    out.append("\n### Against fastcore (gain = fastcore minus arm)\n")
    out.append(table(["Arm", "Gain seed 1337", "Gain seed 2027", "Verdict"], [
        [a, fmt(v.get("gain_s1337")), fmt(v.get("gain_s2027")), v["verdict"]]
        for a, v in decision["versus_fastcore"].items()
    ]))

    sensitivity = {}
    for label, records in (("seed 1337", run), ("seed 2027", confirm)):
        good = {a: r for a, r in records.items() if r["ok"]}
        if not good:
            continue
        t = min(pure_seconds(r) for r in good.values())
        common = 125 * (min(r["final_step"] for r in good.values()) // 125)
        at_time = {a: interpolate(timed_curve(r), t) for a, r in good.items()}
        at_step = {
            a: next(v["mean_bpb"] for v in r["val_trajectory"] if v["step"] == common)
            for a, r in good.items()
        }
        sensitivity[label] = {"common_time_min": t / 60, "common_step": common,
                              "mean_bpb_at_time": at_time, "mean_bpb_at_step": at_step}
        out.append(f"\n### Secondary views, {label}\n")
        out.append(table(["Arm", f"Mean BPB at {t / 60:.2f} min (interpolated)",
                          f"Mean BPB at step {common} (same tokens)"],
                         [[a, f"{at_time[a]:.5f}", f"{at_step[a]:.5f}"] for a in ARMS if a in good]))

    for label, records in (("seed 1337", run), ("seed 2027", confirm)):
        if not records:
            continue
        steps = sorted({v["step"] for r in records.values() for v in r["val_trajectory"]})
        out.append(f"\n### Validation curve, mean BPB, {label}\n")
        arms = [a for a in ARMS if a in records]
        curves = {a: {v["step"]: v["mean_bpb"] for v in records[a]["val_trajectory"]} for a in arms}
        out.append(table(["Step"] + arms, [
            [s] + [f"{curves[a][s]:.4f}" if s in curves[a] else "-" for a in arms] for s in steps
        ]))

    Path(sys.argv[2]).write_text("".join(out))
    Path(sys.argv[3]).write_text(json.dumps({**decision, "sensitivity": sensitivity}, indent=2) + "\n")
    print("".join(out))


if __name__ == "__main__":
    main()
