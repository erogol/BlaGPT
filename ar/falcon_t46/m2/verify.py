#!/usr/bin/env python3
"""Check the T46 M2 copy: file hashes, pod source, data mode, and BPB values.

Usage: verify.py <results dir> <source checkout>
Exit 1 on any mismatch.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ARMS = ("fastcore", "hybrid3", "hybrid6")
VAL_RE = re.compile(
    r"step:(\d+)/(\d+)\s+val_loss:\S+\s+val_atlantic_cc_loss:\S+\s+val_atlantic_cc_bpb:([0-9.]+)\s+"
    r"val_fineweb_loss:\S+\s+val_fineweb_bpb:([0-9.]+)\s+train_time:([0-9.]+)ms\s+step_avg:([0-9.]+)ms"
)
STEP1_RE = re.compile(r"step:1/\d+\s+lr:\S+\s+train_loss:([0-9.]+)")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_list(path: Path) -> dict:
    pairs = (line.split(None, 1) for line in path.read_text().splitlines() if line.strip())
    return {name.strip().removeprefix("./"): digest for digest, name in pairs}


def local_path(results: Path, name: str) -> Path:
    for prefix, target in (("t46_runs/", "runs/"), ("t46_configs/", "configs/"), ("logs/", "trainer_logs/")):
        if name.startswith(prefix):
            return results / (target + name[len(prefix):])
    return results / name


def check_hashes(results: Path, src: Path) -> list:
    errors = []
    for label, list_name, resolve in (
        ("pod", "pod.sha256", lambda n: local_path(results, n)),
        ("vast", "vast.sha256", lambda n: results / n),
        ("source", "src.sha256", lambda n: results / "source" / n),
    ):
        listed = read_list(results / list_name)
        bad = [n for n, d in listed.items() if not resolve(n).is_file() or sha(resolve(n)) != d]
        print(f"{label}: {len(listed)} files listed, {len(bad)} mismatch")
        errors += [f"{label}: {n}" for n in bad]
    return errors


def check_runs(results: Path) -> list:
    errors = []
    summary = json.loads((results / "runs" / "summary.json").read_text())
    for phase, seed in (("probe", 1337), ("run", 1337), ("confirm", 2027)):
        for arm in ARMS:
            if arm not in summary[phase]:
                continue
            text = (results / "trainer_logs" / f"t46_{phase}_{arm}_s{seed}_0.txt").read_text()
            vals = {int(m.group(1)): m for m in VAL_RE.finditer(text)}
            record = summary[phase][arm]
            steps = record["steps_target"]
            last = vals.get(steps)
            if last is None:
                errors.append(f"{phase}/{arm}: no validation at step {steps}")
                continue
            acc, fineweb = float(last.group(3)), float(last.group(4))
            mean = 0.5 * (acc + fineweb)
            if abs(mean - record["final_mean_bpb"]) > 1e-9:
                errors.append(f"{phase}/{arm}: log mean {mean} differs from summary {record['final_mean_bpb']}")
            header = [line.strip() for line in text.splitlines() if re.match(r"\s*(Data mode|SLM )", line)]
            step1 = STEP1_RE.search(text)
            pure_min = (float(last.group(5)) + 10 * float(last.group(6))) / 60000.0
            print(
                f"{phase}/{arm}: step {steps}, acc {acc:.4f}, fineweb {fineweb:.4f}, mean {mean:.5f}, "
                f"train_time+warm {pure_min:.2f} min, val points {len(vals)}, "
                f"step1 loss {step1.group(1) if step1 else '?'}, step0 acc bpb {vals[0].group(3)}, data {header}"
            )
    return errors


def main() -> None:
    results, src = Path(sys.argv[1]), Path(sys.argv[2])
    errors = check_hashes(results, src) + check_runs(results)
    print("ERRORS:", errors if errors else "none")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
