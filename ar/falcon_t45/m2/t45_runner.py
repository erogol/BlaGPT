#!/usr/bin/env python3
"""T45 M2 benchmark runner (8x H200). Runs on the pod.

Order: 60-step probe per arm, one 45-minute run per arm, then seed-2027
confirmation runs only where the fixed PLAN.md rule calls for them.
The script resumes from summary.json after a restart.
"""
import dataclasses
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path("/nvme/BlaGPT")
BLAGPT_DIR = REPO / "bla_gpt"
CFG_DIR = Path("/nvme/t45_configs")
RUN_DIR = Path("/nvme/t45_runs")
VAST_DIR = Path("/data/tts/erogol/blagpt-atlantic-1b/t45")
VAL_CACHE_SRC = Path("/data/tts/erogol/blagpt-atlantic-1b/hf_val_cache")
VAL_CACHE_DST = Path("/nvme/hf_val_cache")

sys.path.insert(0, str(REPO / "ar" / "falcon_t45"))
from make_configs import ARMS, COMMON  # noqa: E402

PEAK_FLOPS_8GPU = 989.0e12 * 8.0
TOKENS_PER_STEP = 256 * 4096
PURE_TRAIN_S = 45.0 * 60.0
PROBE_STEPS = 60
SIGNAL = 0.0048
SEED = 1337
CONFIRM_SEED = 2027
RECURRENT = [a for a in ARMS if a != "fastcore"]
PAIRS = [("falcon1", "delta_unshifted"), ("falcon1a", "inner_unshifted")]
STALL_LIMIT_S = 30 * 60

VAL_RE = re.compile(
    r"step:(\d+)/(\d+)\s+val_loss:([0-9.]+|nan|inf)\s+"
    r"val_atlantic_cc_loss:([0-9.]+|nan|inf)\s+val_atlantic_cc_bpb:([0-9.]+|nan|inf)\s+"
    r"val_fineweb_loss:([0-9.]+|nan|inf)\s+val_fineweb_bpb:([0-9.]+|nan|inf)\s+"
    r"train_time:([0-9.]+)ms\s+step_avg:([0-9.]+)ms"
)
STEP_RE = re.compile(
    r"step:(\d+)/(\d+)\s+lr:\S+\s+train_loss:([0-9.]+|nan|inf)\s+"
    r"train_time:([0-9.]+)ms\s+step_avg:([0-9.]+)ms"
)
LOGIT_RE = re.compile(r"logit_norm:\s*([0-9.]+|nan|inf)")
PEAK_RE = re.compile(r"peak memory consumption:\s*(\d+)\s*MiB")
NONFINITE_RE = re.compile(r"(?:train_loss|val_loss|logit_norm|grad_norm|_bpb):\s*(?:nan|inf)\b", re.IGNORECASE)


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}Z] {msg}", flush=True)


def load_summary() -> dict:
    path = RUN_DIR / "summary.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"probe": {}, "run": {}, "confirm": {}, "recurrent_device_batch": 8, "steps": {}}


def save_summary(summary: dict) -> None:
    (RUN_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    mirror()


def mirror() -> None:
    """Copy configs, logs and summaries to VAST. Checkpoints are never copied."""
    try:
        for src, name in ((RUN_DIR, "runs"), (CFG_DIR, "configs"), (BLAGPT_DIR / "logs", "trainer_logs")):
            if src.exists():
                shutil.copytree(src, VAST_DIR / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.pt"))
    except OSError as exc:
        say(f"WARNING: VAST mirror failed: {exc}")


def write_config(phase: str, arm: str, seed: int, steps: int, device_batch: int) -> Path:
    config = {
        **COMMON,
        "attention": ARMS[arm],
        "seed": seed,
        "num_iterations": steps,
        "device_batch_size": device_batch,
        "run_name": f"t45_{phase}_{arm}_s{seed}",
    }
    out = CFG_DIR / phase
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{arm}_s{seed}.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def count_params(cfg_path: Path) -> dict:
    sys.path.insert(0, str(BLAGPT_DIR))
    import torch
    from bla_gpt import GPT, GPTConfig

    raw = json.loads(cfg_path.read_text())
    fields = {f.name for f in dataclasses.fields(GPTConfig)}
    with torch.device("meta"):
        model = GPT(GPTConfig(**{k: v for k, v in raw.items() if k in fields}))
    seen: set = set()
    total = lookup = 0
    for name, param in model.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        total += param.numel()
        if "token_embedding" in name:
            lookup += param.numel()
    return {"n_total": total, "n_active": total - lookup}


def poll_gpu_memory(stop: threading.Event, peak: list) -> None:
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    while not stop.wait(5):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True).stdout
            peak[0] = max(peak[0], max(int(v) for v in out.split()))
        except (subprocess.SubprocessError, ValueError) as exc:
            say(f"WARNING: nvidia-smi poll failed: {exc}")


def parse_log(text: str, n_active: int) -> dict:
    vals = []
    for m in VAL_RE.finditer(text):
        acc, fineweb = float(m.group(5)), float(m.group(7))
        vals.append({
            "step": int(m.group(1)),
            "atlantic_cc_bpb": acc,
            "fineweb_bpb": fineweb,
            "mean_bpb": 0.5 * (acc + fineweb),
            "train_time_s": float(m.group(8)) / 1000.0,
            "step_avg_ms": float(m.group(9)),
        })
    steps = [(int(m.group(1)), float(m.group(3)), float(m.group(4))) for m in STEP_RE.finditer(text)]
    logits = [float(m.group(1)) for m in LOGIT_RE.finditer(text)]
    peak = PEAK_RE.search(text)
    last = vals[-1] if vals else None
    step_ms = last["step_avg_ms"] if last and last["step"] > 20 else None
    return {
        "final_step": last["step"] if last else (steps[-1][0] if steps else 0),
        "step_ms": step_ms,
        "tok_per_s": TOKENS_PER_STEP / (step_ms / 1000.0) if step_ms else None,
        "active_mfu_pct": (
            100.0 * 6.0 * n_active * TOKENS_PER_STEP / ((step_ms / 1000.0) * PEAK_FLOPS_8GPU) if step_ms else None
        ),
        "peak_allocated_mib": int(peak.group(1)) if peak else None,
        "logit_norm_last": logits[-1] if logits else None,
        "logit_norm_max": max(logits) if logits else None,
        "train_loss_first": steps[0][1] if steps else None,
        "train_loss_last": steps[-1][1] if steps else None,
        "nonfinite": len(NONFINITE_RE.findall(text)),
        "final_atlantic_cc_bpb": last["atlantic_cc_bpb"] if last else None,
        "final_fineweb_bpb": last["fineweb_bpb"] if last else None,
        "final_mean_bpb": last["mean_bpb"] if last else None,
        "final_train_time_s": last["train_time_s"] if last else None,
        "val_trajectory": vals,
    }


def run_one(phase: str, arm: str, seed: int, steps: int, device_batch: int) -> dict:
    cfg_path = write_config(phase, arm, seed, steps, device_batch)
    params = count_params(cfg_path)
    log_path = RUN_DIR / phase / f"{arm}_s{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "torchrun", "--standalone", "--nproc_per_node=8", "train_flex.py",
        "--model_name", "best_1b", "--config", str(cfg_path),
    ]
    say(f"START {phase} {arm} seed={seed} steps={steps} device_batch={device_batch}")
    t0 = time.time()
    stop = threading.Event()
    gpu_peak = [0]
    poller = threading.Thread(target=poll_gpu_memory, args=(stop, gpu_peak), daemon=True)
    poller.start()
    killed = ""
    with open(log_path, "w") as log_file:
        proc = subprocess.Popen(cmd, cwd=str(BLAGPT_DIR), stdout=log_file, stderr=subprocess.STDOUT)
        last_size, last_change, last_mirror = 0, time.time(), time.time()
        while proc.poll() is None:
            time.sleep(15)
            size = log_path.stat().st_size
            if size != last_size:
                last_size, last_change = size, time.time()
            tail = log_path.read_text(errors="replace")[-8000:]
            if NONFINITE_RE.search(tail):
                killed = "nonfinite"
            elif time.time() - last_change > STALL_LIMIT_S:
                killed = "stall"
            if killed:
                say(f"KILL {arm}: {killed}")
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break
            if time.time() - last_mirror > 600:
                mirror()
                last_mirror = time.time()
    stop.set()
    poller.join()
    for ckpt_dir in (BLAGPT_DIR / "logs", RUN_DIR):
        for ckpt in ckpt_dir.glob(f"**/t45_{phase}_{arm}_s{seed}_*/*.pt"):
            ckpt.unlink()
    text = log_path.read_text(errors="replace")
    record = {
        "arm": arm,
        "seed": seed,
        "steps_target": steps,
        "device_batch": device_batch,
        "returncode": proc.returncode,
        "killed": killed,
        "oom": "out of memory" in text.lower(),
        "wall_s": round(time.time() - t0, 1),
        "gpu_peak_used_mib": gpu_peak[0],
        **params,
        **parse_log(text, params["n_active"]),
    }
    record["ok"] = (
        proc.returncode == 0 and not killed and record["nonfinite"] == 0
        and record["final_step"] == steps and record["final_mean_bpb"] is not None
    )
    say(
        f"END {phase} {arm} ok={record['ok']} step={record['final_step']} step_ms={record['step_ms']} "
        f"mfu={record['active_mfu_pct']} gpu_peak={record['gpu_peak_used_mib']} "
        f"logit_max={record['logit_norm_max']} mean_bpb={record['final_mean_bpb']} wall={record['wall_s']}"
    )
    return record


def fail(summary: dict, reason: str) -> None:
    summary["failed"] = reason
    save_summary(summary)
    (RUN_DIR / "failed.flag").write_text(reason + "\n")
    mirror()
    say(f"FAILED: {reason}")
    sys.exit(1)


def probe(summary: dict) -> None:
    while True:
        batch = summary["recurrent_device_batch"]
        retry = False
        for arm in ARMS:
            arm_batch = 8 if arm == "fastcore" else batch
            done = summary["probe"].get(arm)
            if done and done["ok"] and done["device_batch"] == arm_batch:
                continue
            record = run_one("probe", arm, SEED, PROBE_STEPS, arm_batch)
            summary["probe"][arm] = record
            save_summary(summary)
            if record["ok"]:
                continue
            if record["oom"] and arm != "fastcore" and batch > 1:
                # One common device batch for all recurrent arms, same global batch.
                shutil.copy(RUN_DIR / "probe" / f"{arm}_s{SEED}.log", RUN_DIR / "probe" / f"{arm}_oom_batch{batch}.log")
                summary["recurrent_device_batch"] = batch // 2
                summary.setdefault("oom_events", []).append({"arm": arm, "device_batch": batch})
                save_summary(summary)
                retry = True
                break
            fail(summary, f"probe failed for {arm}; see probe/{arm}_s{SEED}.log")
        if not retry:
            return


def main_runs(summary: dict, phase: str, seed: int, arms: list) -> None:
    for arm in arms:
        done = summary[phase].get(arm)
        if done and done["ok"]:
            continue
        batch = 8 if arm == "fastcore" else summary["recurrent_device_batch"]
        record = run_one(phase, arm, seed, summary["steps"][arm], batch)
        summary[phase][arm] = record
        save_summary(summary)


def decide(summary: dict) -> dict:
    """Apply the fixed PLAN.md rule to the seed-1337 runs."""
    mean = {a: r["final_mean_bpb"] for a, r in summary["run"].items() if r["ok"]}
    rerun: set = set()
    pairs = {}
    for shifted, control in PAIRS:
        if shifted not in mean or control not in mean:
            pairs[shifted] = {"status": "missing"}
            continue
        gain = mean[control] - mean[shifted]
        signal = gain >= SIGNAL - 1e-9
        pairs[shifted] = {"control": control, "gain_bpb": gain, "signal": signal}
        if signal:
            rerun |= {shifted, control}
    versus = {}
    for arm in RECURRENT:
        if arm not in mean or "fastcore" not in mean:
            versus[arm] = {"status": "missing"}
            continue
        gain = mean["fastcore"] - mean[arm]
        wins = gain >= SIGNAL - 1e-9
        versus[arm] = {"gain_over_fastcore_bpb": gain, "wins": wins}
        if wins:
            rerun |= {arm, "fastcore"}
    return {"pairs": pairs, "versus_fastcore": versus, "confirm_arms": [a for a in ARMS if a in rerun]}


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    VAST_DIR.mkdir(parents=True, exist_ok=True)
    if not VAL_CACHE_DST.exists():
        shutil.copytree(VAL_CACHE_SRC, VAL_CACHE_DST)
    say(f"val cache: {sorted(p.name for p in VAL_CACHE_DST.iterdir())}")
    summary = load_summary()
    summary.pop("failed", None)

    probe(summary)
    if not summary["steps"]:
        summary["steps"] = {a: round(PURE_TRAIN_S * 1000.0 / summary["probe"][a]["step_ms"]) for a in ARMS}
    save_summary(summary)
    (RUN_DIR / "probe_done.flag").write_text("done\n")
    say(f"STEPS {summary['steps']}")

    main_runs(summary, "run", SEED, list(ARMS))
    summary["decision"] = decide(summary)
    save_summary(summary)
    (RUN_DIR / "run_done.flag").write_text("done\n")
    say(f"DECISION {json.dumps(summary['decision'])}")

    main_runs(summary, "confirm", CONFIRM_SEED, summary["decision"]["confirm_arms"])
    save_summary(summary)
    (RUN_DIR / "all_done.flag").write_text("done\n")
    mirror()
    say("ALL DONE")


if __name__ == "__main__":
    main()
