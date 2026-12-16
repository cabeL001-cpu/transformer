"""校验 550k 检查点，用 500 步探测较长上下文的显存与吞吐。"""

from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
import tempfile
import time

SEED = "owt_scratch_134m_fp32_b8_550k"
SEED_STEP = 550_000
PROBE_STEP = 550_500
TARGET_STEP = 600_000
PROBE = "owt_scratch_134m_fp32_b4_ctx1024_550500_probe"
FORMAL = "owt_scratch_134m_fp32_b4_ctx1024_600k"
MARKER = "ctx1024-handoff-from-550000-to-600000"
INITIAL_LR = 8.89e-5
FINAL_LR = 8.0e-5
RUNS = Path("model_runs")
LOGS = RUNS / "logs/owt"
CONFIGS = Path("configs/owt")

MEMORY_HOOK = r"""
import atexit
import os
import sys

if len(sys.argv) > 1 and sys.argv[0] == "-c" and sys.argv[1].endswith("/model/train_model.py"):
    filename = os.environ["OWT_PROBE_CONFIG"]
    if any(arg.endswith("/configs/owt/" + filename) for arg in sys.argv):
        @atexit.register
        def report_peak():
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                print(f"CONTEXT_PROBE_CUDA allocated_bytes={torch.cuda.max_memory_allocated(0)} "
                      f"reserved_bytes={torch.cuda.max_memory_reserved(0)}", flush=True)
"""

def planned_configs(source):
    model = source["model_configs"] | {"max_context_length": 1024}
    optimizer = source["optimizer_configs"] | {
        "alpha": INITIAL_LR, "alpha_max": INITIAL_LR, "alpha_min": FINAL_LR,
        "T_w": SEED_STEP, "T_c": TARGET_STEP,
    }
    train = source["train_configs"] | {"context_length": 1024, "batch_size": 4}
    return {
        name: source | {"model_configs": model, "optimizer_configs": optimizer,
                        "train_configs": train | {"max_iteration": target}}
        for name, target in ((PROBE, PROBE_STEP), (FORMAL, TARGET_STEP))
    }

def verify_checkpoint(path, step):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert state["iteration"] == step
    assert state["optimizer_state"]["state"] and state["rng"]

def verify_configs():
    source = json.loads((CONFIGS / f"{SEED}.json").read_text())
    assert source["train_configs"]["max_iteration"] == SEED_STEP
    assert source["optimizer_configs"]["alpha_min"] == INITIAL_LR
    for name, expected in planned_configs(source).items():
        assert json.loads((CONFIGS / f"{name}.json").read_text()) == expected

def probe_report(log, queue):
    rows = [(int(i) + 1, float(t), float(loss)) for t, i, loss in
            re.findall(r"^(\d+\.\d+): iteration: (\d+), loss: (\S+)$", log, re.M)]
    assert [i for i, _, _ in rows] == list(range(SEED_STEP + 1, PROBE_STEP + 1))
    assert all(math.isfinite(loss) for _, _, loss in rows)
    valid = [float(x) for x in re.findall(r"^\d+\.\d+: 验证集loss (\S+)$", log, re.M)]
    assert len(valid) == 1 and math.isfinite(valid[0])
    start, gpu = re.findall(rf"^\[([^\]]+)\] Starting {PROBE} on GPU (\d+)$", queue, re.M)[-1]
    finish = re.findall(rf"^\[([^\]]+)\] Finished {PROBE}$", queue, re.M)[-1]
    duration = (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()
    measured = re.search(r"^CONTEXT_PROBE_CUDA allocated_bytes=(\d+) reserved_bytes=(\d+)$", log, re.M)
    assert measured and "训练完成" in log
    allocated, reserved = map(int, measured.groups())
    timed = rows[50:]
    rate = (len(timed) - 1) * 4096 / (timed[-1][1] - timed[0][1])
    assert 0 < allocated <= reserved <= 16 * 1024**3 and duration > 0 and math.isfinite(rate)
    return dict(started=start, finished=finish, gpu=int(gpu), steps=len(rows), tokens=len(rows)*4096,
                allocated_gib=allocated/2**30, reserved_gib=reserved/2**30,
                tokens_per_second=rate, tokens_per_second_with_validation=len(rows)*4096/duration,
                mean_train_last100=mean(x[2] for x in rows[-100:]), fixed_1024_loss=valid[0])

def archive_oom(attempt, out, log):
    archived = out.with_name(f"{out.name}_oom_{attempt:02d}")
    archived_log = log.with_name(f"{log.stem}_oom_{attempt:02d}{log.suffix}")
    if any(p.exists() or p.is_symlink() for p in (archived, archived_log)):
        raise FileExistsError(f"Probe attempt {attempt} archive already exists")
    out.rename(archived)
    log.rename(archived_log)

def run_probe(checkpoint, say):
    verify_configs()
    verify_checkpoint(checkpoint, SEED_STEP)
    out = RUNS / PROBE
    log = LOGS / f"{PROBE}.log"
    args = ["bash", "./experiments/scripts/train_schedule.sh", "--run", PROBE, "--resume-from", str(checkpoint)]
    env = os.environ | {
        "TZ":"Asia/Shanghai", "OWT_MIN_FREE_MIB":"18432", "GPU_MAX_UTILIZATION":"100",
        "GPU_POLL_SECONDS":"10", "TRAIN_GPU_LIMIT_MIB":"16384", "TRAIN_SEED":"336",
        "OWT_PROBE_CONFIG":f"{PROBE}.json", "OMP_NUM_THREADS":"8", "MKL_NUM_THREADS":"8",
    }
    env.pop("GPU_ID", None)
    subprocess.run([*args, "--dry-run"], env=env, check=True)
    with tempfile.TemporaryDirectory(prefix="owt-context-probe-") as hooks:
        (Path(hooks) / "sitecustomize.py").write_text(MEMORY_HOOK)
        env["PYTHONPATH"] = os.pathsep.join(x for x in (hooks, env.get("PYTHONPATH")) if x)
        failures = 0
        while True:
            if out.exists() or log.exists():
                raise FileExistsError("Probe output already exists")
            queue = LOGS / f"{PROBE}_schedule_{datetime.now().astimezone():%Y%m%d_%H%M%S}.log"
            with queue.open("x", encoding="utf-8") as file:
                say("CONTEXT_PROBE_DISPATCHED", name=PROBE, queue=str(queue), step=SEED_STEP)
                result = subprocess.run(args, env=env, stdout=file, stderr=subprocess.STDOUT)
            status = queue.read_text()
            if result.returncode == 0:
                report = probe_report(log.read_text(), status)
                last = out / "last.pt"
                verify_checkpoint(last, PROBE_STEP)
                say("CONTEXT_PROBE_COMPLETE", **report, checkpoint=str(last))
                return last
            if "Another training queue is active in " in status and not out.exists() and not log.exists():
                say("CONTEXT_PROBE_WAITING_FOR_LOCK", queue=str(queue))
                time.sleep(10)
                continue
            if out.is_dir() and log.is_file() and re.search(r"torch\.(?:cuda\.)?OutOfMemoryError|CUDA out of memory", log.read_text()):
                failures += 1
                archive_oom(failures, out, log)
                say("CONTEXT_PROBE_OOM", attempt=failures, queue=str(queue))
                if failures < 3:
                    continue
            raise RuntimeError(f"4 x 1024 probe failed, see {queue}")
