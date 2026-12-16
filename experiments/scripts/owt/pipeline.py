"""按固定独立验证窗口比较 OWT 各轮，并生成下一轮学习率配置。"""

from datetime import datetime
import errno
import fcntl
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import report as stored_report
import re
import shutil
import subprocess
import time

ROOT = Path("model_runs")
LOGS = ROOT / "logs/owt"
CONTROL = ROOT / "owt134_autocontinue"
TRAINING_CONFIGS = Path("configs/owt")
PROTOCOL = "d8d84df91e817e0076e2793ccd749074c810a190497fa27c5d833ac6a2f5844e"
TARGET_LOSS = 1.0
STEPS_PER_ROUND = 50_000
LR_FLOOR = 3e-5

def say(event, **details):
    at = datetime.now().astimezone().isoformat(timespec="seconds")
    print(event + " " + json.dumps({"time": at, **details}, ensure_ascii=False), flush=True)

def result_for(path):
    if not path.is_file():
        return None
    content = path.read_text()
    validation = re.findall(r"^INDEPENDENT_VALIDATION (.+)$", content, re.M)
    if not validation:
        return None
    if len(validation) != 1 or f"INDEPENDENT_PROTOCOL {PROTOCOL}" not in content:
        raise ValueError(f"Unexpected validation protocol in {path}")
    end = re.findall(r"^TRAINING_COMPLETE (.+)$", content, re.M)
    if len(end) != 1:
        raise ValueError(f"Missing completed training in {path}")
    metrics = json.loads(validation[0])
    summary = json.loads(end[0])
    if (metrics["windows"], metrics["context"], metrics["last_step"]) != (512, 512, summary["target"]):
        raise ValueError(f"Invalid validation metadata in {path}")
    if not all(math.isfinite(metrics[k]) for k in ("last_loss", "best_loss")):
        raise ValueError(f"Nonfinite validation in {path}")
    return summary, metrics

def process_alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False

def run_config(name):
    return json.loads((TRAINING_CONFIGS / f"{name}.json").read_text())

def decide_rate(alpha, gain, fixed_gain):
    if gain < -0.005 or (fixed_gain is not None and fixed_gain < -0.005):
        start, factor, reason = alpha * 0.9, 0.9, "validation_worsened"
    elif gain < 0.02:
        start, factor, reason = alpha * 0.95, 0.9, "small_independent_gain"
    else:
        start, factor, reason = alpha, 0.9, "independent_validation_improves"
    start = max(start, LR_FLOOR * 1.03)
    start = float(format(start, ".3g"))
    finish = max(LR_FLOOR, float(format(start * factor, ".3g")))
    if not 0 < finish < start:
        raise ValueError(f"Invalid learning rate range {start}..{finish}")
    return start, finish, reason

def recent_fixed_gain(name, summary):
    if "previous_10000_mean" in summary:
        return summary["previous_10000_mean"] - summary["final_10000_mean"]
    target = summary["target"]
    steps, pairs = [], []
    path = LOGS / f"{name}.log"
    for line in path.read_text().splitlines():
        if m := re.fullmatch(r"\d+\.\d+: iteration: (\d+), loss: (\S+)", line):
            steps.append(int(m[1]) + 1)
        elif m := re.fullmatch(r"\d+\.\d+: 验证集loss (\S+)", line):
            pairs.append((steps[-1], float(m[1])))
    earlier = [x for i, x in pairs if target - 20_000 < i <= target - 10_000]
    recent = [x for i, x in pairs if target - 10_000 < i <= target]
    if len(earlier) == len(recent) == 20:
        return sum(earlier) / len(earlier) - sum(recent) / len(recent)
    return None

def build_next(previous_config, resume_step, target, alpha, alpha_min):
    return previous_config | {
        "train_configs": previous_config["train_configs"] | {"max_iteration": target},
        "optimizer_configs": previous_config["optimizer_configs"] | {
            "alpha": alpha, "alpha_max": alpha, "alpha_min": alpha_min,
            "T_w": resume_step, "T_c": target,
        },
    }

def write_config(name, value):
    path = TRAINING_CONFIGS / f"{name}.json"
    try:
        with path.open("x", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except FileExistsError:
        if path.is_symlink() or json.loads(path.read_text()) != value:
            raise
    if json.loads(path.read_text()) != value:
        raise ValueError(f"Could not verify {path}")

def run_scheduler(name, checkpoint, origin, score, queue):
    env = os.environ | {
        "TZ": "Asia/Shanghai", "OWT_MIN_FREE_MIB": "18432", "GPU_MAX_UTILIZATION": "100",
        "GPU_POLL_SECONDS": "10", "TRAIN_GPU_LIMIT_MIB": "16384", "TRAIN_SEED": "336",
        "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
    }
    env.pop("GPU_ID", None)
    if (ROOT / name).exists() or (LOGS / f"{name}.log").exists():
        raise FileExistsError(f"Existing artifacts for {name}")
    subprocess.run(["bash", "./experiments/scripts/train_schedule.sh", "--run", name, "--resume-from", str(checkpoint),
                    "--dry-run"], env=env, check=True)
    with queue.open("x", encoding="utf-8") as file:
        say("ROUND_DISPATCHED", name=name, queue=str(queue))
        waiting_for_lock = False
        while True:
            start_offset = file.tell()
            result = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "worker",
                                     name, str(checkpoint), str(origin), repr(score)],
                                    env=env, stdout=file, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                return
            with queue.open("rb") as reader:
                reader.seek(start_offset)
                attempted = reader.read().decode("utf-8", errors="replace")
            if ("Another training queue is active in " not in attempted
                    or (LOGS / f"{name}.log").exists() or (ROOT / name).exists()):
                raise RuntimeError(f"Training or evaluation exited with {result.returncode}; see {queue}")
            if not waiting_for_lock:
                say("WAITING_FOR_TRAINING_LOCK", name=name)
                waiting_for_lock = True
            time.sleep(10)


def controller(name, queue, pid, reference, handoff=False):
    if handoff:
        import context_handoff
        say("CONTEXT_HANDOFF_ARMED", name=name, queue=str(queue), seed_pid=pid,
            probe=context_handoff.PROBE, formal=context_handoff.FORMAL)
    with os.fdopen(os.open(CONTROL / "lock", os.O_CREAT | os.O_RDWR, 0o600), "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX if handoff else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES):
                raise
            say("CONTROLLER_ALREADY_RUNNING")
            return
        say("CONTROLLER_READY", pid=os.getpid(), seed=name, queue=str(queue),
            free_mib=18432, steps_per_round=STEPS_PER_ROUND, target_loss=TARGET_LOSS)
        while True:
            result = result_for(queue)
            if result is None:
                say("WAITING_FOR_CURRENT_ROUND", name=name, pid=pid)
                while result is None:
                    if not process_alive(pid):
                        result = result_for(queue)
                        if result is None:
                            raise RuntimeError(f"{name} exited without valid independent evaluation; see {queue}")
                        break
                    time.sleep(10)
                    result = result_for(queue)
            summary, metrics = result
            switch = handoff and name == context_handoff.SEED and metrics["last_step"] == context_handoff.SEED_STEP
            if switch:
                flag = CONTROL / "stop_after_round"
                if flag.read_text().strip() != context_handoff.MARKER:
                    raise RuntimeError("The context handoff marker was superseded")
                flag.unlink()
                say("CONTEXT_HANDOFF_ACTIVE", step=metrics["last_step"], original_loss=metrics["last_loss"])
            last = metrics["last_loss"]
            best = metrics["best_loss"]
            choose_best = not switch and best < last - 0.003
            chosen = best if choose_best else last
            step = metrics["best_step"] if choose_best else metrics["last_step"]
            checkpoint = Path(metrics["best_checkpoint"]) if choose_best else ROOT / name / "last.pt"
            gain = reference - chosen
            fixed_gain = recent_fixed_gain(name, summary)
            say("CONTEXT_RESUME" if switch else "ROUND_RESULT", name=name, step=metrics["last_step"], last_loss=last, best_loss=best,
                reference=reference, chosen_loss=chosen, independent_gain=gain, fixed_gain=fixed_gain,
                resume_step=step, checkpoint=str(checkpoint))
            if min(last, best) <= TARGET_LOSS:
                say("TARGET_REACHED", loss=min(last, best))
                return
            if (CONTROL / "stop_after_round").exists():
                say("STOP_REQUESTED")
                return
            if switch:
                checkpoint = context_handoff.run_probe(checkpoint, say)
                if (CONTROL / "stop_after_round").exists():
                    say("STOP_REQUESTED")
                    return
                name = context_handoff.FORMAL
                queue = LOGS / f"{name}_schedule_{datetime.now().astimezone():%Y%m%d_%H%M%S}.log"
                run_scheduler(name, checkpoint, context_handoff.PROBE_STEP, chosen, queue)
                reference = chosen
                handoff = False
                continue

            before = run_config(name)
            import torch
            state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            if state["iteration"] != step or not state.get("rng") or not state["optimizer_state"]["state"]:
                raise ValueError(f"Checkpoint cannot resume the selected step {step}")
            current_alpha = state["optimizer_state"]["param_groups"][0]["alpha"]
            if not math.isfinite(current_alpha) or current_alpha <= 0:
                raise ValueError(f"Invalid checkpoint learning rate {current_alpha}")
            del state
            if shutil.disk_usage(ROOT).free < 2 * checkpoint.stat().st_size:
                raise OSError("Insufficient disk space for the next pair of full checkpoints")
            alpha, alpha_min, reason = decide_rate(current_alpha, gain, fixed_gain)
            target = metrics["last_step"] + STEPS_PER_ROUND
            batch = before["train_configs"]["batch_size"]
            context = before["train_configs"]["context_length"]
            context_tag = "" if context == 512 else f"ctx{context}_"
            name = f"owt_scratch_134m_fp32_b{batch}_{context_tag}{target//1000}k"
            expected = build_next(before, step, target, alpha, alpha_min)
            write_config(name, expected)
            say("NEXT_CONFIG", name=name, target=target, resume_step=step, alpha=alpha, alpha_min=alpha_min,
                previous_alpha=current_alpha, reason=reason)
            queue = LOGS / f"{name}_schedule_{datetime.now().astimezone():%Y%m%d_%H%M%S}.log"
            run_scheduler(name, checkpoint, step, chosen, queue)
            reference = chosen

def self_check(name, queue, pid):
    assert process_alive(pid) or result_for(queue) is not None
    current = run_config(name)
    assert current["model_configs"]["vocab_size"] == 32000
    assert (current["train_configs"]["batch_size"], current["train_configs"]["context_length"]) == (8,512)
    a, b, _ = decide_rate(1.95e-4, 0.075, 0.012)
    assert a == 1.95e-4 and 0 < b < a
    assert decide_rate(1.95e-4, 0.004, 0.0)[0] < a
    assert decide_rate(1.95e-4, -0.02, -0.01)[0] < decide_rate(1.95e-4, 0.004, 0.0)[0]
    assert decide_rate(LR_FLOOR, 0, 0)[1] == LR_FLOOR
    candidate = build_next(current, 200000, 250000, a, b)
    assert candidate["model_configs"] == current["model_configs"]
    assert current["train_configs"] | {"max_iteration":250000} == candidate["train_configs"]
    assert candidate["optimizer_configs"]["T_w"] == 200000 and candidate["optimizer_configs"]["T_c"] == 250000
    say("SELF_CHECK_OK", seed=name, queue=str(queue), candidate_peak=a, candidate_end=b)

def worker():
    from datetime import datetime
    import hashlib
    import json
    import math
    import os
    from pathlib import Path
    import re
    import subprocess
    import sys

    name, resume, start_arg, reference_arg = sys.argv[1:]
    reference = float(reference_arg)
    resume = Path(resume).resolve()
    root = Path("model_runs")
    out = root / name
    logs = root / "logs/owt"
    train_log = logs / f"{name}.log"
    config = json.loads(Path(f"configs/owt/{name}.json").read_text())
    protocols = stored_report("owt", "owt_continue_512_evaluation")
    protocol = protocols["protocols"]["independent_512"]
    starts = protocol["starts"]
    data = Path(protocols["dataset"])
    assert protocol["context_length"] == 512 and len(starts) == 512
    fingerprint = hashlib.sha256(json.dumps(starts).encode()).hexdigest()
    assert fingerprint == "d8d84df91e817e0076e2793ccd749074c810a190497fa27c5d833ac6a2f5844e"
    print("INDEPENDENT_PROTOCOL " + fingerprint)

    first_step = int(start_arg)
    target = config["train_configs"]["max_iteration"]
    assert target > first_step
    committed = []
    committed_valid = []
    best_candidates = []

    def check(path, lower, upper):
        import torch
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        step = obj["iteration"]
        if not lower <= step <= upper or not obj.get("rng") or not obj.get("optimizer_state", {}).get("state"):
            raise ValueError(f"Unsuitable checkpoint {path} at step {step}")
        if not all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in obj["model_state"].values()):
            raise ValueError(f"Non-finite or non-FP32 checkpoint {path}")
        return step

    def records(text):
        steps, valid = [], []
        for line in text.splitlines():
            if m := re.fullmatch(r"(\d+\.\d+): iteration: (\d+), loss: (\S+)", line):
                steps.append((int(m[2]) + 1, float(m[1]), float(m[3])))
            elif m := re.fullmatch(r"\d+\.\d+: 验证集loss (\S+)", line):
                valid.append((steps[-1][0], float(m[1])))
        return steps, valid

    def say(event, **fields):
        print(event + " " + json.dumps({"time": datetime.now().astimezone().isoformat(timespec="seconds"), **fields}),
              flush=True)

    assert check(resume, first_step, first_step) == first_step
    attempt = 0
    stalls = 0
    first_start = datetime.now().astimezone()
    training_seconds = 0.0
    resume_step = first_step
    while True:
        attempt += 1
        say("ATTEMPT", attempt=attempt, resume_step=resume_step, checkpoint=str(resume))
        result = subprocess.run(["bash", "./experiments/scripts/train_schedule.sh", "--run", name, "--resume-from", str(resume)])
        ended = datetime.now().astimezone()
        history = train_log.read_text() if train_log.is_file() else ""
        if not history and result.returncode != 0:
            raise SystemExit("Scheduler exited without a training log")
        rows, values = records(history)
        assert [i for i, _, _ in rows] == list(range(resume_step + 1,resume_step + len(rows) + 1))
        assert all(math.isfinite(loss) for _, _, loss in rows) and all(math.isfinite(loss) for _,loss in values)
        if rows:
            training_seconds += ended.timestamp() - rows[0][1]
        score_by_step = dict(values)
        if result.returncode == 0:
            assert history.rstrip().endswith("训练完成") and rows and rows[-1][0] == target
            assert check(out / "last.pt", target, target) == target
            best_step = check(out / "best.pt", resume_step + 1, target)
            best_candidates.append((score_by_step[best_step], best_step, out / "best.pt"))
            committed.extend(rows)
            committed_valid.extend(values)
            break
        if not re.search(r"torch\.(?:cuda\.)?OutOfMemoryError|CUDA out of memory", history):
            raise SystemExit(f"Training failed with status {result.returncode}; see {train_log}")
        archived = root / f"{name}_oom_{attempt:02d}"
        archived_log = logs / f"{name}_oom_{attempt:02d}.log"
        if any(p.exists() or p.is_symlink() for p in (archived, archived_log)):
            raise SystemExit("Archive already exists")
        out.rename(archived)
        train_log.rename(archived_log)
        next_checkpoint = archived / "best.pt"
        if next_checkpoint.is_file() and rows:
            try:
                recovered = check(next_checkpoint, resume_step+1, rows[-1][0])
                recovered_fixed = score_by_step[recovered]
            except (OSError, RuntimeError, ValueError, KeyError, EOFError) as exc:
                say("CHECKPOINT_REJECTED", path=str(next_checkpoint), detail=str(exc))
            else:
                best_candidates.append((recovered_fixed, recovered, next_checkpoint))
                committed.extend(row for row in rows if row[0] <= recovered)
                committed_valid.extend(row for row in values if row[0] <= recovered)
                resume, resume_step = next_checkpoint.resolve(), recovered
                stalls = 0
                say("OOM_RECOVERY", attempt=attempt, resume_step=resume_step, archived_log=str(archived_log))
                continue
        stalls += 1
        say("OOM_RETRY", attempt=attempt, resume_step=resume_step, archived_log=str(archived_log), consecutive=stalls)
        if stalls >= 3:
            raise SystemExit("Repeated CUDA out-of-memory before a new checkpoint after three passes through the 18 GiB GPU gate")

    assert [i for i,_,_ in committed] == list(range(first_step+1,target+1))
    expected_valid_steps = list(range((first_step // 500 + 1) * 500, target + 1, 500))
    assert [i for i, _ in committed_valid] == expected_valid_steps
    from statistics import mean
    previous_mean = mean(loss for i, loss in committed_valid if target - 20_000 < i <= target - 10_000)
    final_mean = mean(loss for i, loss in committed_valid if target - 10_000 < i <= target)
    best_fixed, best_step, best_path = min(best_candidates)
    say("TRAINING_COMPLETE", steps=len(committed), target=target, attempts=attempt,
        best_fixed=best_fixed, best_step=best_step, last_fixed=score_by_step[target],
        gpu_run_seconds=training_seconds, total_seconds=(ended-first_start).total_seconds(),
        tokens_per_second=len(committed)*8*512/training_seconds,
        tail_train_loss=sum(row[2] for row in committed[-100:])/100,
        previous_10000_mean=previous_mean, final_10000_mean=final_mean)

    import torch
    sys.path.insert(0, str(Path("model").resolve()))
    from transformer import LanguageModel
    from inference import eval_model

    available = []
    try:
        csv = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.free,utilization.gpu",
                                        "--format=csv,noheader,nounits"], text=True, timeout=10)
        for row in csv.splitlines():
            uuid, free, util = [x.strip() for x in row.split(",")]
            if free.isdigit() and util.isdigit() and int(free) >= 6144:
                available.append((int(util), -int(free), uuid))
    except (subprocess.SubprocessError, OSError, ValueError):
        pass
    if available:
        os.environ["CUDA_VISIBLE_DEVICES"] = min(available)[2]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = "cuda:0" if available and torch.cuda.is_available() else "cpu"

    def evaluate(device):
        if device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(4*1024**3/torch.cuda.get_device_properties(0).total_memory, 0)
        model = LanguageModel(**config["model_configs"], device=device, dtype=torch.float32)
        last = torch.load(out / "last.pt", map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(last["model_state"])
        last_score = eval_model(model, data, 512, starts)
        best = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)
        if best_step == target and all(torch.equal(v, best["model_state"][k]) for k,v in last["model_state"].items()):
            best_score = last_score
        else:
            model.load_state_dict(best["model_state"])
            best_score = eval_model(model, data, 512, starts)
        return last_score, best_score

    try:
        final_loss, best_loss = evaluate(device)
    except torch.OutOfMemoryError:
        say("EVAL_CPU_FALLBACK")
        device = "cpu"
        final_loss, best_loss = evaluate(device)
    assert math.isfinite(final_loss) and math.isfinite(best_loss)
    say("INDEPENDENT_VALIDATION", windows=len(starts), context=512,
        last_step=target, last_loss=final_loss, best_step=best_step, best_loss=best_loss, best_checkpoint=str(best_path),
        loss_change_from_resume=final_loss-reference, device=device)

if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "worker":
        worker()
    elif mode == "self-check":
        name, file, pid = sys.argv[1:]
        self_check(name, Path(file), int(pid))
    elif mode == "controller":
        name, file, pid, baseline, *flags = sys.argv[1:]
        if flags not in ([], ["ctx1024-handoff"]):
            raise SystemExit(f"Unknown controller flags: {flags}")
        controller(name, Path(file), int(pid), float(baseline), bool(flags))
    else:
        raise SystemExit(f"Unknown mode {mode}")
