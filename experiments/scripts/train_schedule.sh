#!/usr/bin/env bash
set -euo pipefail
export TZ=Asia/Shanghai

usage() {
    cat <<'HELP'
Usage: ./experiments/scripts/train_schedule.sh [--run CONFIG]... [--resume-from CHECKPOINT]
                           [--start-at "YYYY-MM-DD HH:MM"] [--dry-run]

By default, runs tiny_final then owt_final in Asia/Shanghai time.
Each --run names a JSON in a configs/ experiment folder, without .json.
--resume-from requires exactly one explicit --run and uses its own output directory.
Without --start-at, the queue checks GPU availability immediately.
GPU_ID limits selection to one physical GPU (default: any suitable GPU).
TRAIN_SEED sets the shared training seed (default 336).
PYTHON_BIN may override the Python executable from the active environment.
TINY_MIN_FREE_MIB and OWT_MIN_FREE_MIB override the free memory thresholds.
GPU_MAX_UTILIZATION and GPU_POLL_SECONDS override GPU polling limits.
TRAIN_GPU_LIMIT_MIB optionally caps PyTorch allocator memory per training process.
HELP
}

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

start_at=
resume_from=
jobs=()
dry_run=0
while (( $# )); do
    case "$1" in
        --start-at)
            (( $# >= 2 )) || die '--start-at requires "YYYY-MM-DD HH:MM".'
            [[ -z "$start_at" ]] || die 'Give --start-at at most once.'
            start_at=$2
            [[ "$start_at" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}[[:space:]][0-9]{2}:[0-9]{2}$ ]] ||
                die '--start-at must be "YYYY-MM-DD HH:MM" (Asia/Shanghai).'
            shift 2
            ;;
        --run)
            (( $# >= 2 )) || die '--run requires a config name.'
            [[ "$2" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die "Invalid config name: $2"
            jobs+=("$2")
            shift 2
            ;;
        --resume-from)
            (( $# >= 2 )) || die '--resume-from requires a checkpoint path.'
            [[ -z "$resume_from" ]] || die 'Give --resume-from at most once.'
            resume_from=$2
            shift 2
            ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1" ;;
    esac
done

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$root"
python_bin=${PYTHON_BIN:-python}
requested_gpu=${GPU_ID:-}
seed=${TRAIN_SEED:-336}
runs=$root/model_runs
logs=$runs/logs
train_script=$root/model/train_model.py
if [[ -n "$resume_from" ]]; then
    (( ${#jobs[@]} == 1 )) || die '--resume-from requires exactly one explicit --run.'
    [[ -s "$resume_from" ]] || die "Missing or empty checkpoint: $resume_from"
    resume_from=$(realpath -- "$resume_from")
    resume_args=(--check_point "$resume_from")
else
    resume_args=()
fi
if (( ${#jobs[@]} == 0 )); then
    jobs=(tiny_final owt_final)
fi
tiny_min_free=${TINY_MIN_FREE_MIB:-14336}
owt_min_free=${OWT_MIN_FREE_MIB:-18432}
declare -A job_data job_valid job_config job_log minimum_free_mib
maximum_utilization=${GPU_MAX_UTILIZATION:-10}
poll_seconds=${GPU_POLL_SECONDS:-30}
memory_limit=${TRAIN_GPU_LIMIT_MIB:-}
for value in "$tiny_min_free" "$owt_min_free" "$poll_seconds"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || die 'Memory thresholds and polling interval must be positive integers.'
done
[[ "$maximum_utilization" =~ ^(0|[1-9][0-9]?|100)$ ]] || die 'GPU_MAX_UTILIZATION must be between 0 and 100.'
[[ -z "$memory_limit" || "$memory_limit" =~ ^[1-9][0-9]*$ ]] || die 'TRAIN_GPU_LIMIT_MIB must be a positive integer.'

train_command=("$python_bin" -B -u "$train_script")
if [[ -n "$memory_limit" ]]; then
    train_command=("$python_bin" -B -u -c '
import os
from pathlib import Path
import runpy
import sys
import torch

script = Path(sys.argv.pop(1)).resolve()
device = torch.device("cuda:0")
limit = int(os.environ["TRAIN_GPU_LIMIT_MIB"]) * 1024 ** 2
total = torch.cuda.get_device_properties(device).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), device)
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
' "$train_script")
fi

[[ -z "$requested_gpu" || "$requested_gpu" =~ ^[0-9]+$ ]] || die 'GPU_ID must be a physical GPU index.'
[[ "$seed" =~ ^[0-9]+$ ]] || die 'TRAIN_SEED must be a nonnegative integer.'
command -v "$python_bin" >/dev/null || die "Python is not executable: $python_bin"
[[ -f "$train_script" && -r "$train_script" ]] || die "Missing training script: $train_script"

job_paths=$("$python_bin" -B - "$resume_from" "${jobs[@]}" <<'PY_CHECK'
import json
from pathlib import Path
import sys
import numpy as np

base = Path("model/tokenizer/runs")
datasets = {
    8192: (base / "Classical", "train.npy", "valid.npy"),
    10000: (base / "TinyStories", "TinyStoriesV2-GPT4-train.npy", "TinyStoriesV2-GPT4-valid.npy"),
    32000: (base / "Owt", "owt_train.npy", "owt_valid.npy"),
}
resume, *jobs = sys.argv[1:]
if len(set(jobs)) != len(jobs):
    raise SystemExit("Each --run must occur once")
for name in jobs:
    candidates = sorted(Path("configs").glob(f"*/{name}.json"))
    if len(candidates) != 1:
        raise SystemExit(f"{name}: expected one categorized configuration, found {len(candidates)}")
    path = candidates[0]
    config = json.loads(path.read_text())
    example = json.loads(Path("configs/example.json").read_text())
    if config.keys() != example.keys() or any(
        not isinstance(config[key], dict) or config[key].keys() != section.keys()
        for key, section in example.items()
    ):
        raise SystemExit(f"{path}: expected the same sections and fields as configs/example.json")
    vocab = config["model_configs"]["vocab_size"]
    folder, train_name, valid_name = datasets[vocab]
    train = folder / "train_splits" / train_name
    valid = folder / "valid_splits" / valid_name
    settings = config["train_configs"]
    length = settings["context_length"]
    starts = settings.get("valid_starts")
    if not starts or any(type(start) is not int or start < 0 for start in starts):
        raise SystemExit(f"{name}: valid_starts must contain nonnegative integers")
    for data_path, last_index in ((train, length), (valid, max(starts) + length)):
        data = np.load(data_path, mmap_mode="r")
        if data.ndim != 1 or last_index >= data.size:
            raise SystemExit(f"{name}: validation or training window is out of bounds in {data_path}")
    if resume:
        import torch
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if settings["max_iteration"] <= state["iteration"]:
            raise SystemExit(f"{name}: max_iteration must exceed checkpoint iteration {state['iteration']}")
    print(name, vocab, train.resolve(), valid.resolve(), path.resolve(), path.parent.name, sep="\t")
PY_CHECK
) || die 'Training queue preflight failed.'
while IFS=$'\t' read -r name vocab data validation config group; do
    job_data[$name]=$data
    job_valid[$name]=$validation
    job_config[$name]=$config
    job_log[$name]=$logs/$group/$name.log
    if [[ "$vocab" != 32000 ]]; then
        minimum_free_mib[$name]=$tiny_min_free
    else
        minimum_free_mib[$name]=$owt_min_free
    fi
done <<< "$job_paths"

start_epoch=
if [[ -n "$start_at" ]]; then
    start_epoch=$(date --date="$start_at" +%s) || die "Invalid start time: $start_at"
    (( start_epoch > $(date +%s) )) || die "Start time is in the past: $start_at"
fi

for name in "${jobs[@]}"; do
    printf '%s | train %s | valid %s | log %s | at least %s MiB free\n' \
        "$name" "${job_data[$name]}" "${job_valid[$name]}" "${job_log[$name]}" "${minimum_free_mib[$name]}"
done
printf 'GPU %s | utilization <= %s%% | two checks %s s apart | FP32 | AdamW | seed %s\n' \
    "${requested_gpu:-auto}" "$maximum_utilization" "$poll_seconds" "$seed"
if [[ -n "$start_at" ]]; then
    printf 'Scheduled start %s (Asia/Shanghai)\n' "$start_at"
fi
if [[ -n "$resume_from" ]]; then
    printf 'Resume checkpoint %s\n' "$resume_from"
fi
(( dry_run == 0 )) || exit 0
for command in nvidia-smi timeout flock; do
    command -v "$command" >/dev/null || die "Required command unavailable: $command"
done
if [[ -n "$requested_gpu" ]]; then
    nvidia-smi -i "$requested_gpu" --query-gpu=uuid --format=csv,noheader >/dev/null ||
        die "Physical GPU not found: $requested_gpu"
fi

wait_for_gpu() {
    local name=$1 required_mib=$2 readings candidate previous=
    while :; do
        if readings=$(timeout 10s nvidia-smi --query-gpu=index,uuid,memory.free,utilization.gpu \
            --format=csv,noheader,nounits); then
            candidate=$(awk -F, -v gpu="$requested_gpu" -v mem="$required_mib" \
                -v util="$maximum_utilization" '
                { gsub(/[[:space:]]/, "") }
                $1 ~ /^[0-9]+$/ && $2 ~ /^GPU-/ && $3 ~ /^[0-9]+$/ && $4 ~ /^[0-9]+$/ &&
                    (gpu == "" || $1 == gpu) && $3 >= mem && $4 <= util && $3 > most_free {
                    most_free = $3
                    best = $1 " " $2
                }
                END { if (best != "") print best }
            ' <<< "$readings")
            if [[ -n "$candidate" && "$candidate" == "$previous" ]]; then
                read -r gpu_index gpu_uuid <<< "$candidate"
                return
            fi
            if [[ -n "$candidate" ]]; then
                printf '[%s] %s: GPU %s passes first check; confirming in %ss\n' \
                    "$(date -Is)" "$name" "${candidate%% *}" "$poll_seconds" >&2
            else
                printf '[%s] %s: waiting for a GPU with >= %s MiB free and <= %s%% utilization\n' \
                    "$(date -Is)" "$name" "$required_mib" "$maximum_utilization" >&2
            fi
            previous=$candidate
        else
            previous=
            printf '[%s] %s: GPU query failed; will retry\n' "$(date -Is)" "$name" >&2
        fi
        sleep "$poll_seconds"
    done
}

if [[ -n "$start_epoch" ]]; then
    delay=$((start_epoch - $(date +%s)))
    if (( delay > 0 )); then
        sleep "$delay"
    fi
fi

mkdir -p -- "$logs"
exec {run_lock}<"$runs"
flock -n "$run_lock" || die "Another training queue is active in $runs"

for name in "${jobs[@]}"; do
    save_dir=$runs/$name
    log=${job_log[$name]}
    mkdir -p -- "$(dirname -- "$log")"
    if [[ -f "$log" && -s "$save_dir/last.pt" ]] && grep -q '训练完成$' "$log"; then
        printf '[%s] Already complete %s\n' "$(date -Is)" "$name"
        continue
    fi
    [[ ! -e "$log" && ! -L "$log" ]] || die "Existing log for an incomplete run: $log"
    [[ ! -L "$save_dir" ]] || die "Output path is a symlink: $save_dir"
    mkdir -p -- "$save_dir"
    [[ -z "$(find "$save_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]] ||
        die "Output directory for an incomplete run is not empty: $save_dir"

    wait_for_gpu "$name" "${minimum_free_mib[$name]}"
    printf '[%s] Starting %s on GPU %s\n' "$(date -Is)" "$name" "$gpu_index"
    if (
        set -o noclobber
        CUDA_VISIBLE_DEVICES="$gpu_uuid" "${train_command[@]}" \
            --train_data "${job_data[$name]}" --valid_data "${job_valid[$name]}" \
            --configs "${job_config[$name]}" --save_dir "$save_dir" \
            --device cuda:0 --dtype fp32 --optimizer Adam --seed "$seed" "${resume_args[@]}" >"$log" 2>&1
    ); then
        [[ -s "$save_dir/last.pt" ]] && grep -q '训练完成$' "$log" ||
            die "Training exited without a completed checkpoint; see $log"
        printf '[%s] Finished %s\n' "$(date -Is)" "$name"
    else
        code=$?
        printf '[%s] Training failed for %s (exit %s); see %s\n' "$(date -Is)" "$name" "$code" "$log" >&2
        exit "$code"
    fi
done
