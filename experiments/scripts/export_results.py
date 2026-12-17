"""Export one common set of loss, timing, configuration and generation tables per experiment."""
import argparse
import ast
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import tempfile
from contextlib import ExitStack, nullcontext
import zipfile

from export_archives import import_archives
from experiment_store import locked_group, owt_train_loss_parts, read_index, read_rows, split_owt_train_loss

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("lr", "batch", "norm", "ffn", "rope", "tinystory", "owt", "classical_chinese", "data_type")
FIELDS = {
    "train_loss": ("run", "step", "loss", "elapsed_seconds", "recorded_steps", "source"),
    "val_loss": ("run", "step", "loss", "elapsed_seconds", "protocol", "domain", "context_length",
                 "windows", "target_tokens", "checkpoint", "source"),
    "timing": ("run", "phase", "step", "seconds", "tokens_per_second", "peak_mib", "source"),
}
TRAIN = re.compile(r"^(\d+(?:\.\d+)?): iteration: (\d+), loss:\s*(\S+)$")
VALID = re.compile(r"^(\d+(?:\.\d+)?): 验证集loss\s*[:：]?\s*(\S+)$")
START = re.compile(r"^(\d+(?:\.\d+)?): 开始$")
OOM_SUFFIX = re.compile(r"(?:[.]oom_\d+(?:_\d+)?|_oom_\d+|_first_attempt)$")
DATASETS = {10000: "TinyStories", 32000: "OpenWebText", 8192: "Classical Chinese"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def finite(value):
    return value is not None and math.isfinite(float(value))


def write_json(path, value):
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


class Experiment:
    def __init__(self, group, output, stack):
        self.group = group
        self.output = output
        self.index = read_index(group)
        self.runs = {}
        self.validation = set()
        self.timing_rows = set()
        self.generation_rows = set()
        self.writers = {}
        for table, fields in FIELDS.items():
            f = stack.enter_context((output / f"{table}.csv").open("w", encoding="utf-8", newline=""))
            self.writers[table] = csv.DictWriter(f, fieldnames=fields)
            self.writers[table].writeheader()
        self.gen = stack.enter_context((output / "generations.jsonl").open("w", encoding="utf-8"))

    def run(self, run, **values):
        entry = self.runs.setdefault(run, {"run": run, "dataset": "Classical Chinese" if self.group == "classical_chinese" else
            "OpenWebText" if self.group == "owt" else "TinyStories", "status": "recorded", "parameters": {},
            "logs": [], "checkpoints": []})
        entry.update(values)
        return entry

    def train(self, run, step, loss, source, seconds=None, count=1):
        self.run(run)
        self.writers["train_loss"].writerow(dict(run=run, step=step, loss=loss, elapsed_seconds=seconds,
                                                 recorded_steps=count, source=source))

    def val(self, run, step, loss, source, protocol, *, context=None, windows=None, domain=None,
            checkpoint=None, seconds=None, targets=None):
        self.run(run)
        key = (run, step, loss, protocol, domain, context, windows, checkpoint)
        if key in self.validation:
            return
        self.validation.add(key)
        self.writers["val_loss"].writerow(dict(run=run, step=step, loss=loss, elapsed_seconds=seconds,
            protocol=protocol, domain=domain, context_length=context, windows=windows,
            target_tokens=targets if targets is not None else (windows * context if windows and context else None),
            checkpoint=checkpoint, source=source))

    def timing(self, run, phase, source, *, seconds=None, step=None, throughput=None, memory=None):
        if not any(value is not None for value in (seconds, throughput, memory)):
            return
        self.run(run)
        key = (run, phase, seconds, step, throughput, memory, source)
        if key in self.timing_rows:
            return
        self.timing_rows.add(key)
        self.writers["timing"].writerow(dict(run=run, phase=phase, source=source, step=step,
                           seconds=seconds, tokens_per_second=throughput, peak_mib=memory))

    def generation(self, run, prompt, text, source, *, parameters=None, step=None, checkpoint=None):
        if not isinstance(text, str) or not text:
            return
        self.run(run)
        row = dict(run=run, step=step, checkpoint=checkpoint, prompt=prompt, text=text,
                   parameters=parameters or {}, source=str(source))
        serialized = json.dumps(row, ensure_ascii=False, allow_nan=False)
        if serialized not in self.generation_rows:
            self.generation_rows.add(serialized)
            self.gen.write(serialized + "\n")

    def save_index(self):
        write_json(self.output / "runs.json", self.index | {
            "runs": sorted(self.runs.values(), key=lambda row: row["run"])
        })


def config_run(exp, run, config, **extra):
    if config is not None and config.is_file():
        value = read_json(config)
        vocab = value.get("model_configs", {}).get("vocab_size")
        fields = {"config": str(config), "parameters": value, "status": "configured"}
        if vocab in DATASETS:
            fields["dataset"] = DATASETS[vocab]
        return exp.run(run, **(fields | extra))
    return exp.run(run, **extra)


def run_folder(run):
    if run.startswith("tiny_baseline_") or run == "classical_fp32":
        return Path("model_runs/dec14_experiments") / run
    if run.startswith("classical_narrative_"):
        return Path("model_runs/dec14_classical_narrative") / run.removeprefix("classical_narrative_")
    return Path("model_runs") / run


def add_checkpoints(entry, folder):
    if not folder.is_dir():
        return
    checkpoints = []
    incomplete = []
    for path in sorted(folder.glob("*.pt")):
        with path.open("rb") as file:
            header = file.read(4)
        # New PyTorch checkpoints use ZIP. Leave a trace of interrupted writes beside valid files.
        if not header or (header == b"PK\x03\x04" and not zipfile.is_zipfile(path)):
            incomplete.append(str(path))
        else:
            checkpoints.append(str(path))
    entry["checkpoints"] = checkpoints
    if incomplete:
        entry["incomplete_checkpoints"] = incomplete


def read_train_log(exp, path, config):
    run = path.stem
    entry = config_run(exp, run, config)
    entry["logs"].append(str(path))
    add_checkpoints(entry, run_folder(run))
    first = start = last = step = None
    finished = None
    count, diverged = 0, None
    train_cfg = entry["parameters"].get("train_configs", {})
    windows = len(train_cfg.get("valid_starts", [])) or None
    context = train_cfg.get("context_length")
    # Keep snapshots of the printed options when the stored configuration was later edited.
    reported = {}
    pending = None
    saved_start = None
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.endswith("\n"):
                continue
            line = line.rstrip()
            if line in {"model_configs", "optimizer_configs", "train_configs"}:
                pending = line
                continue
            if pending is not None:
                try:
                    parsed = ast.literal_eval(line)
                    if isinstance(parsed, dict):
                        reported[pending] = parsed
                        if pending == "train_configs":
                            context = parsed.get("context_length", context)
                            windows = len(parsed.get("valid_starts", [])) or windows
                except (ValueError, SyntaxError):
                    pass
                pending = None
            if match := START.fullmatch(line):
                saved_start = float(match[1])
            elif match := TRAIN.fullmatch(line):
                last, iteration, loss = float(match[1]), int(match[2]), match[3]
                if first is None:
                    first = last
                    start = saved_start
                step = iteration + 1
                exp.train(run, step, loss, path, round(last - first, 6))
                count += 1
                if diverged is None and not finite(loss):
                    diverged = step
            elif (match := VALID.fullmatch(line)) and step is not None:
                exp.val(run, step, float(match[2]), path, "fixed_training", context=context, windows=windows,
                        seconds=round(float(match[1]) - first, 6))
            elif line.endswith(": 训练完成") and first is not None:
                finished = float(line.split(":", 1)[0])
    if not count:
        entry["status"] = "no_steps_recorded"
        return
    entry["reported_parameters"] = reported
    entry.update(first_nonfinite_step=diverged, last_recorded_step=step, recorded_training_rows=count)
    entry["status"] = "diverged" if diverged else (
        "completed" if finished is not None else ("interrupted" if OOM_SUFFIX.search(run) else "partial"))
    interval = (finished if finished is not None else last) - (start if start is not None else first)
    batch = reported.get("train_configs", {}).get("batch_size", train_cfg.get("batch_size"))
    throughput = count * batch * context / interval if batch and context and interval > 0 else None
    exp.timing(run, "train" if finished is not None else "observed_train", path, step=step,
               seconds=round(interval, 6), throughput=throughput)


def configured_runs(exp, configs):
    for p in sorted(configs.glob("*.json")):
        if p.stem == "tiny_precision":
            continue
        if "model_configs" in read_json(p) or p.stem.startswith("classical_narrative_"):
            run = "test_run" if p.stem == "test" else p.stem
            entry = config_run(exp, run, p)
            add_checkpoints(entry, run_folder(run))


def logs_for(exp, group, configs):
    folder = Path("model_runs/logs") / group
    for p in sorted(folder.glob("*.log")):
        run = p.stem
        base = OOM_SUFFIX.sub("", run)
        config = configs.get("test" if base == "test_run" else base)
        if group == "data_type" and run in {"tiny_baseline_fp32", "tiny_baseline_fp16", "tiny_baseline_bf16"}:
            config = configs["tiny_precision"]
        if config is not None:
            read_train_log(exp, p, config)
    # The same control run belongs in each ablation comparison, with the original trace as provenance.
    if group in {"norm", "rope", "ffn"}:
        read_train_log(exp, Path("model_runs/logs/lr/baseline.log"), configs["baseline"])


def short_trials(experiments):
    """Reuse the recorded measurements for short runs, which have no per-step training log."""
    for group in ("batch", "lr", "norm"):
        exp = experiments[group]
        previous = {row["run"]: row for row in exp.index["runs"] if row["run"].startswith("short_")}
        for name, row in previous.items():
            exp.run(name, **{key: value for key, value in row.items() if key != "run"})
        for table in FIELDS:
            exp.writers[table].writerows(row for row in read_rows(group, table) if row["run"] in previous)


def supplement_history(experiments):
    """Carry earlier observations that were recovered from original run records."""
    for exp in experiments.values():
        for table in ("train_loss", "val_loss"):
            for row in read_rows(exp.group, table):
                if row["run"].startswith("short_"):
                    continue
                if row["source"] != "experiments/data/shared/runs.json":
                    continue
                if table == "val_loss" and row["protocol"] in {"archived_eval", "checkpoint_eval"}:
                    continue
                # A trace with a live log is parsed directly. The old CSV row duplicated it.
                entry = exp.runs.get(row["run"], {})
                if table == "train_loss" and entry.get("recorded_training_rows", 0):
                    continue
                exp.writers[table].writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/data")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    configs = {p.stem: p for p in Path("configs").glob("*/*.json")}
    with tempfile.TemporaryDirectory(prefix=".export-", dir=output) as temp:
        stage = Path(temp)
        with ExitStack() as stack:
            experiments = {}
            for group in GROUPS:
                dest = stage / group
                dest.mkdir()
                exp = experiments[group] = Experiment(group, dest, stack)
                configured_runs(exp, Path("configs") / group)
                logs_for(exp, group, configs)
            short_trials(experiments)
            import_archives(experiments)
            supplement_history(experiments)
            for exp in experiments.values():
                exp.save_index()
        owt_csv = stage / "owt/train_loss.csv"
        split_owt_train_loss(owt_csv, owt_csv.parent)
        owt_csv.unlink()
        for group in GROUPS:
            source = stage / group
            dest = output / group
            dest.mkdir(exist_ok=True)
            in_place = output == ROOT / "experiments/data"
            with locked_group(group) if in_place else nullcontext():
                if in_place:
                    saved = read_index(group)
                    index = read_json(source / "runs.json")
                    for key in ("reports", "source_catalog"):
                        index[key] = saved.get(key, {})
                    write_json(source / "runs.json", index)
                stale = [p for p in owt_train_loss_parts(dest) if not (source / p.name).is_file()] if group == "owt" else []
                for p in source.iterdir():
                    p.replace(dest / p.name)
                for p in stale:
                    p.unlink()
            print(f"{group}: {len(experiments[group].runs)} runs", flush=True)


if __name__ == "__main__":
    main()
