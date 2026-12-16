"""Adapters for the historical JSON, CSV and structured logs used by the experiment export."""
import csv
from datetime import datetime
import json
from pathlib import Path
import re

from experiment_store import read_rows, report as stored_report, has_report

DATA = Path("experiments/data")
LOGS = Path("model_runs/logs")
RUNS = Path("model_runs")
SHARED = DATA / "shared/runs.json"
CLASSICAL = DATA / "classical_chinese/runs.json"
PRECISION = DATA / "data_type/runs.json"
OWT = DATA / "owt/runs.json"
# Snapshot and segmented continuation reported in the old 40k/100k experiments.
OWT_ORIGINAL_STEP = 40000
OWT_CONTINUATION_STEP = 100000


def load(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def details(row, inherited=None):
    """Preserve recorded sampling settings and label fields without putting prose in parameters."""
    result = dict(inherited or {})
    aliases = {"T": "temperature", "p": "top_p", "k": "top_k", "n": "new_tokens", "pick": "selected"}
    fields = ("T", "p", "k", "n", "pick", "seed", "temperature", "top_p", "top_k", "max_new_tokens",
              "mode", "genre", "domain", "hints", "goal", "selected", "natural_stop", "ended_at_eos",
              "new_tokens", "first_token_max_probability", "inference_dtype")
    for key in fields:
        if key in row and row[key] is not None:
            result[aliases.get(key, key)] = row[key]
    return result


def emit_text(exp, run, row, source, *, step=None, checkpoint=None, params=None, prompt=None):
    params = details(row, params)
    prompt = row.get("prompt", row.get("opening", prompt))
    step = row.get("step", step)
    checkpoint = row.get("checkpoint", checkpoint)
    for field in ("text", "continuation", "plain", "plain_continuation", "no_hints_continuation"):
        if isinstance(row.get(field), str):
            extra = dict(params)
            if field.startswith("plain") or field == "no_hints_continuation":
                extra["mode"] = field
            exp.generation(run, prompt, row[field], source, parameters=extra, step=step, checkpoint=checkpoint)
    if row.get("seconds") is not None and ("text" in row or "continuation" in row):
        exp.timing(run, "generate", source, seconds=row["seconds"], step=step)
    for field in ("samples", "outputs", "cases", "tests", "candidates"):
        nested = row.get(field)
        if isinstance(nested, list):
            for i, item in enumerate(nested):
                if isinstance(item, dict):
                    tags = params | {"candidate_index": i} if field == "candidates" or ("pick" in row and field=="samples") else params
                    emit_text(exp, run, item, source, step=step, checkpoint=checkpoint, params=tags, prompt=prompt)


def historical(experiments):
    # The archived checkpoint observations are now retained in the common validation tables.
    groups_by_run = {run: [e for e in experiments.values() if run in e.runs]
                     for run in {name for e in experiments.values() for name in e.runs}}
    for group, exp in experiments.items():
        for row in read_rows(group, "val_loss"):
            if row["protocol"] not in {"archived_eval", "checkpoint_eval"}:
                continue
            exp.val(row["run"], int(row["step"]), float(row["loss"]), SHARED, row["protocol"],
                    context=int(row["context_length"]), windows=int(row["windows"]),
                    targets=int(row["target_tokens"]), checkpoint=row["checkpoint"] or None)
    for run, sample in stored_report("shared", "archived_validation")["generations"].items():
        text = sample["text"].removeprefix(sample["prompt"])
        for exp in groups_by_run.get(run, ()):
            emit_text(exp, run, sample | {"text": text}, SHARED)
    for group in ("tinystory", "owt", "rope"):
        exp = experiments[group]
        source = DATA / group / "runs.json"
        for row in stored_report(group, "generated_samples"):
            run = row.get("name", row.get("run"))
            check = row.get("checkpoint", f"model_runs/{run}/last.pt")
            defaults = {"seed":336,"max_new_tokens":256} if group != "rope" else None
            emit_text(exp, run, row, source, step=exp.runs.get(run,{}).get("last_recorded_step"),
                      checkpoint=check, params=defaults)


def precision(exp):
    src = PRECISION
    report = stored_report("data_type", "precision_results")
    width, windows = report["validation_context"], report["validation_windows"]
    for row in report["training"]:
        run = row["label"]
        entry = exp.run(run, training_dtype=row["dtype"], seed=report["seed"],
                        protocol_config="configs/data_type/tiny_precision.json")
        entry["status"] = "completed" if row["completed"] else "failed"
        exp.val(run, row["steps"], row.get("common_fp32_eval_loss"), src, "trained_weights_fp32_eval",
                context=width, windows=windows, checkpoint=row.get("optimizer_checkpoint"))
        exp.timing(run, "train_wall", src, seconds=row["elapsed_s"], step=row["steps"],
                   throughput=row.get("token_rate_wall"),
                   memory=row.get("peak", {}).get("reserved_gib", 0)*1024 or None)
        exp.timing(run, "train_active", src, seconds=row.get("training_loop_s"),
                   step=row["steps"], throughput=row.get("token_rate_active"))
    for row in report["inference"]:
        dtype = row["dtype"]
        run = f"shared_weights_inference_{dtype}"
        step = row["shared_checkpoint_step"]
        checkpoint = "model_runs/baseline/last.pt"
        exp.run(run, status="evaluated", config="configs/data_type/tiny_precision.json",
                parameters={"inference_dtype": dtype, "seed": report["seed"]}, checkpoints=[checkpoint])
        exp.val(run, step, row["native_validation_on_shared_weights"], src, "shared_weights_native_eval",
                context=width, windows=windows, checkpoint=checkpoint)
        exp.timing(run, "prefill_batch8_128", src, seconds=row["prefill_batch8_128_ms"]/1000,
                   throughput=row["prefill_token_s"], memory=row["allocated_gib"]*1024)
        exp.timing(run, "decode_64", src, seconds=row["decode_64_s"], throughput=row["decode_token_s"])
        for prompt, output in zip(report["prompt_texts"], row["samples"], strict=True):
            exp.generation(run, prompt, output, src, step=step, checkpoint=checkpoint,
                           parameters={"seed": report["seed"], "temperature": .8, "top_p": .9, "max_new_tokens": 80})
    src = PRECISION
    trained = stored_report("data_type", "trained_generations")
    for row in trained["rows"]:
        run = f"tiny_baseline_{row['training_dtype']}"
        checkpoint = f"model_runs/dec14_experiments/{run}/last.pt"
        emit_text(exp, run, row, src, checkpoint=checkpoint,
                  params={"inference_dtype": trained["inference_dtype"], "seed": trained["seed"]})


def domain_loss(exp, run, step, losses, source, protocol, *, context=None, windows=None, checkpoint=None):
    losses = losses if isinstance(losses, dict) else {None: losses}
    for domain, loss in losses.items():
        n = windows.get(domain) if isinstance(windows, dict) else windows
        exp.val(run, step, loss, source, protocol, domain=domain, context=context, windows=n, checkpoint=checkpoint)


def narrative_id(checkpoint):
    parent = Path(checkpoint).parent
    if parent.name == "classical_fp32":
        return "classical_fp32"
    return "classical_narrative_" + parent.name


def classical(exp):
    src = CLASSICAL
    report = stored_report("classical_chinese", "pretrain/evaluation")
    for tag, row in report["checkpoints"].items():
        checkpoint = f"model_runs/dec14_experiments/classical_fp32/{tag}.pt"
        exp.val("classical_fp32", row["step"], row["loss"], src, "independent_pretrain",
                context=report["eval_context"], windows=report["eval_windows"], checkpoint=checkpoint)
    for sample in report["samples"]:
        tag = report["chosen"]
        emit_text(exp, "classical_fp32", sample, src, step=report["checkpoints"][tag]["step"],
                  checkpoint=f"model_runs/dec14_experiments/classical_fp32/{tag}.pt",
                  params={"temperature": .8, "top_p": .9, "max_new_tokens": 80, "seed": 20261214})
    src = CLASSICAL
    for sample in stored_report("classical_chinese", "pretrain/topk_grid"):
        emit_text(exp, "classical_fp32", sample, src,
                  checkpoint="model_runs/dec14_experiments/classical_fp32/last.pt", params={"max_new_tokens": 64})
    src = RUNS / "dec14_experiments/classical_fp32/training_result.json"
    report = load(src)
    exp.timing("classical_fp32", "train_wall", src, seconds=report["elapsed_s"], step=report["steps"],
               throughput=report.get("token_rate_wall"), memory=report.get("peak", {}).get("reserved_gib", 0)*1024 or None)
    corpus = Path("datasets/classical_chinese/pretrain_corpus_manifest.json")
    stats = load(corpus)
    for phase,key in (("prepare_text", "preparation_seconds"),("bpe", "bpe_seconds")):
        exp.timing("classical_fp32", phase, corpus, seconds=stats.get(key))
    for split, seconds in stats.get("encoding_seconds", {}).items():
        exp.timing("classical_fp32", "tokenize_"+split, corpus, seconds=seconds)

    dev_counts = {d: len(v) for d,v in stored_report("classical_chinese", "narrative/dev_windows").items()}
    test_counts = {d: len(v) for d,v in stored_report("classical_chinese", "narrative/test_windows").items()}
    for phase in ("round1", "continuation", "expanded", "broad_replay"):
        run = f"classical_narrative_{phase}"
        path = RUNS / "dec14_classical_narrative" / phase / "training_result.json"
        report = load(path)
        peak = report.get("peak_gib", report.get("peak", {}).get("reserved_gib"))
        stage = exp.run(run, status="completed", last_recorded_step=report["steps"], measured=report)
        recipe = "recipes/" + run
        if has_report("classical_chinese", recipe):
            stage["recipe"] = stored_report("classical_chinese", recipe)
        stage["checkpoints"] = [str(p) for p in sorted(path.parent.glob("*.pt"))]
        exp.timing(run, "train", path, seconds=report["seconds"], step=report["steps"],
                   memory=peak*1024 if peak is not None else None, throughput=report.get("active_tokens_per_sec"))
        if phase == "round1":
            continue  # Its original log is directly parsed by the common exporter.
        log = LOGS / "classical_chinese" / f"{run}_driver.log"
        stage["logs"].append(str(log))
        previous = start = None
        with log.open(encoding="utf-8", errors="replace") as file:
            for line in file:
                match = re.match(r"^(CONT|EXPANDED)_(START|STEP) (.+)$", line)
                if not match:
                    continue
                tag, kind, value = match.groups()
                value = json.loads(value)
                at = datetime.fromisoformat(value["time"])
                if kind == "START":
                    start, previous = at, 0
                elif previous is not None:
                    step = value["step"]
                    exp.train(run, step, value["mean_loss"], log, (at-start).total_seconds(), step-previous)
                    previous = step
        for row in report.get("history", report.get("validations", [])):
            context = report["context"]
            supervised = phase == "continuation"
            domain_loss(exp, run, row["step"], row["loss"], path,
                        "conditioned_next_token_dev" if supervised else "raw_next_token_dev",
                        context=context, windows=dev_counts if supervised else sum(dev_counts.values()))

    for key in sorted(exp.index["reports"]):
        if not key.startswith("narrative/") or key.endswith("_windows"):
            continue
        src = CLASSICAL
        doc = stored_report("classical_chinese", key)
        if key == "narrative/pilot_generations":
            emit_text(exp, "classical_narrative_round1", {"step":doc["step"],"samples":doc["results"]}, src)
            continue
        rows = doc if isinstance(doc,list) else doc.get("rows", doc.get("results", doc.get("models", [])))
        for row in rows:
            checkpoint = row.get("checkpoint", row.get("path"))
            if not checkpoint:
                continue
            step = row.get("step")
            run = narrative_id(checkpoint)
            params = {k:doc[k] for k in ("temperature","top_p","max_new_tokens") if isinstance(doc,dict) and k in doc}
            emit_text(exp, run, row, src, step=step, checkpoint=checkpoint, params=params)
            exp.timing(run, "evaluate_generation", src, seconds=row.get("seconds"), step=step)
            for key,protocol in (("next_token_loss","independent_raw"),("independent_loss","independent_raw"),
                                 ("dev_loss","development_raw"),("loss","development_raw")):
                if key not in row:
                    continue
                test = protocol=="independent_raw"
                size = 128 if test else (doc.get("window_context",256) if isinstance(doc,dict) else 256)
                domain_loss(exp, run, step, row[key], src, protocol, checkpoint=checkpoint,
                            context=size, windows=test_counts if test else dev_counts)
    exp.run("qwen_cancelled", status="cancelled_before_training",
            logs=[str(LOGS/"classical_chinese/classical_narrative_qwen_cancelled/driver.log")],
            parameters={"official_base":"Qwen3-4B-Instruct-2507", "objective":"raw next-token continuation"})


def training_owt(exp):
    src = OWT
    initial = stored_report("owt", "owt_continue_512_evaluation")
    run = initial["run"]
    exp.timing(run, "train_wall", src, seconds=initial["elapsed_seconds"], step=OWT_CONTINUATION_STEP,
               throughput=initial["new_training_tokens"]/initial["elapsed_seconds"])
    for protocol, row in initial["protocols"].items():
        for phase, step in (("start", OWT_ORIGINAL_STEP), ("finish", OWT_CONTINUATION_STEP)):
            exp.val(run, step, row[phase+"_loss"], src, protocol, context=row["context_length"], windows=row["windows"])
    src = OWT
    report = stored_report("owt", "owt_resume_selection")
    for row in report["candidates"]:
        exp.val("owt_final", row["step"], row["selection_loss"], src, "resume_selection",
                context=report["context_length"], windows=report["windows"], checkpoint=row["checkpoint"])
    for path in sorted((LOGS / "owt").glob("owt_scratch*schedule*.log")):
        name = path.name.split("_schedule_",1)[0]
        if name not in exp.runs:
            continue
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("INDEPENDENT_VALIDATION "):
                    row = json.loads(line.split(" ",1)[1])
                    for tag in ("last", "best"):
                        checkpoint = row.get(f"{tag}_checkpoint") or f"model_runs/{name}/{tag}.pt"
                        exp.val(name,row[tag+"_step"],row[tag+"_loss"],path,"independent_512",
                                context=row["context"],windows=row["windows"],checkpoint=checkpoint)
                elif line.startswith("TRAINING_COMPLETE "):
                    row = json.loads(line.split(" ",1)[1])
                    exp.timing(name,"train_wall",path,step=row["target"],
                               seconds=row.get("gpu_run_seconds"),throughput=row.get("tokens_per_second"))
                elif line.startswith("CONTEXT_PROBE_COMPLETE "):
                    row = json.loads(line.split(" ",1)[1])
                    exp.timing(name,"context_probe",path,step=550500,seconds=row.get("seconds"),
                               throughput=row.get("tokens_per_second"),
                               memory=row["reserved_gib"]*1024 if "reserved_gib" in row else None)
    base = RUNS / "dec16_final"
    src = base / "result.json"
    report = load(src)
    for checkpoint, protocols in report["scores"].items():
        path = Path(checkpoint)
        name = path.parent.name
        if name == "dec16_final":
            name = f"dec16_final_{path.stem}"
            exp.run(name, status="evaluated", parameters={"method": "checkpoint_average",
                    "variant": path.stem}, checkpoints=[checkpoint] if path.is_file() else [])
        known = exp.runs.get(name, {})
        step = known.get("last_recorded_step") if path.name=="last.pt" else None
        for n, loss in protocols.items():
            exp.val(name,step,loss,src,f"independent_dec16_{n}",context=report["context"],
                    windows=int(n),checkpoint=checkpoint)
    source = base / "events.jsonl"
    with source.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item.get("event") == "stage_metrics":
                exp.timing(item["run"], "train_tail", source, step=item.get("step"),
                           throughput=item.get("tokens_s"))

    live_continuation(exp)


def live_continuation(exp):
    run = "dec16_plus5h"
    folder = RUNS / run
    log = LOGS / "owt" / "dec16_plus5h.log"
    if not log.is_file():
        log = folder / "run.log"
    if not log.is_file():
        return
    config_path = folder / "config.json"
    config = load(config_path) if config_path.is_file() else stored_report("owt", "recipes/dec16_plus5h")
    trained_path, result_path = folder/"trained.json", folder/"result.json"
    result = load(result_path) if result_path.is_file() else None
    trained = load(trained_path) if trained_path.is_file() else None
    try:
        pid = int((folder / "pid").read_text())
        cmdline = (Path("/proc") / str(pid) / "cmdline").read_bytes()
        active = b"dec16_plus5h/runner.py" in cmdline or b"owt/dec16_plus5h.py" in cmdline
    except (OSError, ValueError):
        active = False
    if result:
        status = "completed" if result.get("evaluated_all") else "completed_partial_eval"
    elif active:
        status = "evaluating" if trained else "in_progress"
    else:
        status = "trained_without_final_eval" if trained else "interrupted"
    entry = exp.run(run, status=status, recipe=config, logs=[str(log)])
    entry["checkpoints"] = [str(p) for p in (folder/"best.pt",folder/"latest.pt",folder/"last.pt") if p.is_file()]
    width = config["train_configs"]["context_length"]
    windows = len(config["train_configs"]["valid_starts"])
    first_time = final = None
    validation = re.compile(r"^(\d+(?:\.\d+)?) validation (\d+) (\S+)$")
    with log.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            # The runner can append while an export is reading the file.
            if not line.endswith("\n"):
                continue
            if line.startswith("status "):
                row = json.loads(line.split(" ",1)[1])
                time = datetime.fromisoformat(row["time"])
                if first_time is None:
                    first_time = time
                elapsed = (time-first_time).total_seconds()
                exp.train(run,row["step"],row["mean_train_loss"],log,elapsed,row["mean_steps"])
                final = row
            elif match := validation.fullmatch(line.rstrip()):
                elapsed = float(match[1])-first_time.timestamp() if first_time is not None else None
                exp.val(run,int(match[2]),float(match[3]),log,"fixed_training",
                        context=width,windows=windows,seconds=elapsed)
    if final:
        entry["last_recorded_step"] = final["step"]
        entry["observed_at"] = final["time"]
        exp.timing(run,"train" if trained else "observed_train",trained_path if trained else log,
                   step=trained["step"] if trained else final["step"],
                   seconds=trained["elapsed"] if trained else elapsed,throughput=final["tokens_sec"],memory=final["peak_mib"])
    if trained:
        entry["final_training_step"] = trained["step"]
        entry["measured"] = trained
        exp.val(run,trained["step"],trained["valid128"],trained_path,"fixed_training",
                context=width,windows=windows,checkpoint=str(folder/"last.pt"))
    if result:
        entry["final_evaluation"] = result | {"context_length": width, "protocol": "independent_dec16_4096"}
        if trained:
            eval_wall = (datetime.fromisoformat(result["time"]) - datetime.fromisoformat(trained["time"])).total_seconds()
            exp.timing(run, "final_eval_wall", result_path, step=trained["step"], seconds=eval_wall)
        for checkpoint, loss in result["scores"].items():
            own = Path(checkpoint).parent == folder
            name = run if own else Path(checkpoint).parent.name
            step = ((trained["best_step"] if checkpoint.endswith("best.pt") else trained["step"])
                    if own and trained else exp.runs.get(name,{}).get("last_recorded_step"))
            exp.val(name,step,loss,result_path,"independent_dec16_4096",
                    context=width,windows=result["windows"],checkpoint=checkpoint)


def tokenizer_metrics(exp):
    path = DATA / "tinystory/runs.json"
    report = stored_report("tinystory", "memory")
    name = "tinystory_bpe"
    exp.run(name,status="completed",parameters=dict(measured=report,workers=12,chunks=1000,vocab_size=10000),
            logs=["model/tokenizer/runs/tiny_report15_train.log"])
    exp.timing(name,"bpe_peak_rss",path,memory=report["peak_rss_KiB"]/1024)
    exp.timing(name,"bpe_peak_pss",path,memory=report["peak_pss_KiB"]/1024)


def import_archives(experiments):
    historical(experiments)
    precision(experiments["data_type"])
    classical(experiments["classical_chinese"])
    training_owt(experiments["owt"])
    tokenizer_metrics(experiments["tinystory"])
