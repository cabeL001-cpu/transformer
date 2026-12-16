"""Run a short batch, learning-rate or normalization experiment from a standard config."""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "model"), str(ROOT / "experiments/scripts")]
from experiment_store import replace_series
from export_results import FIELDS
from inference import eval_model
from loss import cross_entropy
from optimizer import AdamW, gradient_clipping, learning_rate_schedule
from train_tools import data_loader
from transformer import LanguageModel

GROUPS = ("batch", "lr", "norm")
DATA = ROOT / "model/tokenizer/runs/TinyStories"
SEED = 336


def execute(config_path, group, device):
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    model_cfg, opt_cfg, train_cfg = (config[k] for k in ("model_configs", "optimizer_configs", "train_configs"))
    width, batch = train_cfg["context_length"], train_cfg["batch_size"]
    steps, starts = train_cfg["max_iteration"], train_cfg["valid_starts"]
    run = config_path.stem
    source = str(Path(__file__).resolve().relative_to(ROOT))
    train_data = np.load(DATA / "train_splits/TinyStoriesV2-GPT4-train.npy", mmap_mode="r")
    valid_data = DATA / "valid_splits/TinyStoriesV2-GPT4-valid.npy"
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    rows = {name: [] for name in FIELDS}
    remove_output_norm = group == "norm" and run.startswith("short_none")
    status = "completed"
    step = 0
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        model = LanguageModel(**model_cfg, device=device, dtype=torch.float32)
        if remove_output_norm:
            # The all-RMSNorm sweep includes the output norm as well as the transformer blocks.
            model.norm = torch.nn.Identity()
        opt = AdamW(model.parameters(), opt_cfg["alpha"], opt_cfg["beta1"], opt_cfg["beta2"],
                    opt_cfg["eps"], opt_cfg["lamda"])
        start = time.perf_counter()
        model.train()
        for iteration in range(steps):
            tokens, labels = data_loader(train_data, batch, width, device, rng)
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(model(tokens), labels)
            value = loss.item()
            step = iteration + 1
            if math.isfinite(value):
                loss.backward()
                gradient_clipping(model.parameters(), opt_cfg["max_norm"], opt_cfg["grad_eps"])
                opt.param_groups[0]["alpha"] = learning_rate_schedule(
                    iteration, opt_cfg["alpha_max"], opt_cfg["alpha_min"], opt_cfg["T_w"], opt_cfg["T_c"]
                )
                opt.step()
                if step == 1 or step % 10 == 0 or step == steps:
                    score = float(eval_model(model, valid_data, width, starts))
                    rows["val_loss"].append(dict(run=run, step=step, loss=score, protocol="fixed_short_sweep",
                        context_length=width, windows=len(starts), target_tokens=len(starts)*width,
                        elapsed_seconds=time.perf_counter()-start, source=source))
                    model.train()
            elapsed = time.perf_counter()-start
            rows["train_loss"].append(dict(run=run, step=step, loss=value, elapsed_seconds=elapsed,
                                          recorded_steps=1, source=source))
            if not math.isfinite(value):
                status = "diverged"
                break
    except torch.cuda.OutOfMemoryError:
        status = "oom"
    elapsed = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    rows["timing"].append(dict(run=run,phase="train_short_sweep",step=step,seconds=elapsed,
                               tokens_per_second=step*batch*width/elapsed if step else None,peak_mib=peak,source=source))
    entry = dict(run=run, dataset="TinyStories", status=status, config=str(config_path.relative_to(ROOT)),
                 parameters=config, last_recorded_step=step, logs=[], checkpoints=[],
                 recipe={"seed":SEED,"remove_output_norm":remove_output_norm})
    replace_series(group, run, {k:(FIELDS[k],v) for k,v in rows.items()}, entry)
    print(run, status, step, flush=True)


def main(default_group="batch"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default=default_group)
    parser.add_argument("--run", action="append", help="Limit to specific config names without the suffix")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    configs = {p.stem:p for p in (ROOT / "configs" / args.group).glob("short_*.json")}
    runs = args.run or sorted(configs)
    if not runs or not set(runs) <= configs.keys():
        parser.error("Choose existing short_ configuration names from the experiment folder.")
    if args.dry_run:
        for name in runs:
            print(configs[name].relative_to(ROOT))
        return
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(.24, device)
    for name in runs:
        execute(configs[name], args.group, device)
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
