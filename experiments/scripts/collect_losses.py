"""Refresh collected losses, with optional checkpoint evaluation on the original fixed windows."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from experiment_store import ROOT, locked_group, read_index, read_rows, report
from export_results import FIELDS, GROUPS, read_json


def measure(device):
    # This path only loads models when explicitly requested.
    sys.path.insert(0, str(ROOT / "model"))
    import torch
    from inference import eval_model
    from transformer import LanguageModel

    archive = report("shared", "archived_validation")
    windows = archive["validation_windows"]
    vocab_dataset = {10000: "TinyStories", 32000: "Owt"}
    names = set(archive["reports"]) | {"test_run", "no_norm_lr_0005", "tiny_final", "owt_final"}
    for name in sorted(names):
        config_name = "test" if name == "test_run" else name
        config_path, = (ROOT / "configs").glob(f"*/{config_name}.json")
        config = read_json(config_path)
        window = windows[vocab_dataset[config["model_configs"]["vocab_size"]]]
        native = config["train_configs"]["context_length"]
        starts = config["train_configs"]["valid_starts"]
        if starts != window["starts"]:
            raise ValueError(f"{name}: starts differ from the historical fixed windows")
        checkpoints = sorted((ROOT / "model_runs" / name).glob("*.pt"))
        if not checkpoints:
            continue
        model = LanguageModel(**config["model_configs"], device=device, dtype=torch.float32)
        for path in checkpoints:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            step = state["iteration"]
            model.load_state_dict(state["model_state"])
            del state
            for width in sorted({native, window["context"]}):
                loss = float(eval_model(model, ROOT / window["path"], width, starts))
                yield dict(run=name, step=step, loss=loss, protocol="checkpoint_eval", context_length=width,
                           windows=len(starts), target_tokens=len(starts)*width, checkpoint=str(path.relative_to(ROOT)),
                           source="experiments/scripts/collect_losses.py")
            print(f"{name}/{path.name} evaluated", flush=True)


def save_measurements(rows):
    for group in GROUPS:
        names = {row["run"] for row in read_index(group)["runs"]}
        selected = [row for row in rows if row["run"] in names]
        if not selected:
            continue
        keys = {(row["run"], row["checkpoint"], str(row["context_length"])) for row in selected}
        with locked_group(group) as directory:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=directory,
                                             delete=False) as file:
                temp = Path(file.name)
                writer = csv.DictWriter(file, fieldnames=FIELDS["val_loss"])
                writer.writeheader()
                for old in read_rows(group, "val_loss"):
                    key = (old["run"], old["checkpoint"], old["context_length"])
                    if old["protocol"] != "checkpoint_eval" or key not in keys:
                        writer.writerow(old)
                writer.writerows(selected)
            temp.chmod(0o664)
            temp.replace(directory / "val_loss.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--recheck-checkpoints", action="store_true", help="Run the historical fixed-window evaluation")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/data")
    args = parser.parse_args()
    if args.recheck_checkpoints:
        save_measurements(list(measure(args.device)))
    subprocess.run([sys.executable, "-B", str(ROOT / "experiments/scripts/export_results.py"),
                    "--output", str(args.output_dir.resolve())], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
