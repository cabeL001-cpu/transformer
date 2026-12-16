"""Generate text with the baseline and no_rope last checkpoints."""

import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import save_report

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "model"))

import torch  # noqa: E402
from generate import load_model, load_tokenizer  # noqa: E402
from inference import naive_decode  # noqa: E402

PROMPT = "He was an old man who fished alone"
RUNS = ["baseline", "no_rope"]


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(ROOT / "model/tokenizer/configs/tiny_story.json")
    rows = []
    for run in RUNS:
        model = load_model(ROOT / f"model_runs/{run}/last.pt",
                           ROOT / f"configs/{'lr' if run == 'baseline' else 'rope'}/{run}.json", device, None)
        text = naive_decode(tokenizer, model, 1.0, PROMPT, 0.5,
                            max_tokens=256, seed=42)
        rows.append(dict(run=run, prompt=PROMPT, text=text, checkpoint=f"model_runs/{run}/last.pt",
                         temperature=1.0, top_p=0.5, max_new_tokens=256, seed=42))
        print(PROMPT + text)
    save_report("rope", "generated_samples", rows)


if __name__ == "__main__":
    main()
