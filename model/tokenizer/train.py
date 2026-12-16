import argparse
from pathlib import Path

import tokenizer


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    # Both tokenizers write into their own subdirectories under runs_dir.
    parser.add_argument("--runs-dir", type=Path, default=root / "model/tokenizer/runs")
    runs_dir = parser.parse_args().runs_dir
    datasets = [
        ("TinyStories", "TinyStoriesV2-GPT4-train.txt", 10000, 12),
        ("Owt", "owt_train.txt", 32000, 8),
    ]

    for name, filename, _, _ in datasets:
        corpus = root / "datasets" / filename
        if not corpus.is_file():
            raise FileNotFoundError(corpus)
        output = runs_dir / name
        if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
            raise FileExistsError(f"Tokenizer output must be an empty directory: {output}")

    for name, filename, vocab_size, workers in datasets:
        output = runs_dir / name
        output.mkdir(parents=True, exist_ok=True)
        model = tokenizer.Tokenizer(
            dataset_path=root / "datasets" / filename,
            PAT=r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            max_vocab_size=vocab_size,
            special_tokens=["<|endoftext|>"],
        )
        model.train(save_path=output, num_chunks=1000, num_workers=workers)


if __name__ == "__main__":
    main()
