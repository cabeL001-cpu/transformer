import argparse
import tokenizer
from pathlib import Path

def main():
    # projects/MyLanguageModel/model/tokenizer/train.py
    #                 |                   |- runs/
    #                 |- datasets

    root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=root / "model/tokenizer/runs")
    runs_dir = parser.parse_args().runs_dir

    for corpus in ("TinyStoriesV2-GPT4-train.txt", "owt_train.txt"):
        if not (root / "datasets" / corpus).is_file():
            raise FileNotFoundError(root / "datasets" / corpus)

    for output in (runs_dir / "TinyStories", runs_dir / "Owt"):
        if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
            raise FileExistsError(f"Tokenizer output must be an empty directory: {output}")


    Tiny_story_tokenizer = tokenizer.Tokenizer(
                                    dataset_path = root / "datasets/TinyStoriesV2-GPT4-train.txt",
                                    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                                    max_vocab_size = 10000,
                                    special_tokens = ["<|endoftext|>"]
                                )

    (runs_dir / "TinyStories").mkdir(parents=True, exist_ok=True)
    Tiny_story_tokenizer.train(save_path = runs_dir / "TinyStories", num_chunks = 1000 , num_workers = 12)

    Tiny_story_tokenizer = tokenizer.Tokenizer(
                                    dataset_path = root / "datasets/owt_train.txt",
                                    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                                    max_vocab_size = 32000,
                                    special_tokens = ["<|endoftext|>"]
                                )

    (runs_dir / "Owt").mkdir(parents=True, exist_ok=True)
    Tiny_story_tokenizer.train(save_path = runs_dir / "Owt", num_chunks = 1000 , num_workers = 8)


if __name__ == '__main__':
    main()
