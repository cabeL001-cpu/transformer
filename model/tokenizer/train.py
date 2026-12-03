import tokenizer
from pathlib import Path

def main():
    # projects/MyLanguageModel/model/tokenizer/train.py
    #                 |                   |- runs/
    #                 |- dataset

    root = Path(__file__).resolve().parents[2]


    Tiny_story_tokenizer = tokenizer.Tokenizer(
                                    dataset_path = root / "dataset/TinyStoriesV2-GPT4-train.txt",
                                    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                                    max_vocab_size = 10000,
                                    special_tokens = ["<|endoftext|>"]
                                )

    Tiny_story_tokenizer.train(save_path = root / "model/tokenizer/runs/TinyStories", num_chunks = 1000 , num_workers = 12)

    Tiny_story_tokenizer = tokenizer.Tokenizer(
                                    dataset_path = root / "dataset/owt_train.txt",
                                    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                                    max_vocab_size = 32000,
                                    special_tokens = ["<|endoftext|>"]
                                )

    Tiny_story_tokenizer.train(save_path = root / "model/tokenizer/runs/Owt", num_chunks = 1000 , num_workers = 8)


if __name__ == '__main__':
    main()