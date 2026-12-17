import argparse
import numpy as np
import os
from tokenizer.tokenizer import Tokenizer, find_chunk_boundaries
from pathlib import Path
import multiprocessing as mp
import time


_w = {}

def _worker_init(text_path: Path, PAT: str, max_vocab_size: int, special_tokens: list[str], vocab_path: Path, merge_rules_path: Path):
    _w["tokenizer"] = Tokenizer(    dataset_path = None,
                                    PAT = PAT,
                                    max_vocab_size = max_vocab_size,
                                    special_tokens = special_tokens,
                                    vocab_path = vocab_path,
                                    merge_rules_path = merge_rules_path,
                                )
    _w["path"] = text_path

def _encode_chunk(args):
    start, end, idx, write_dir = args
    token_num = 0
    write_path = write_dir / ("tmp/" + str(idx) + ".bin")
    with open(_w["path"], 'rb') as file:
        file.seek(start)
        text = file.read(end - start).decode("utf-8", errors="ignore")
        IDs = np.array(_w["tokenizer"].encode(text), dtype = np.uint16)
        IDs.tofile(write_path)
        token_num = len(IDs)
    print(f"{time.time()}: 处理第 {idx} 片，共 {token_num} 个tokens，写入{write_path}")
    return idx, token_num

def chunk_and_encode(   text_path: Path, write_dir: Path,
                        PAT: str,
                        max_vocab_size: int,
                        special_tokens: list[str],
                        vocab_path: Path,
                        merge_rules_path: Path,
                        num_chunks: int, num_workers: int) -> None:
    """
    将text_path中的内容分词，将np.ndarray格式的IDs数组以npy文件保存在write_dir
    输入：
    text_path: Path, write_dir: Path,
    PAT: str,
    max_vocab_size: int,
    special_tokens: list[str],
    vocab_path: Path,
    merge_rules_path: Path,
    num_chunks: int, num_workers: int
    """
    assert "<|endoftext|>" in special_tokens
    assert text_path.is_file() and write_dir.is_dir() and not any(write_dir.iterdir())

    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
    with open(text_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

    ranges = [(boundaries[i], boundaries[i+1], i, write_dir) for i in range(len(boundaries) -1)]
    assert ranges

    total_tokens = 0
    print(f"{time.time()}: 开始分片处理...")
    (write_dir / "tmp").mkdir()
    with ctx.Pool(processes=num_workers, initializer=_worker_init, initargs=(text_path, PAT, max_vocab_size, special_tokens, vocab_path, merge_rules_path)) as pool:
        for idx, cnt in pool.map(_encode_chunk, ranges, chunksize=1):
            total_tokens += cnt

    dataset_name = text_path.stem
    IDs = np.lib.format.open_memmap(write_dir / (dataset_name + ".npy"), mode='w+', dtype=np.uint16, shape=(total_tokens, ))

    print(f"{time.time()}: 开始拼接...")
    ptr = 0
    for file in sorted((write_dir / "tmp").iterdir(), key = lambda t : int(t.stem)):
        pile = np.fromfile(file, dtype = np.uint16)
        IDs[ptr:ptr + len(pile)] = pile
        ptr += len(pile)
        os.remove(file)
        print(f"{time.time()}: 拼接并删除{file.stem}")

    print(f"{time.time()}: 分词完成，结果：{write_dir / (dataset_name + ".npy")}")
    IDs.flush()
    del IDs

def main():
    # root -   datasets/
    #      -   model/ - tokenizer/
    #             |          |
    #             |         runs/
    #             |          | - Owt/
    #             |          | - TinyStories/
    #         data_processed.py(this file)

    model_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=model_dir / "tokenizer/runs")
    tokenizer_dir = parser.parse_args().runs_dir
    dataset_dir = model_dir.parent / "datasets"

    for filename in ("TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt", "owt_train.txt", "owt_valid.txt"):
        if not (dataset_dir / filename).is_file():
            raise FileNotFoundError(dataset_dir / filename)

    for name in ("TinyStories", "Owt"):
        for filename in ("vocab.csv", "merge_rules.txt"):
            path = tokenizer_dir / name / filename
            if not path.is_file():
                raise FileNotFoundError(path)
        for split in ("train_splits", "valid_splits"):
            output = tokenizer_dir / name / split
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"Tokenized split already exists: {output}")

    (tokenizer_dir / "TinyStories/train_splits").mkdir()
    chunk_and_encode(   text_path = dataset_dir / "TinyStoriesV2-GPT4-train.txt", write_dir = tokenizer_dir / "TinyStories/train_splits",
                        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                        max_vocab_size = 10000,
                        special_tokens = ["<|endoftext|>"],
                        vocab_path = tokenizer_dir / "TinyStories/vocab.csv",
                        merge_rules_path = tokenizer_dir / "TinyStories/merge_rules.txt",
                        num_chunks = 1000, num_workers = 4)
    (tokenizer_dir / "TinyStories/valid_splits").mkdir()
    chunk_and_encode(   text_path = dataset_dir / "TinyStoriesV2-GPT4-valid.txt", write_dir = tokenizer_dir / "TinyStories/valid_splits",
                        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                        max_vocab_size = 10000,
                        special_tokens = ["<|endoftext|>"],
                        vocab_path = tokenizer_dir / "TinyStories/vocab.csv",
                        merge_rules_path = tokenizer_dir / "TinyStories/merge_rules.txt",
                        num_chunks = 1000, num_workers = 4)
    (tokenizer_dir / "Owt/train_splits").mkdir()
    chunk_and_encode(   text_path = dataset_dir / "owt_train.txt", write_dir = tokenizer_dir / "Owt/train_splits",
                        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                        max_vocab_size = 32000,
                        special_tokens = ["<|endoftext|>"],
                        vocab_path = tokenizer_dir / "Owt/vocab.csv",
                        merge_rules_path = tokenizer_dir / "Owt/merge_rules.txt",
                        num_chunks = 1000, num_workers = 4)
    (tokenizer_dir / "Owt/valid_splits").mkdir()
    chunk_and_encode(   text_path = dataset_dir / "owt_valid.txt", write_dir = tokenizer_dir / "Owt/valid_splits",
                        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                        max_vocab_size = 32000,
                        special_tokens = ["<|endoftext|>"],
                        vocab_path = tokenizer_dir / "Owt/vocab.csv",
                        merge_rules_path = tokenizer_dir / "Owt/merge_rules.txt",
                        num_chunks = 1000, num_workers = 4)



if __name__ == "__main__":
    main()
