import torch
import numpy as np
from transformer import LanguageModel
from pathlib import Path
from loss import cross_entropy
from tokenizer.tokenizer import Tokenizer
from layers import softmax
import time


def naive_decode(MyTokenizer: Tokenizer, Mymodel: LanguageModel, temperature: float, prompt: str, k: float, max_tokens = 256, seed = None) -> str:
    """
    自回归解码，没有KV cache
    输入
    MyTokenizer: Tokenizer, 分词器对象
    Mymodel: LanguageModel, 模型
    temperature: float,
    prompt: str,
    k: float,
    max_tokens = 256,
    seed = None,
    """
    max_seq_len = 10**10
    if Mymodel.rope is not None:
        max_seq_len = Mymodel.rope.max_seq_len
    assert 0 < k < 1 and prompt is not None and prompt != "" and temperature > 0
    assert Mymodel.rope is None or max_seq_len >= max_tokens


    device = Mymodel.norm.weight.device

    gen = torch.Generator(device)
    if seed is not None:
        gen.manual_seed(seed)
    Mymodel.eval()
    with torch.inference_mode():

        # 分词
        IDs: list[int] = MyTokenizer.encode(prompt)
        IDs = torch.tensor(IDs, device = device, dtype = torch.int64)# [seq_len]

        assert len(IDs) < max_seq_len

        out_ids = []
        eof_id = MyTokenizer.reverse_vocab[b"<|endoftext|>"]
        # 开始自回归推理
        while True:
            if len(out_ids) >= max_tokens or len(IDs) >= max_seq_len:
                break
            logits = Mymodel.forward(IDs)[-1, : ]# [1, vocab_size]
            p = softmax(logits, dim = -1, t = temperature)
            p, old_index = torch.sort(p, dim = -1, descending = True)
            if p[0] >= k:
                next_id = old_index[0].reshape(1,)
            else:
                p_sum = torch.cumsum(p, dim = -1)
                p = torch.where((p_sum - p) < k, p, 0)
                p = p / p.sum()
                new_index = torch.multinomial(p, num_samples = 1, generator = gen)
                next_id = old_index[new_index]

            if next_id == eof_id:
                break

            out_ids.append(next_id.item())
            IDs = torch.cat([IDs, next_id])

    return(MyTokenizer.decode(out_ids))


def eval_model(Mymodel: LanguageModel, valid_dataset: Path, seq_length: int, starts: list[int]) -> float:
    """
    在验证集上按给定的starts序号计算loss
    Mymodel: LanguageModel, 模型
    valid_dataset: Path, 数据集路径，必须为npy文件
    seq_length: int, 抽取序列的长度
    starts: list[int], 抽取的序号，升序排列
    """
    assert len(starts) != 0 and seq_length > 0
    state = Mymodel.training
    try:
        Mymodel.eval()
        with torch.inference_mode():
            x = np.load(valid_dataset, mmap_mode='r')
            total_length = x.shape[-1]
            batch_size = len(starts)
            device = next(Mymodel.parameters()).device

            assert max(starts) + seq_length < x.shape[-1] and 0 <= min(starts)
            assert Mymodel.rope is None or seq_length <= Mymodel.rope.max_seq_len
            samples = np.empty((1, seq_length), dtype = np.int64)
            labels = np.empty((1, seq_length), dtype = np.int64)

            loss = 0
            for i in range(batch_size):
                start = starts[i]
                samples = x[start : start + seq_length]
                labels = x[start + 1 : start + seq_length + 1]

                samples = torch.as_tensor(samples, device = device, dtype = torch.long)
                labels = torch.as_tensor(labels, device = device, dtype = torch.long)

                # 前向传播

                logits = Mymodel(samples)

                # 计算损失
                loss += cross_entropy(logits, labels).item()
    finally:
        Mymodel.train(state)

    return loss / batch_size
