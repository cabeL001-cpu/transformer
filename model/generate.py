from inference import naive_decode
from transformer import LanguageModel
from tokenizer.tokenizer import Tokenizer
from train_tools import load_checkpoint
import time
from pathlib import Path
import argparse
import torch
import json

def load_tokenizer(config: Path) -> Tokenizer:
    """
    根据配置加载分词器
    输入
    config: Path，分词器配置，必须为json文件，包含下述参数
    PAT,
    max_vocab_size,
    special_tokens,
    vocab_path,
    merge_rules_path,
    """
    with open(config, mode = 'r') as json_file:
        configs: dict = json.load(json_file)
    tokenizer = Tokenizer(      dataset_path = None,
                                PAT = configs['PAT'],
                                max_vocab_size = configs['max_vocab_size'],
                                special_tokens = configs['special_tokens'],
                                vocab_path = configs['vocab_path'],
                                merge_rules_path = configs['merge_rules_path'],
                                )

    return tokenizer


def load_model(model_path: Path, config: Path, device, dtype) -> LanguageModel:
    """
    根据模型文件与配置加载模型
    输入
    model_path: Path, 模型检查点路径，必须为pt文件
    config: Path, 模型配置，必须为json文件, 必须包含"model_configs"字段，其中包含以下内容，参数名即键名
            vocab_size: int,
            max_context_length: int,
            num_layers: int,
            d_model: int,
            num_heads: int,
            d_ff: int,
            eps: float,
            theta: float,
    """
    with open(config, mode = 'r') as json_file:
        configs: dict = json.load(json_file)

    model_configs = configs['model_configs']
    MyModel = LanguageModel(vocab_size = model_configs['vocab_size'],
                          max_context_length = model_configs['max_context_length'],
                          num_layers = model_configs['num_layers'],
                          d_model = model_configs['d_model'],
                          num_heads = model_configs['num_heads'],
                          d_ff = model_configs['d_ff'],
                          eps = model_configs['eps'],
                          rope = model_configs['rope'],
                          theta = model_configs['theta'],
                          norm_mode = model_configs['norm_mode'],
                          ffn = model_configs['ffn'],
                          device = device,
                          dtype = dtype,
                        )
    load_checkpoint(model_path, MyModel)
    return MyModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path,
                        help="模型文件路径，必须为pt文件")
    parser.add_argument("--model_config", type=Path,
                        help="模型配置，必须为json文件")
    parser.add_argument("--tokenizer_config", type=Path,
                        help="分词器配置，必须为json文件")
    parser.add_argument("--temperature", type=float, default=1,
                        help="解码温度，可选")
    parser.add_argument("--top_k", type=float, default=0.5,
                        help="top-k阈值")
    parser.add_argument("--max_tokens", type=int, default=256,
                        help="最大tokens数，可选")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机数种子，可选")
    parser.add_argument("--dtype", type=str, default=None,
                        help="推理数据格式，fp32/fp16/bf16，可选")
    parser.add_argument("--device", type=torch.device, default=None,
                        help="推理设备，可选")

    args = parser.parse_args()

    type_convert = {
        "fp32" : torch.float32,
        "fp16" : torch.float16,
        "bf16" : torch.bfloat16,
        None : None,
    }
    print("加载模型与分词器...")
    last = time.time()
    MyModel = load_model(args.model, args.model_config, args.device, type_convert[args.dtype])
    MyTokenizer = load_tokenizer(args.tokenizer_config)
    print(f"用时 {time.time() - last}")

    while 1:
        prompt = input("propmt: ")
        last = time.time()
        output = naive_decode(MyTokenizer, MyModel, args.temperature, prompt, args.top_k, args.max_tokens, args.seed)
        last = time.time() - last
        print("out: " + output)
        print(f"用时 {last}")

if __name__ == "__main__":
    main()