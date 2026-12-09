import torch
import train_tools
import numpy as np
import argparse
import json
import time
from transformer import LanguageModel
import optimizer
from optimizer import SGD, AdamW
from pathlib import Path
from loss import cross_entropy
from inference import eval_model

def train_model(train_data_path: Path,
                valid_data_path: Path,
                save_dir: Path,
                model_configs: dict,
                optimizer_configs: dict,
                train_configs: dict,
                device = None,
                dtype = None,
                optimizer_choice: str = 'Adam',
                check_point: Path = None,
                seed: int = None
                ):
    """
    训练LM
    输入
    train_data_path: Path, 训练数据路径，已经被分词的token id 序列组成的npy文件
    valid_data_path: Path, 验证集路径，已经被分词的token id 序列组成的npy文件
    save_dir: Path, 模型检查点保存路径
    model_configs: dict, 包含构造LM的各参数的字典，必须包含下述参数，参数名即键名
                        vocab_size: int,
                        max_context_length: int,
                        num_layers: int,
                        d_model: int,
                        num_heads: int,
                        d_ff: int,
                        eps: float,
                        theta: float,
    optimizer_configs: dict), 包含构造优化器的各个参数，若优化器是SGD，必须包含'lr'，若优化器是Adam，必须包含下述参数，参数名即键名
                        alpha: float,
                        beta1: float,
                        beta2: float,
                        eps: float,
                        lamda: float,

                        optional:
                        alpha_max: float,
                        alpha_min: float,
                        T_w: int,
                        T_c: int
                        max_norm,
                        grad_eps,
    train_configs: dict, 包含训练需要的参数，必须包含下述参数，参数名即键名
                        max_iteration: int,
                        batch_size: int,
                        context_length: int,
                        valid_starts: list[int],
    device = None, 模型与优化器所处的设备
    dtype = None, 模型的参数精度
    check_point: Path = None, 如有，从该路径加载模型进行训练
    optimizer_choice: str = 'Adam', 输入必须为'Adam'或'SGD'，据此选择优化器
    seed: int = None, 随机数种子
    """
    print(f"配置：")
    print("model_configs")
    print(model_configs)
    print("optimizer_configs")
    print(optimizer_configs)
    print("train_configs")
    print(train_configs)

    assert model_configs['max_context_length'] >= train_configs['context_length']
    assert optimizer_choice == 'Adam' or optimizer_choice == 'SGD'

    if(not save_dir.is_dir() or any(save_dir.iterdir())):
        print("保存路径非空或不是文件夹")
        raise RuntimeError

    print(f"{time.time()}: 开始")

    # 构造模型与优化器
    print(f"{time.time()}: 构造模型与优化器...")
    if seed is not None:
        # 设置模型参数初始化的随机数种子
        torch.manual_seed(seed)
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
    if optimizer_choice == 'SGD':
        MyOptimizer = SGD(MyModel.parameters(), optimizer_configs['lr'])
    else:
        MyOptimizer = AdamW(MyModel.parameters(), optimizer_configs['alpha'], optimizer_configs['beta1'], optimizer_configs['beta2'], optimizer_configs['eps'], optimizer_configs['lamda'])
    print(f"{time.time()}: 构造完成")

    # 加载随机数生成器
    rng = np.random.default_rng(seed)
    # 加载检查点
    if check_point is not None:
        iteration = train_tools.load_checkpoint(check_point, MyModel, MyOptimizer, rng)
        print(f"{time.time()}: 检查点 {check_point} 已加载")
    else:
        iteration = 0
    # 加载训练数据
    print(f"{time.time()}: 加载训练数据 {train_data_path}...")
    data = np.load(train_data_path, mmap_mode='r')
    print(f"{time.time()}: {train_data_path} 已加载")


    batch_size = train_configs['batch_size']
    context_length = train_configs['context_length']
    max_iteration = train_configs['max_iteration']
    starts = train_configs['valid_starts']

    max_norm = optimizer_configs.get('max_norm', None)
    grad_eps = optimizer_configs.get('grad_eps', None)

    alpha_max = optimizer_configs.get('alpha_max', None)
    alpha_min = optimizer_configs.get('alpha_min', None)
    T_c = optimizer_configs.get('T_c', None)
    T_w = optimizer_configs.get('T_w', None)


    grad_clip = lambda *args : None
    lr_schedule = lambda *args : None
    if max_norm is not None:
        grad_clip = optimizer.gradient_clipping
    if alpha_max is not None:
        assert optimizer_choice == 'Adam'
        lr_schedule = optimizer.learning_rate_schedule

    min_loss = 100
    print(f"{time.time()}: 开始训练...")
    while iteration < max_iteration:
        # 得到数据与标签
        text, labels = train_tools.data_loader(data, batch_size, context_length, device, rng)

        # 前向传播
        logits = MyModel(text)

        # 计算损失
        loss = cross_entropy(logits, labels)

        # 反向传播
        MyOptimizer.zero_grad()
        loss.backward()

        # 裁剪梯度（如有）
        grad_clip(MyModel.parameters(), max_norm, grad_eps)

        # 更新学习率
        lr = lr_schedule(iteration, alpha_max, alpha_min, T_w, T_c)
        if lr is not None:
            for group in MyOptimizer.param_groups:
                group['alpha'] = lr

        # 更新参数
        MyOptimizer.step()

        print(f"{time.time()}: iteration: {iteration}, loss: {loss}")
        iteration += 1

        if iteration % 500 == 0:
            valid_loss = eval_model(MyModel, valid_data_path, context_length, starts)
            print(f"{time.time()}: 训练集loss {valid_loss}")
            if valid_loss < min_loss:
                min_loss = valid_loss
                save_path = save_dir / "best.pt"
                train_tools.save_checkpoint(MyModel, MyOptimizer, iteration, save_path, rng)
                print(f"{time.time()}: 检查点保存 {save_path}")


    save_path = save_dir / "last.pt"
    train_tools.save_checkpoint(MyModel, MyOptimizer, iteration, save_path, rng)
    print(f"{time.time()}: 最后结果保存 {save_path}")
    print(f"{time.time()}: 训练完成")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=Path,
                        help="训练数据路径，必须为npy文件")
    parser.add_argument("--valid_data", type=Path,
                        help="验证数据路径，必须为npy文件")
    parser.add_argument("--save_dir", type=Path,
                        help="检查点保存路径，必须为空目录")
    parser.add_argument("--configs", type=Path,
                        help="训练配置，必须为json文件")
    parser.add_argument("--dtype", type=str, default=None,
                        help="训练数据格式，fp32/fp16/bf16，可选")
    parser.add_argument("--device", type=torch.device, default=None,
                        help="训练设备，可选")
    parser.add_argument("--optimizer", type=str, default='Adam',
                        help="优化器选择，Adam/SGD，可选")
    parser.add_argument("--check_point", type=Path, default=None,
                        help="检查点文件路径，必须为pt文件，可选")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机数种子，可选")

    args = parser.parse_args()
    with open(args.configs, mode = 'r') as json_file:
        configs: dict = json.load(json_file)

    type_convert = {
        "fp32" : torch.float32,
        "fp16" : torch.float16,
        "bf16" : torch.bfloat16,
        None : None,
    }

    train_model(train_data_path = args.train_data,
                valid_data_path = args.valid_data,
                save_dir = args.save_dir,
                model_configs = configs['model_configs'],
                optimizer_configs = configs['optimizer_configs'],
                train_configs = configs['train_configs'],
                device = args.device,
                dtype = type_convert[args.dtype],
                optimizer_choice = args.optimizer,
                check_point = args.check_point,
                seed = args.seed
            )
if __name__ == "__main__":
    main()