import torch
import numpy as np

def data_loader(x: np.ndarray, batch_size: int, context_length: int, device, rng: np.random.Generator = None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    加载训练所需的数据；随机抽样，返回数据与标签
    输入：
    x: np.ndarray, token ID序列
    batch_size: int,
    context_length: int,
    device,
    rng: np.random.Generator = None, 随机数生成器
    返回：
    tensor[batch_size, context_length] * 2
    """
    assert batch_size > 0 and context_length > 0

    total_length = x.shape[-1]

    samples = np.empty((batch_size, context_length), dtype = np.int64)
    labels = np.empty((batch_size, context_length), dtype = np.int64)
    # 均匀分布采样，得到随机起点
    # 每个batch都要随机采样，以保证不同batch之间相互独立，利于训练
    if rng is None:
        rng = np.random.default_rng()
    starts = rng.integers(0, total_length - context_length, size = batch_size)
    for i in range(batch_size):
        start = starts[i]
        samples[i] = x[start : start + context_length]
        labels[i] = x[start + 1 : start + context_length + 1]

    samples = torch.as_tensor(samples, device = device)
    labels = torch.as_tensor(labels, device = device)

    return (samples, labels)

def save_checkpoint(model, optimizer, iteration, out) -> None:
    """
    保存模型与优化器检查点状态
    输入
    model, torch.nn.Module的子类
    optimizer, torch.optim.optimizer的子类
    iteration, int, 迭代次数, 用来重新计算lr
    out, str | os.PathLike | typing.BinaryIO | typing.IO[bytes], 类文件对象
    """

    obj = {}
    obj['model_state'] = model.state_dict()
    obj['optimizer_state'] = optimizer.state_dict()
    obj['iteration'] = iteration

    torch.save(obj, out)

def load_checkpoint(src, model, optimizer) -> int:
    """
    加载保存的模型与优化器状态;
    输入
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    返回
    int, 检查点对应的迭代次数
    """
    obj = torch.load(src, weights_only = False)
    model.load_state_dict(obj['model_state'])
    optimizer.load_state_dict(obj['optimizer_state'])

    return obj['iteration']


