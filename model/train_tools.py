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
    # 两个张量都是torch.long
    return (samples, labels)

def save_checkpoint(model, optimizer, iteration, out, rng = None) -> None:
    """
    保存模型与优化器检查点状态
    输入
    model, torch.nn.Module的子类
    optimizer, torch.optim.optimizer的子类
    iteration, int, 迭代次数, 用来重新计算lr
    out, str | os.PathLike | typing.BinaryIO | typing.IO[bytes], 类文件对象
    rng = None, 随机数生成器对象，用于方便地复现实验
    """

    obj = {}
    obj['model_state'] = model.state_dict()
    obj['optimizer_state'] = optimizer.state_dict()
    obj['iteration'] = iteration
    if rng is not None:
        obj['rng'] = rng.bit_generator.state

    torch.save(obj, out)

def load_checkpoint(src, model, optimizer = None, rng = None) -> int:
    """
    加载保存的模型与优化器状态;
    输入
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
    model: torch.nn.Module
    optimizer = None: torch.optim.Optimizer
    rng = None, 随机数生成器对象，
    返回
    int, 检查点对应的迭代次数
    """
    # map_location='cpu' 强制obj放在cpu上，
    # 若没有这个，obj会被加载到保存时模型所在的设备，将GPU上保存的模型在CPU上加载时会报错
    # 加上后，能实现CPU到GPU或GPU到CPU的加载
    obj = torch.load(src, map_location='cpu', weights_only = False)
    # 模型/优化器的load_state_dict将参数加载至模型device
    model.load_state_dict(obj['model_state'])
    if optimizer is not None:
        optimizer.load_state_dict(obj['optimizer_state'])
    if "rng" in obj and rng is not None:
        rng.bit_generator.state = obj['rng']
    return obj['iteration']


