from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.001):
        """
        SGD 优化器
        输入
        params, lr = 0.001
        """
        assert lr > 0
        defaults = {'lr' : lr}
        super().__init__(params, defaults)
    def step(self, closure: Optional[Callable] = None):
        """
        用SGD更新参数
        closure 不会用到，只是为了同接口要求一致

        上层函数将参数写入params_group: list，params_group中的一个元素为一个字典param
        param['params']为参数，每个param中还有defaults中的键与值

        self.state初始化为一个空字典，若访问它不存在的键，它会返回一个空字典并在建立起
        这个键到字典的映射
        """
        loss = None
        if closure is not None:
            loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            params = group["params"]
            for param in params:
                if param.grad is None:
                    continue

                state = self.state[param]
                times = state.get("times", 0)
                grad = param.grad.data

                param.data -= lr * grad / math.sqrt(times + 1)
                state["times"] = times + 1

        return loss


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, alpha: float, beta1: float, beta2: float, eps: float, lamda: float):
        """
        AdamW 优化器初始化
        输入
        params, alpha: float, beta1: float, beta2: float, eps: float, lamda: float
        """
        assert alpha > 0 and beta1 >= 0 and beta1 < 1 and beta2 >= 0 and beta2 < 1 and lamda >= 0 and eps > 0

        defaults = {'alpha': alpha, 'beta1' : beta1, 'beta2' : beta2, 'eps' : eps, 'lamda' : lamda}
        super().__init__(params, defaults)


    def step(self, closure: Optional[Callable] = None):
        """
        AdamW 算法更新参数
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            alpha = group['alpha']
            beta1 = group['beta1']
            beta2 = group['beta2']
            lamda = group['lamda']
            eps = group['eps']
            # 取该组的参数表
            params = group['params']
            for param in params:# 遍历组内所有参数
                # 取梯度
                if param.grad is None:
                    continue
                grad = param.grad.data.to(torch.float32)

                # 该组参数的状态
                state = self.state[param]

                # 取迭代次数，一阶和二阶动量
                times = state.get('times', 1)
                m = state.get('m', torch.zeros_like(param.data, dtype = torch.float32))
                v = state.get('v', torch.zeros_like(param.data, dtype = torch.float32))

                # 迭代学习率
                alpha_t = alpha * math.sqrt(1 - beta2**times) / (1 - beta1**times)

                # 权重衰减
                param.data *= (1 - alpha * lamda)

                # 迭代一二阶动量
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * (grad * grad)

                # 权重更新
                param.data -= (alpha_t * m / (torch.sqrt(v) + eps)).to(param.data.dtype)

                # 写回更新的迭代量
                state['times'] = times + 1
                state['m'] = m
                state['v'] = v

        return loss

def learning_rate_schedule(t: int, alpha_max: float, alpha_min: float, T_w: int, T_c: int) -> float:
    """
    根据迭代次数返回学习率
    输入
    t: int,当前迭代次数t
    alpha_max: float,最大学习率
    alpha_min: float,最终学习率
    T_w: int,预热迭代次数
    T_c: int余弦退火的最终迭代次数
    输出
    学习率 lr: float
    """
    assert t >= 0 and 0 <= alpha_max <=1 and 0 <= alpha_min <= 1 and alpha_max > alpha_min and T_w > 0 and T_c > 0 and T_w < T_c

    if t < T_w:
        return t / T_w * alpha_max
    elif t <= T_c:
        return alpha_min + 0.5 * (1 + math.cos((t - T_w) / (T_c - T_w) * math.pi)) * (alpha_max - alpha_min)
    else:
        return alpha_min


def gradient_clipping(params, max_norm, eps = 1e-6) -> None:
    """
    实现梯度裁剪
    原地修改传入参数的梯度
    注意范数和缩放是全局的
    grad < max: 不变
    grad > max: grad = grad * max / (grad.norm + eps)
    """
    assert max_norm > 0

    norm = 0
    param_list = []
    for param in params:
        if param.grad is not None:
            param_list.append(param)
            grad = param.grad.data
            norm += (grad.to(torch.float32)**2).sum()

    norm = math.sqrt(norm)
    if norm >= max_norm:
        scale = max_norm / (norm + eps)
        for param in param_list:
            param.grad.data *= scale



