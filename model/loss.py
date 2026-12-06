import torch

def cross_entropy(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    交叉熵损失
    输入
    logits: torch.Tensor, [..., vocab_size]
    x: torch.Tensor, [..., 1]

    p_x = softmax(x, logits)
    loss = -log p_x

    返回 loss
    """
    assert logits.device == x.device

    vocab_size = logits.shape[-1]
    logits = logits.reshape(-1, vocab_size)
    x = x.reshape(-1)
    shift = logits - logits.max(dim = -1, keepdim = True).values
    target = shift[torch.arange(0, logits.shape[0], device = logits.device), x]
    logits_exp = torch.exp(shift)
    logits_sum = torch.sum(logits_exp, dim = -1)
    loss = (torch.log(logits_sum) - target).mean()

    return loss


