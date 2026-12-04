import .layers
import torch


class transformer(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope: layers.ROPE, d_ff: int, eps: float, device=None, dtype=None):
        """
        实现一个transfomer块
        输入：
        d_model: int, 输入维度
        num_heads:int, 注意力头的数目
        rope: ROPE, 位置编码对象
        d_ff: ffn中间层维度
        eps: float, norm层的参数
        device=None,
        dtype=None

        """
        super().__init__()
        self.norm1 = layers.RMSNorm(d_model, eps, device, dtype)
        self.norm2 = layers.RMSNorm(d_model, eps, device, dtype)
        self.attention = layers.MHA(d_model, num_heads, rope, device, dtype)
        self.mlp = layers.SwiGLU(d_model, d_ff, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入x: torch.Tensor
        y = x + MultiHeadSelfAttention(RMSNorm(x))
        y = y + SwiGLU(RMSNorm(y))
        返回y
        """
        result = x + self.attention(self.norm1(x))
        result = result + self.mlp(self.norm2(result))
        return result


class LanguageModel(torch.nn.Module):
    def __init__(self,
            vocab_size: int,
            max_context_length: int,
            num_layers: int,
            d_model: int,
            num_heads: int,
            d_ff: int,
            eps: float,
            theta: float,
            device=None, dtype=None):
        """
        输入：
        vovab_size: int, 词表大小
        max_context_length: int, 最长上下文长度
        num_layers: int, transformer块数
        d_model: int, 输入维度
        num_heads:int, 注意力头的数目
        rope: ROPE, 位置编码对象
        d_ff: int, ffn中间层维度
        eps: float, norm参数
        theta: float, rope参数
        device=None,
        dtype=None
        """
        assert d_model % num_heads == 0
        d_k = d_model // num_heads
        super().__init__()
        self.embedding = layers.Embedding(vocab_size, d_model, device, dtype)
        self.rope = layers.ROPE(theta, d_k, max_context_length, device)
        blocks = [transformer(d_model, num_heads, self.rope, d_ff, eps, device, dtype) for i in range(num_layers)]
        self.blocks = torch.nn.ModuleList(blocks)
        self.norm = layers.RMSNorm(d_model, eps, device, dtype)
        self.LM_heads = layers.Linear(d_model, vocab_size, device, dtype)

    def forward(self, IDs: torch.Tensor):
        """
        输入：IDs: torch.Tensor[..., seq_len]
        IDs -> embedding -> transformer * num_layers -> norm -> LM head -> logits
        返回未softmax的logits: [..., seq_len, vocab_size]
        """
        hid_state = self.embedding(IDs)
        for block in self.blocks:
            hid_state = block(hid_state)
        hid_state = self.norm(hid_state)
        logits = self.LM_heads(hid_state)
        return logits
