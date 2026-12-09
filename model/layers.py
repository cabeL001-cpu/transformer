import torch
import math
class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        """
        输入：in_features, out_features, device, dtype
        self.weight:[out_features, in_features]
        以norm(mean = 0, std = sqrt(2/(in_features + out_features)))初始化，正负3*std外截断
        """
        super().__init__()# 通过这个调用基类的构造函数，否则报错
        self.weight = torch.nn.Parameter(torch.empty(out_features, in_features, device = device, dtype = dtype))
        std = math.sqrt(2 / (in_features + out_features))
        torch.nn.init.trunc_normal_(self.weight, mean = 0.0, std = std, a = -3*std, b = 3*std)

    def forward(self, x: torch.Tensor)-> torch.Tensor:
        """
        y = x@W.T
        输入：w: [out_features, in_features]
        x: [batch, length, in_features]
        y: [batch, length, out_features]
        """
        return torch.matmul(x, self.weight.T)# matmul 会自动广播，执行批量的矩阵乘法

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        """
        输入：num_embeddings, embedding_dim, device, dtype
        self.weight:[num_embeddings, embedding_dim]
        以norm(mean = 0, std = 1)初始化，正负3外截断
        """
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(num_embeddings, embedding_dim, device = device, dtype = dtype))
        torch.nn.init.trunc_normal_(self.weight, mean = 0.0, std = 1.0, a = -3.0, b = 3.0)

    def forward(self, token_ids: torch.Tensor)-> torch.Tensor:
        """
        输入：tokenID
        据此查表，输出嵌入向量[embedding_dim]
        """
        return self.weight[token_ids]

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """
        输入：d_model, eps, device, dtype
        self.weight:[d_model]
        全部元素初始化为 1
        """
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d_model, device = device, dtype = dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor)-> torch.Tensor:
        """
        输入x:[batch_size, sequence_length, d_model]
        返回同形状张量
        RMS = sqrt(mean(x^2) + eps)
        out = x / RMS * weight
        """
        in_dtype = x.dtype
        x = x.to(torch.float32)# 转换为fp32避免求溢出
        var = torch.mean(x*x, dim = -1, keepdim = True) #[batch_size, sequence_length, 1]
        RMS = torch.sqrt(var + self.eps)
        result = (x / RMS) * self.weight
        # 返回结果时使用原始数据类型
        return result.to(in_dtype)

class SiLU(torch.nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        """
        输入：d_model, d_ff, device, dtype
        self.up:linear[d_model, d_ff]
        self.down:linear[d_ff, d_model]
        """
        super().__init__()
        self.up = Linear(in_features = d_model, out_features = d_ff, device = device, dtype = dtype)
        self.down = Linear(in_features = d_ff, out_features = d_model, device = device, dtype = dtype)

    def forward(self, x: torch.Tensor)-> torch.Tensor:
        """
        输入x:[batch_size, sequence_length, d_model]
        输出同形状张量
        SiLU(x) = x / (1 + e^-x)
        FFN_SiLU(x) = W2@SiLU(W1@x).
        """
        ups = self.up(x)
        activations = ups * torch.sigmoid(ups)
        results = self.down(activations)
        return results

class SwiGLU(torch.nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        """
        输入：d_model, d_ff, device, dtype
        self.up/self.gate:linear[d_model, d_ff]
        self.down:linear[d_ff, d_model]
        """
        super().__init__()
        self.up = Linear(in_features = d_model, out_features = d_ff, device = device, dtype = dtype)
        self.gate = Linear(in_features = d_model, out_features = d_ff, device = device, dtype = dtype)
        self.down = Linear(in_features = d_ff, out_features = d_model, device = device, dtype = dtype)

    def forward(self, x: torch.Tensor)-> torch.Tensor:
        """
        输入x:[batch_size, sequence_length, d_model]
        输出同形状张量
        SiLU(x) = x / (1 + e^-x)
        SwiGLU(x,W1,W2,W3)=W2@(SiLU(W1@x)*(W3@x))
        """
        ups = self.up(x)
        activations = ups * torch.sigmoid(ups)
        gates = self.gate(x)
        results = self.down(activations * gates)
        return results


class ROPE(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        """
        输入：
        theta: float,
        d_k: int,k/v向量维度
        max_seq_len: int,支持的最长序列
        device = None
        """
        super().__init__()

        self.d_k = d_k
        self.max_seq_len = max_seq_len
        exponent = torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k
        angle = torch.arange(max_seq_len, dtype=torch.float32, device=device).reshape(-1, 1) @ (1.0 / torch.pow(theta, exponent)).reshape(1, -1)
        # 预先准备好需要的系数
        self.register_buffer("sin", torch.sin(angle), persistent=False)
        self.register_buffer("cos", torch.cos(angle), persistent=False)



    def forward(self, x: torch.Tensor, token_positions: torch.Tensor)-> torch.Tensor:
        """
        旋转位置编码
        输入：
        x: torch.Tensor, (..., seq_len, d_k)
        token_positions: torch.Tensor  (..., seq_len)
        返回：
        (..., seq_len, d_k)
        """
        # 按positions给出的token顺序从系数表中找出对应的正余弦系数
        # positions 最后一维正常情况下应该是[0,1,2,...,seq_len-1]
        sin = torch.index_select(self.sin, dim=0, index=token_positions.reshape(-1).to(device = self.sin.device, dtype = torch.long)).reshape(token_positions.shape + (self.d_k //2, ))
        cos = torch.index_select(self.cos, dim=0, index=token_positions.reshape(-1).to(device = self.sin.device, dtype = torch.long)).reshape(token_positions.shape + (self.d_k //2, ))
        # 提取出x的奇/偶位置特征
        even = x[..., 0::2].to(device = self.sin.device, dtype = torch.float32)
        odd = x[..., 1::2].to(device = self.sin.device, dtype = torch.float32)
        new_even = even * cos - odd * sin
        new_odd = even * sin + odd * cos
        result = torch.stack([new_even, new_odd], dim = -1).reshape(x.shape).to(device = x.device, dtype = x.dtype)
        return result


def softmax(x: torch.Tensor, dim: int, t: int=1) -> torch.Tensor:
    """
    输入：
    x: torch.Tensor,
    dim: int,
    t: int 温度，默认为1
    输出沿dim维做softmax的张量；
    """
    x = x - torch.max(x, dim = dim, keepdim = True).values
    exp_x = torch.exp(x / t)
    result = exp_x / torch.sum(exp_x, dim = dim, keepdim = True)

    return result

def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    """
    计算缩放点积注意力
    输入：
    Q,(batch_size, ..., seq_len, d_k)
    K,(batch_size, ..., seq_len, d_k)
    V,(batch_size, ..., seq_len, d_v)
    mask,(batch_size, ..., seq_len, seq_len) = None
    输出：
    注意力矩阵(batch_size, ..., seq_len, d_v)

    Attention(Q,K,V ) = softmax(Q@K.T / d_k + mask) @ V
    """
    d_k = query.shape[-1]

    product = torch.matmul(query, key.transpose(-1,-2)) / math.sqrt(d_k)
    if mask is not None:
        product = torch.where(mask, product, -torch.inf)

    scale = softmax(product, dim = -1)
    result = torch.matmul(scale, value)
    return result

class MHA(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope: ROPE, device=None, dtype=None):
        """
        多头注意力
        输入：
        d_model: int, 输入维度
        num_heads:int, 头的数目
        rope: ROPE, 位置编码对象, 若为None，则不使用位置编码
        device=None,
        dtype=None

        MultiHeadSelfAttention(x) = WO MultiHead(WQx,WKx,WV x)
        """
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        assert self.d_k % 2 == 0
        if rope is not None:
            # 用传入的ROPE对象，避免重复构造相同的ROPE
            self.rope = rope
        else:
            # 直接返回不变的Q/K，相当于无位置编码
            self.rope = lambda t1, t2 : t1
        # 用大的投影矩阵代替W_Q, W_K, W_K
        self.project = Linear(d_model, 3*d_model, device, dtype)
        self.W_O = Linear(d_model, d_model, device, dtype)

    def forward(self, x: torch.Tensor):
        """
        输入：
        x, [..., d_model]
        构造出的Q,K,V：[..., d_model / num_heads]
        输出：
        [..., d_model]
        """
        seq_len = x.shape[-2]

        # 切开投影得到大的O,K,V
        projection =self.project(x)
        Q = projection[..., 0:self.d_model]
        K = projection[..., self.d_model:2*self.d_model]
        V = projection[..., 2*self.d_model:]

        # 构造casual mask 一个三角bool矩阵
        mask = torch.triu(torch.ones(seq_len, seq_len, device = x.device, dtype = torch.bool)).T
        # 用于旋转位置编码的positons，传入rope后可以广播
        token_positions = torch.arange(0, seq_len, device = x.device)
        out = [] # 存放每个头输出的列表
        for i in range(self.num_heads):
            # 分头计算注意力
            Q_head = Q[..., i*self.d_k:(i+1)*self.d_k]
            K_head = K[..., i*self.d_k:(i+1)*self.d_k]
            V_head = V[..., i*self.d_k:(i+1)*self.d_k]
            # 对Q,K做位置编码
            Q_head = self.rope(Q_head, token_positions)
            K_head = self.rope(K_head, token_positions)
            out.append(attention(Q_head, K_head, V_head, mask))

        # 拼接多头输出
        result = torch.cat(out, dim=-1)
        return self.W_O(result)