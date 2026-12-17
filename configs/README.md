# 实验配置

训练配置的格式见 [example.json](example.json)。

| 文件夹 | 配置 | 实验内容 |
| --- | --- | --- |
| [lr](lr/) | baseline、lr_003、lr_0075、short_lr* | 对比学习率的损失曲线。 |
| [batch](batch/) | short_b*、short_probe* | 对比batch_size的损失曲线、耗时和吞吐 |
| [norm](norm/) | post_norm、no_norm*、short_none* | 对比 Pre-Norm、Post-Norm、No_Norm 的损失曲线 |
| [ffn](ffn/) | silu | 对比 SwiGLU 和 SiLU FFN的损失曲线 |
| [rope](rope/) | no_rope |  对比RoPE 和 NoRope 的损失曲线与生成文本 |
| [tinystory](tinystory/) | tiny_final、test | 早期训练与TinyStories 的 40,000 步训练 |
| [owt](owt/) | owt* | OpenWebText 的各种训练尝试 |
| [classical_chinese](classical_chinese/) | classical_fp32、classical_narrative_round1 | 用中文训练 |
| [data_type](data_type/) | tiny_precision | 对比 FP32、FP16、BF16 的训练和推理 |

各个实验复用 [lr/baseline.json](lr/baseline.json)作为基线


