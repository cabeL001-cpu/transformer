# 实验

配置见 [configs/README.md](../configs/README.md)。


## 实验脚本

见 `scripts/`，其中包含各个实验使用的训练脚本、定时训练脚本、统计日志的脚本和作图脚本

## 数据格式

`data/<实验>/` 记录实验的完整数据；

每个实验文件夹中：

| 文件 | 内容 |
| --- | --- |
| `runs.json` | 记录运行参数、日志、检查点等 |
| `train_loss.csv` | 记录每步训练loss |
| `val_loss.csv` | 记录各检查点验证loss |
| `timing.csv` | 记录训练/推理耗时、吞吐率与显存峰值 |
| `generations.jsonl` | 生成的文本 |

为避免文件过大，OWT 的训练损失按编号拆为 `train_loss-0001.csv` 等文件。






