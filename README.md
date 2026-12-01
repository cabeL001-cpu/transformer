# A Transformer Practise


## Program architecture

```
..
|
|- example.py 模型推理示例
|- model/ 模型的整体结构
|    |- tokenizer/ 分词器部分
|    |	     |- tokenizer.py 正式实现的tokenizer类
|    |       |- naive_tokenizer.py 未经优化的tokenizer的简单实现
|    |       |- runs/ tokenizer训练结果
|    |- layers.py 模型的各种层，linear，embedding，RMSnorm，SWiGLU，ROPE
|    |- transformer.py 组合各层为两种transformer
|    |- loss.py 实现交叉熵损失函数
|    |- optimizer.py 实现SGD与Adam优化器
|- experiments 相关实验结果
|- train/ 正式训练
|- dataset/ 数据集
|- tests/ 正确性测试
|- requirements.txt 环境
```


