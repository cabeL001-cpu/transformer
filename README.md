# 一个语言模型

从零实现了一个语言模型的各组件：分词器、包含 RMSNorm， 位置编码 和 SwiGLU 的 Transformer、语言模型输出头；

实现了分词器与模型的训练，实现了模型的推理；

进行了一些模型参数的调试实验、模型组件/数据格式的消融实验，还尝试用中文训练了模型，见 `experiments/README.md` 和 `configs/README.md`


## 主要结果

用 `configs/tinystory/tiny_final.json` 与 `configs/owt/owt_final.json`
的配置，分别在TinyStory、OWT上训练，结果如下，
最低验证loss分别达到约1.4和4.1；

![alt text](experiments/figs/final40.png)

另外还在OWT数据集上做了大量训练，希望尽可能降低loss，所有实验的配置见`configs/owt`；
结果如下，验证loss降低至约3.3；
![](experiments/figs/owt/long.png)


详细数据见 `experiments/data/tinystory` 和 `experiments/data/owt`
## 项目架构

```
MyLanguageModel/
|- README.md                              #本文件
|- model/                                 #模型的整体结构
|  |- tokenizer/                          #分词器部分
|  |  |- tokenizer.py                     #正式实现的Tokenizer类
|  |  |- naive_tokenizer.py               #未经优化的分词器简单实现
|  |  |- train.py                         #分词器训练入口
|  |  |- configs/                         #提供给加载器的分词器配置
|  |  |- runs/                            #分词器训练结果
|  |- data_processed.py                   #数据预处理入口
|  |- layers.py                           #模型的各种层，linear，embedding，RMSnorm，SWiGLU，SiLU，ROPE
|  |- transformer.py                      #组合各层为transformer与完整模型
|  |- loss.py                             #实现交叉熵损失函数
|  |- optimizer.py                        #实现SGD与Adam优化器
|  |- train_tools.py                      #实现数据加载器，检查点加载与保存
|  |- train_model.py                      #实现训练主函数，训练入口
|  |- inference.py                        #实现模型的推理与评估函数
|  |- generate.py                         #实现模型生成文本的主函数，推理入口
|- configs/                               #不同实验下模型的参数，结构，训练和推理配置
|  |- README.md                           #各实验的配置
|  |- example.json                        #训练配置示例
|  |- lr/、batch/、norm/、ffn/、rope/
|  |- tinystory/、owt/
|  |- classical_chinese/、data_type/      #各种实验配置
|- datasets/                              #数据集
|  |- README.md                           #数据集的来源与哈希值
|- experiments/                           #相关实验结果
|  |- README.md                           #实验脚本与数据格式
|  |- scripts/                            #数据处理与绘图脚本
|  |  |- train_schedule.sh                #定时训练脚本
|  |- data/                               #处理后的数据
|  |- figs/                               #数据图
|- model_runs/                            #正式训练结果
|  |- logs/                               #训练日志
|- report/                                #实验报告
|- requirements.txt                       #环境配置
```

## 环境配置

实验使用 PyTorch 2.8.0 ， CUDA 12.8和 Python 3.12，在项目根目录配置虚拟环境：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```


## 快速开始

下面的命令均在项目根目录中执行，
`datasets/`下须直接包含Tinystory和OWT数据集的4个 txt 文件
`model/tokenizer/runs/quickstart`和 --save_dir 需存在且为空

使用脚本训练分词器，
从 `datasets/` 中读取Tinystory和OWT数据集，用它们分别训练两个分词器，
结果写入 --runs-dir 后的参数
将训练输出写入日志 `train.log`
```
python  model/tokenizer/train.py \
--runs-dir model/tokenizer/runs/quickstart \
> model/tokenizer/runs/quickstart/train.log
```

用 --runs-dir 中训练好的分词器对数据预先分词并记录日志，
分词得到的 `npy` 文件写入同一目录
```
python -u model/data_processed.py \
--runs-dir model/tokenizer/runs/quickstart \
>> model/tokenizer/runs/quickstart/tokenize.log
```

用已分词的语料训练模型
```
python model/train_model.py \
--train_data model/tokenizer/runs/quickstart/TinyStories/train_splits/TinyStoriesV2-GPT4-train.npy \
--valid_data model/tokenizer/runs/quickstart/TinyStories/valid_splits/TinyStoriesV2-GPT4-valid.npy \
--save_dir model_runs/quickstart/test_run \
--configs configs/tinystory/test.json \
> model_runs/logs/tinystory/quickstart/test_run.log
```

在 GPU 上用已分词的语料训练模型，同时指定训练数据格式，优化器类型与随机数种子
```
mkdir -p model_runs/quickstart model_runs/logs/lr/quickstart &&
mkdir model_runs/quickstart/baseline &&
CUDA_VISIBLE_DEVICES=2 \
python -B -u model/train_model.py \
--train_data model/tokenizer/runs/quickstart/TinyStories/train_splits/TinyStoriesV2-GPT4-train.npy \
--valid_data model/tokenizer/runs/quickstart/TinyStories/valid_splits/TinyStoriesV2-GPT4-valid.npy \
--configs configs/lr/baseline.json \
--save_dir model_runs/quickstart/baseline \
--device cuda:0 --dtype fp32 --optimizer Adam --seed 17 \
> model_runs/logs/lr/quickstart/baseline.log 2>&1
```

用训练好的模型做自回归推理
```
python model/generate.py \
--model model_runs/tiny_final/last.pt \
--model_config  configs/tinystory/tiny_final.json \
--tokenizer_config model/tokenizer/configs/tiny_story.json
```

在 GPU 上推理
```
CUDA_VISIBLE_DEVICES=3 \
python model/generate.py \
--model model_runs/owt_final/last.pt \
--model_config configs/owt/owt_final.json \
--tokenizer_config model/tokenizer/configs/owt.json \
--device cuda:0
```
