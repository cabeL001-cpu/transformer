# 一个语言模型

实现了一个语言模型的各组件：分词器、包含 RMSNorm， 位置编码 和 SwiGLU 的 Transformer、语言模型输出头；

实现了分词器与模型的训练，实现了模型的推理；

进行了一些模型参数的调试实验、模型组件的消融实验，见 `experiments/README.md` 和 `configs/README.md`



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

使用脚本训练分词器，输出写入 train.log
```
mkdir -p model/tokenizer/runs &&
tokenizer_run=$(mktemp -d model/tokenizer/runs/reproduction.XXXXXXXX) &&
python  model/tokenizer/train.py --runs-dir "$tokenizer_run" > "$tokenizer_run/train.log"
```

用分词器对数据预先分词，输出写入tokenize.log
```
(
  set -o noclobber
  python -u model/data_processed.py --runs-dir "${tokenizer_run:?请先运行分词器训练命令}" > "$tokenizer_run/tokenize.log"
)
```

用已分词的语料训练模型， 输出写入test_run.log
```
tokenizer_run=${tokenizer_run:-model/tokenizer/runs}
mkdir -p model_runs/logs/tinystory &&
test_run=$(mktemp -d model_runs/logs/tinystory/test_run.XXXXXXXX) &&
mkdir "model_runs/${test_run##*/}" &&
python model/train_model.py \
--train_data "$tokenizer_run/TinyStories/train_splits/TinyStoriesV2-GPT4-train.npy" \
--valid_data "$tokenizer_run/TinyStories/valid_splits/TinyStoriesV2-GPT4-valid.npy" \
--save_dir "model_runs/${test_run##*/}" \
--configs configs/tinystory/test.json \
> "$test_run/test_run.log"
```

在 GPU 上用已分词的语料训练模型，同时指定训练数据格式，优化器类型与随机数种子
```
tokenizer_run=${tokenizer_run:-model/tokenizer/runs}
mkdir -p model_runs/logs/lr &&
baseline_run=$(mktemp -d model_runs/logs/lr/baseline.XXXXXXXX) &&
mkdir "model_runs/${baseline_run##*/}" &&
CUDA_VISIBLE_DEVICES=2 python -B -u model/train_model.py \
  --train_data "$tokenizer_run/TinyStories/train_splits/TinyStoriesV2-GPT4-train.npy" \
  --valid_data "$tokenizer_run/TinyStories/valid_splits/TinyStoriesV2-GPT4-valid.npy" \
  --configs configs/lr/baseline.json \
  --save_dir "model_runs/${baseline_run##*/}" \
  --device cuda:0 --dtype fp32 --optimizer Adam --seed 17 \
  > "$baseline_run/baseline.log" 2>&1
```

用训练好的模型做自回归推理
```
python model/generate.py --model model_runs/tiny_final/last.pt --model_config  configs/tinystory/tiny_final.json --tokenizer_config model/tokenizer/configs/tiny_story.json
```

在 GPU 上推理
```
CUDA_VISIBLE_DEVICES=3 \
python model/generate.py --model model_runs/owt_final/last.pt \
  --model_config configs/owt/owt_final.json --tokenizer_config model/tokenizer/configs/owt.json --device cuda:0
```
