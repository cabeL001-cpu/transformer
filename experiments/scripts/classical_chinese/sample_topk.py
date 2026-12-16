"""对古文基线比较温度和 top-k，并记录生成文本及重复片段。"""

import sys,json,torch,itertools
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import save_report
sys.path.insert(0,"model")
from transformer import LanguageModel
from tokenizer.tokenizer import Tokenizer
from train_tools import load_checkpoint
torch.set_num_threads(4)
tok=Tokenizer(dataset_path=None,**json.load(open("model/tokenizer/configs/classical_chinese.json")))
model=LanguageModel(**json.load(open("configs/classical_chinese/classical_fp32.json"))["model_configs"],device="cpu",dtype=torch.float32)
step=load_checkpoint("model_runs/dec14_experiments/classical_fp32/last.pt",model)
model.eval()
prompts=["\u592a\u53f2\u516c\u66f0\uff1a","\u6614\u8005\u5929\u4e0b\u672a\u5b9a\uff0c","\u5b5f\u5b50\u66f0\uff1a"]
out=[]
with torch.inference_mode():
 for T,k in itertools.product([.6,.9,1.2],[5,20,50]):
  rows=[]
  for prompt,seed in itertools.product(prompts,[336,337,338]):
   g=torch.Generator().manual_seed(seed)
   ids=tok.encode(prompt)
   y=[]
   for _ in range(64):
    scores,indices=model(torch.tensor(ids+y))[-1].topk(k)
    i=indices[torch.multinomial(torch.softmax(scores/T,dim=0),1,generator=g)].item()
    if i==tok.reverse_vocab[b"<|endoftext|>"]:break
    y.append(i)
   grams=list(zip(y,y[1:]))
   rows.append(dict(step=step,T=T,k=k,prompt=prompt,seed=seed,ids=y,text=tok.decode(y),n=len(y),pairs=len(grams),repeats=len(grams)-len(set(grams))))
  total=sum(r["pairs"] for r in rows)
  print(T,k,sum(r["n"] for r in rows),round(100*sum(r["repeats"] for r in rows)/total,2))
  out.extend(rows)
  save_report("classical_chinese", "pretrain/topk_grid", out)
