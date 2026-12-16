"""用固定种子和多组采样参数记录 TinyStories 与 OWT 的生成结果。"""

import sys,json,torch,time
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import save_report
sys.path.insert(0,"model")
from transformer import LanguageModel
from tokenizer.tokenizer import Tokenizer
from inference import naive_decode
from train_tools import load_checkpoint
torch.set_num_threads(6)
out=[]
for name,tk,prompt in [("tiny_final","tiny_story","Once upon a time, Lily found a key."),("owt_final","owt","The city council announced on Monday that")]:
 group="tinystory" if tk=="tiny_story" else "owt"
 cfg=json.load(open(f"configs/{group}/{name}.json"))["model_configs"]
 tok=Tokenizer(dataset_path=None,**json.load(open("model/tokenizer/configs/"+tk+".json")))
 model=LanguageModel(**cfg,device="cpu",dtype=torch.float32)
 load_checkpoint("model_runs/"+name+"/last.pt",model)
 # follow project sampling with a sliding context for the last prompt-length steps
 for temp,p in ([(.65,.9),(1.,.9),(1.,.65)] if tk=="tiny_story" else [(.85,.9)]):
  ids=tok.encode(prompt)
  gen=torch.Generator().manual_seed(336)
  tokens=[]
  model.eval()
  from layers import softmax
  with torch.inference_mode():
   for j in range(256):
    y=model(torch.tensor((ids+tokens)[-256:]))[-1,:]
    prob,order=torch.sort(softmax(y,dim=-1,t=temp),descending=True)
    prob[prob.cumsum(0)-prob>=p]=0
    i=order[0].item() if prob[0]>=p else order[torch.multinomial(prob/prob.sum(),1,generator=gen)].item()
    if i==tok.reverse_vocab[b"<|endoftext|>"]:break
    tokens.append(i)
  out.append(dict(name=name,prompt=prompt,T=temp,p=p,n=len(tokens),text=tok.decode(tokens)))
  print(name,temp,p,len(tokens))
 save_report(group, "generated_samples", [row for row in out if row["name"]==name])
