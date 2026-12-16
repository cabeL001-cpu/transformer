"""重跑 TinyStories 的 BPE，并采样父子进程的 RSS 和 PSS。"""

import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import save_report
import sys,json,time,subprocess,os
target=Path("model/tokenizer/runs/TinyStoriesReport15")
if len(sys.argv)>1:
 sys.path.insert(0,"model/tokenizer")
 from tokenizer import Tokenizer
 cfg=json.load(open("model/tokenizer/configs/tiny_story.json"))
 tok=Tokenizer(Path("datasets/TinyStoriesV2-GPT4-train.txt"),cfg["PAT"],10000,cfg["special_tokens"])
 target.mkdir()
 tok.train(1000,12,target)
else:
 with open("model/tokenizer/runs/tiny_report15_train.log","x") as f:
  proc=subprocess.Popen([sys.executable,"-B",__file__,"child"],stdout=f)
  rss=pss=0
  while proc.poll() is None:
   try:
    kids=Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()
    a=b=0
    for pid in [proc.pid]+kids:
     for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
      if line.startswith("Rss:"):a+=int(line.split()[1])
      if line.startswith("Pss:"):b+=int(line.split()[1])
    rss=max(a,rss);pss=max(b,pss)
   except (FileNotFoundError,ProcessLookupError):pass
   time.sleep(.1)
  assert proc.returncode==0
 print(rss,pss)
 save_report("tinystory", "memory", dict(peak_rss_KiB=rss,peak_pss_KiB=pss,interval=.1,same_vocab=(target/"vocab.csv").read_bytes()==Path("model/tokenizer/runs/TinyStories/vocab.csv").read_bytes()))
