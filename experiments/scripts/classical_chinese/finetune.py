"""从古文预训练检查点继续训练，使用固定开发窗口比较检查点。"""

from datetime import datetime
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_deadline import deadline_passed, read_deadline
from experiment_store import report as stored_report, save_report, has_report
import re
import shutil
import signal
import subprocess
import time

import numpy as np

from prepare import ARTIFACTS as DATA, ROOT, WORK

BASE = ROOT / "experiments/scripts/data_type"
ROUND1_CONFIG = ROOT / "configs/classical_chinese/classical_narrative_round1.json"
RUN = ROOT / "model_runs/dec14_classical_narrative/round1"
CHECKPOINT = ROOT / "model_runs/dec14_experiments/classical_fp32/last.pt"
SEED = 20261214
CONTEXT = 256
BATCH = 16
STEPS = 4500
# CS336_DEADLINE bounds GPU waiting and each narrative training stage.
DEADLINE = read_deadline("CS336_DEADLINE")

DEVELOPMENT = [
    ("史传", "县令程简至任，值河水暴涨。吏请闭城门，简见城外尚有百余户，乃召县尉曰："),
    ("史传", "军中乏食，偏将陆安请夜出求粮。行未数里，闻林间有马嘶，安止众曰："),
    ("史传", "州守顾宁得书，知仓吏侵粟，然告者适与仓吏有怨。宁不即捕，先令佐吏"),
    ("史传", "平原有狱久不决。县丞沈直阅其牍，见证人所言皆同，独一老妪夜诣县门。直屏人问之，"),
    ("小说", "书生周衡夜宿山寺。更鼓既歇，忽闻窗外有人唤其字。衡披衣启户，"),
    ("小说", "渔人陈叟晨出，见舟底系一小匣。匣中有书一纸，言午时勿渡。叟异之，"),
    ("小说", "商人罗安暮至驿舍，主人戒其勿近西窗。半夜风雨大作，西窗忽有叩声。安"),
    ("小说", "村中井忽涸，群童往视，见井底有石门。牧童阿吉取绳欲下，其友止之曰："),
]

HELDOUT = [
    ("史传", "边郡失马数十，军吏以为外寇所窃。守将韩信之不疑，顾见栅内有新斧痕，谓吏曰："),
    ("史传", "岁大旱，刘敬巡田，见上游豪家筑堰，独其田有水。百姓请发堰，敬乃"),
    ("史传", "新令许廉始入县，老役以钱纳于袖中，谓是旧例。廉问钱所从来，役不敢言。翌日，"),
    ("史传", "使者归，报邻郡愿以米易盐。众以米少，皆不欲许。郡丞邵安出前岁账籍，指其中一项曰："),
    ("小说", "樵夫叶叔雨中失路，见荒村惟一屋有灯。叩门久之，门内有童曰：「父未归，客可少待。」"),
    ("小说", "马生入城卖药，道中拾一旧镜。夜置枕旁，闻镜中人叹曰：「明日有人来索我。」生惊，"),
    ("小说", "城西有渡，夜半无风而舟自动。船户吴翁伏于舱中，见一女子以青绳系舟，乃低声问曰："),
    ("小说", "柳生至友人家，主人已亡三年，门外老仆却如故时迎之。生问其故，仆指庭中桃树曰："),
]

def emit(event, **details):
    print(event, json.dumps({"time":datetime.now().astimezone().isoformat(timespec="seconds"), **details},
                            ensure_ascii=False),flush=True)

def write_json(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj,file,ensure_ascii=False,indent=2)
        file.write("\n")

def gpu_gate(preferred=None):
    while not deadline_passed(DEADLINE):
        raw = subprocess.check_output(
            ["nvidia-smi","--query-gpu=index,uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],
            text=True,
        )
        cards = [(int(i),u,int(m),int(util)) for i,u,m,util in (map(str.strip,line.split(",")) for line in raw.splitlines())]
        cards = [c for c in cards if c[2] >= 14336]
        if cards:
            return max(cards,key=lambda c:(c[0]==preferred,c[2],-c[3]))
        time.sleep(20)
    raise TimeoutError("GPU availability deadline passed")

def training_config():
    cfg=json.loads(ROUND1_CONFIG.read_text())
    windows=stored_report("classical_chinese", "narrative/dev_windows")
    starts=sorted(windows["history"]+windows["fiction"])
    if cfg["train_configs"]["valid_starts"]!=starts:
        raise ValueError(f"{ROUND1_CONFIG} uses a different narrative development split")
    return cfg,ROUND1_CONFIG


def seed_checkpoint(cfg):
    import torch
    sys.path.insert(0,str(ROOT/"model"))
    from transformer import LanguageModel
    from optimizer import AdamW
    ckpt=torch.load(CHECKPOINT,map_location="cpu",weights_only=True,mmap=True)
    assert ckpt["iteration"]==10000
    model=LanguageModel(**cfg["model_configs"],device="cpu",dtype=torch.float32)
    model.load_state_dict(ckpt["model_state"],strict=True)
    opt_cfg=cfg["optimizer_configs"]
    optimizer=AdamW(model.parameters(),opt_cfg["alpha"],opt_cfg["beta1"],opt_cfg["beta2"],opt_cfg["eps"],opt_cfg["lamda"])
    rng=np.random.default_rng(SEED)
    initial=RUN.parent/"round1_seed.pt"
    with initial.open("xb") as file:
        torch.save(dict(model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),
                        iteration=0,rng=rng.bit_generator.state),file)
    return initial

def fit():
    if not (DATA/"train_mix.npy").is_file():
        raise FileNotFoundError("Expected new corpus and old-history replay")
    RUN.mkdir(parents=True)
    cfg,config_path=training_config()
    initial=seed_checkpoint(cfg)
    gpu=gpu_gate(preferred=3)
    emit("TRAIN_START",gpu=gpu[0],free_mib=gpu[2],config=str(config_path.relative_to(ROOT)),steps=STEPS)
    env=os.environ|dict(CUDA_VISIBLE_DEVICES=gpu[1],OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
    cmd=[sys.executable,"-B","-u",str(BASE/"runtime.py"),"train-child","--train_data",str(DATA/"train_mix.npy"),
         "--valid_data",str(DATA/"dev.npy"),"--save_dir",str(RUN),"--configs",str(config_path),
         "--dtype","fp32","--device","cuda:0","--optimizer","Adam","--seed",str(SEED),"--check_point",str(initial)]
    rows=[]
    values=[]
    peak={}
    snapshots=[]
    start=time.perf_counter()
    with (ROOT/"model_runs/logs/classical_chinese/classical_narrative_round1.log").open("x",encoding="utf-8",buffering=1) as log:
        with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
            for raw in child.stdout:
                log.write(raw)
                line=raw.strip()
                if m:=re.fullmatch(r"(\d+\.\d+): iteration: (\d+), loss: (\S+)",line):
                    step=int(m[2])+1
                    loss=float(m[3])
                    rows.append((step,float(m[1]),loss))
                    if not math.isfinite(loss):
                        emit("NONFINITE",step=step,loss=str(loss))
                        child.send_signal(signal.SIGTERM)
                        break
                elif m:=re.fullmatch(r"(\d+\.\d+): 验证集loss (\S+)",line):
                    value=float(m[2])
                    values.append(dict(step=rows[-1][0],loss=value))
                    emit("TRAIN_VALID",step=rows[-1][0],loss=value)
                elif "检查点保存" in line and rows[-1][0] in {1000,2000,3000}:
                    dest=RUN/f"step{rows[-1][0]}.pt"
                    shutil.copyfile(RUN/"best.pt",dest)
                    snapshots.append(str(dest.relative_to(ROOT)))
                elif line.startswith("CUDA_METRICS "):
                    peak=json.loads(line.split(" ",1)[1])
                if deadline_passed(DEADLINE):
                    child.send_signal(signal.SIGTERM)
                    break
            code=child.wait(timeout=20)
    wall=time.perf_counter()-start
    assert code==0 and rows[-1][0]==len(rows)==STEPS and (RUN/"last.pt").is_file()
    active=[b[1]-a[1] for a,b in zip(rows,rows[1:]) if a[0]>=50 and a[0]%500]
    stats=dict(steps=STEPS,gpu=gpu[0],seconds=wall,batch=BATCH,context=CONTEXT,sampled_token_positions=STEPS*BATCH*CONTEXT,
        active_tokens_per_sec=len(active)*BATCH*CONTEXT/sum(active),peak=peak,validations=values,snapshots=snapshots,
        last_train_loss=sum(r[2] for r in rows[-100:])/100)
    write_json(RUN/"training_result.json",stats)
    emit("TRAIN_DONE",**stats)
    subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),"dev"],env=env,check=True)
    emit("DEVELOPMENT_DONE")

def evaluate(split, chosen=None):
    import torch
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu=gpu_gate(preferred=3)
        os.environ["CUDA_VISIBLE_DEVICES"]=gpu[1]
    sys.path[:0]=[str(BASE),str(ROOT/"model")]
    from runtime import setup_child
    setup_child()
    from inference import eval_model,naive_decode
    from transformer import LanguageModel
    from prepare import init_worker
    import prepare

    init_worker()
    tokenizer=prepare.TOK
    cfg=json.loads((ROUND1_CONFIG).read_text())
    model=LanguageModel(**cfg["model_configs"],device="cuda",dtype=torch.float32)
    source=DATA/(split+".npy")
    starts=stored_report("classical_chinese", f"narrative/{split}_windows")
    context=256 if split=="dev" else 128
    pick=DEVELOPMENT if split=="dev" else HELDOUT
    checkpoints=[CHECKPOINT]
    if split=="dev":
        checkpoints+=sorted(RUN.glob("step*.pt"))+[RUN/"best.pt",RUN/"last.pt"]
    else:
        checkpoints+=[chosen]
    summary=[]
    seen=set()
    temp=.72
    for ckptpath in checkpoints:
        state=torch.load(ckptpath,map_location="cpu",weights_only=True,mmap=True)
        step=state["iteration"]
        ckptkey=(step,ckptpath.parent)
        if ckptkey in seen:
            continue
        seen.add(ckptkey)
        model.load_state_dict(state["model_state"],strict=True)
        scores={domain:eval_model(model,source,context,windows) for domain,windows in starts.items()}
        cases=[]
        for i,(genre,prompt) in enumerate(pick):
            text=naive_decode(tokenizer,model,temp,prompt,.90,max_tokens=144,seed=336+i)
            compact="".join(text.split())
            blocks=[compact[j:j+5] for j in range(len(compact)-4)]
            cases.append({
                "genre":genre,"prompt":prompt,"continuation":text,"chars":len(compact),
                "sentence_endings":sum(compact.count(c) for c in "。！？"),
                "exact_5gram_repeat_ratio":1-len(set(blocks))/len(blocks) if blocks else 0,
                "clean_end":bool(re.search(r"[。！？](?:[」』）])?$",compact)),
            })
        row=dict(path=str(ckptpath.relative_to(ROOT)),step=step,loss=scores,samples=cases,
                 mean_chars=sum(s["chars"] for s in cases)/len(cases),
                 complete_sentence_end=sum(s["clean_end"] for s in cases))
        summary.append(row)
        emit("EVALUATED",split=split,path=row["path"],step=step,loss=scores,mean_chars=row["mean_chars"],
             ended_on_sentence=row["complete_sentence_end"])
    report=dict(split=split,window_context=context,windows_by_domain={k:len(v) for k,v in starts.items()},
                temperature=temp,top_p=.90,max_new_tokens=144,results=summary)
    save_report("classical_chinese", "narrative/round1_"+split, report, replace=False)

if __name__=="__main__":
    if sys.argv[1:]==["dev"]:
        evaluate("dev")
    elif len(sys.argv)==3 and sys.argv[1]=="test":
        evaluate("test",Path(sys.argv[2]).resolve())
    else:
        fit()
