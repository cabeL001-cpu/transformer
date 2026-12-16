"""从史传和小说段落构造带可选情节提示的续写训练样本。"""

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_deadline import deadline_passed
from experiment_store import report as stored_report, save_report, has_report
import random
import re
import time

import numpy as np

from finetune import BASE, CHECKPOINT, DATA, DEADLINE, ROUND1_CONFIG, ROOT, RUN, SEED, WORK, emit, gpu_gate, write_json

from prepare import DOCUMENTS

OUT=ROOT / "model_runs/dec14_classical_narrative/continuation"
N_STEPS=1500
CONTEXT=224
BATCH=16
WINDOW=80
GROUPS=("history","fiction")
GENRES={"history":"史传","fiction":"小说"}
SENTENCE=re.compile(r"[^。！？]+[。！？]+[」』）]?")
CLAUSE=re.compile(r"[\u3400-\u9fff]{4,16}[，。；！？]")
ACTION=re.compile("[取遣知出归入止顾乃遂命使逃杀破迎救伏夜闻告问识启渡归付释]")
SLOTS={
    "history":[
        ("河堤决，郡守遣李生按视下游。李生见数家屋已没，顾问左右曰：","先救堤外百姓；分舟运人；夜宿高地"),
        ("幕府急征粮，督邮楚彦至北县，见仓中旧簿与所储不合。","封仓候核；两吏招认；还民余粟"),
        ("山中有盗，县令不知所居。樵者张元持一木牌至县，言路旁拾得。","牌上有姓名；令吏访村；于旧庙捕盗"),
        ("大军渡河，舟人索价倍于常日。主将卢恭闻之，召舟人问其故。","舟损须修；先给修船之资；定渡价"),
    ],
    "fiction":[
        ("客温生夜行迷路，见路旁荒井有灯，近视之，灯系一竹篮之侧。","篮中有幼童；以绳救出；次日送归"),
        ("书生夜在寺中读书，有少年叩门。衣履尽湿，且言追者将至。","藏少年于书架后；追者寻不见；少年赠书而别"),
        ("归客宋五薄暮入山，见路畔有古亭，亭中一老妪独煮粥。","老妪指路；宋五避过山洪；翌日携米答谢"),
        ("钱生少孤，偶见旧匣中有父书一纸，言园北古井下藏有契券。","夜往古井；取出田契；归田于故人"),
    ],
}
INDEPENDENT={
    "history":[
        ("桃源县岁饥，县令郭公开仓，吏言粮只足五日。郭公问诸乡为何未至，","桥毁阻路；命工搭桥；乡民得粮"),
        ("卢县有争田者，兄弟各持一券。县丞郑衡阅之，见所书界址皆合，唯年月不同。","召里正问旧界；验出伪券；兄弟和解"),
        ("婺州久雨，城外驿道忽断。守将张安将出巡，闻后溪尚有未归的运粮队。","派人寻粮队；绕山归来；翌日修道"),
        ("少尹梁毅夜得告书，谓库吏私卖官布。毅问库吏，则言布已分给城中贫户。","访贫户得实；查明诬告；免库吏罪"),
    ],
    "fiction":[
        ("徐生宿荒寺，夜闻殿后有哭声。提灯往视，见一老僧立于枯井旁。","僧求井中木匣；生取匣；匣为故人遗物"),
        ("渔人卫翁泊舟溪口，见小舟覆于石下，一人抱木呼救。","救人上舟；送归邻村；返见旧舟"),
        ("女医沈氏过南山，见一女子卧道旁，色甚白。沈氏下马问之。","女子为蛇所伤；沈氏敷药；女子家人来迎"),
        ("旅人苏舟归家，途经旧驿，壁间新有一诗，落款乃早亡之友。","问驿卒知题诗者；寻到故友之子；携书信归"),
    ],
}

def format_input(domain, opening, hints):
    return f"体裁：{GENRES[domain]}\n开端：{opening.strip()}\n线索：{hints.strip() or '无'}\n续文："

def useful_hints(answer):
    chunks=[s[:-1] for s in CLAUSE.findall(answer)]
    if not chunks:
        return ""
    positions=[i for i in range(len(chunks)) if ACTION.search(chunks[i])]
    if not positions:
        positions=list(range(len(chunks)))
    chosen=[positions[0]] if len(positions) == 1 else [positions[0],positions[-1]]
    return "；".join(chunks[i][:11] for i in chosen)

def extract_pairs(split):
    randomizer=random.Random(SEED+(1 if split=="train" else 10))
    for line in (DOCUMENTS/(split+".jsonl")).open(encoding="utf-8"):
        record=json.loads(line)
        s=[part.strip() for part in SENTENCE.findall(record["text"].replace("\n",""))]
        if len(s)<3:
            continue
        maximum=min(6,1+len(s)//8)
        indices=[0]
        if maximum>1 and len(s)>7:
            indices+=sorted(randomizer.sample(range(1,len(s)-3),k=min(maximum-1,len(s)-4)))
        for i in indices:
            opening=s[i]
            last=min(len(s),i+randomizer.choice((4,5,6,7)))
            if len(opening)<19 and (last-i)>=4:
                opening+=s[i+1]
                pos=i+2
            else:
                pos=i+1
            reply=[]
            for piece in s[pos:last]:
                if reply and len("".join(reply))+len(piece)>125:
                    break
                reply.append(piece)
            continuation="".join(reply)
            if len(opening)<12 or len(opening)>100 or len(continuation)<29 or len(reply)<2:
                continue
            if len(continuation)>170:
                continue
            hints=useful_hints(continuation) if randomizer.random()<0.72 else ""
            yield record["domain"],opening,hints,continuation

def tensor_examples(tokenizer, split):
    eos=tokenizer.reverse_vocab[b"<|endoftext|>"]
    examples=defaultdict(list)
    for domain,opening,hints,answer in extract_pairs(split):
        prefix=tokenizer.encode(format_input(domain,opening,hints))
        remainder=tokenizer.encode(answer)+[eos]
        ids=prefix+remainder
        if not len(prefix)<len(ids)<=CONTEXT+1:
            continue
        inputs=np.full(CONTEXT+1,eos,dtype=np.int64)
        mask=np.zeros(CONTEXT,dtype=np.bool_)
        inputs[:len(ids)]=ids
        mask[len(prefix)-1:len(ids)-1]=True
        examples[domain].append((inputs,mask))
    assert all(len(examples[d])>=48 for d in GROUPS),{d:len(examples[d]) for d in GROUPS}
    return examples

def runtime():
    import torch
    sys.path[:0]=[str(BASE),str(ROOT/"model")]
    from runtime import setup_child
    setup_child()
    from prepare import init_worker
    import prepare
    init_worker()
    return torch,prepare.TOK

def init_from(torch, path):
    from transformer import LanguageModel
    config=json.loads((ROUND1_CONFIG).read_text())
    model=LanguageModel(**config["model_configs"],device="cuda",dtype=torch.float32)
    state=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    model.load_state_dict(state["model_state"],strict=True)
    return model,state["iteration"]

def batch_examples(batch):
    import torch
    tokens=torch.as_tensor(np.stack([e[0] for e in batch]),device="cuda")
    mask=torch.as_tensor(np.stack([e[1] for e in batch]),device="cuda")
    return tokens[:,:-1], tokens[:,1:], mask

def seed_to_gpu():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu=gpu_gate(preferred=3)
        os.environ["CUDA_VISIBLE_DEVICES"]=gpu[1]
        return gpu
    return None

def eval_supervised(model, valid):
    import torch
    from loss import cross_entropy
    scores={}
    model.eval()
    with torch.inference_mode():
        for domain, rows in valid.items():
            n=0
            total=0.
            for start in range(0,len(rows),BATCH):
                ids,target,mask=batch_examples(rows[start:start+BATCH])
                y=model(ids)
                count=int(mask.sum().item())
                total+=cross_entropy(y[mask],target[mask]).item()*count
                n+=count
            scores[domain]=total/n
    model.train()
    return scores

def save_atomic(torch, model, opt, step, path):
    temp=path.with_suffix(".pending")
    torch.save(dict(model_state=model.state_dict(),optimizer_state=opt.state_dict(),iteration=step),temp)
    os.replace(temp,path)

def fit():
    if not has_report("classical_chinese", "narrative/round1_dev"):
        raise FileNotFoundError("Round 1 development samples are required.")
    gpu=seed_to_gpu()
    torch,tokenizer=runtime()
    from optimizer import AdamW,gradient_clipping,learning_rate_schedule
    from loss import cross_entropy
    OUT.mkdir(parents=True)
    ckpt=RUN/"best.pt"
    model,upstream_step=init_from(torch,ckpt)
    rng=np.random.default_rng(SEED+22)
    training=tensor_examples(tokenizer,"train")
    validation=tensor_examples(tokenizer,"dev")
    valid={d:[validation[d][int(i)] for i in rng.choice(len(validation[d]),size=48,replace=False)] for d in GROUPS}
    train_ids=np.load(DATA/"train_mix.npy",mmap_mode="r")
    mixmask=np.ones(CONTEXT,dtype=np.bool_)
    lr_peak,lr_end,warmup=2e-4,2e-5,100
    opt=AdamW(model.parameters(),lr_peak,.9,.98,1e-8,.05)
    meta=dict(steps=N_STEPS,batch=BATCH,context=CONTEXT,peak_lr=lr_peak,end_lr=lr_end,warmup=warmup,
        upstream_checkpoint=str(ckpt.relative_to(ROOT)),upstream_step=upstream_step,
        examples={d:len(training[d]) for d in GROUPS},original_replay_every=8,
        conditioned_task="Continue original narrative segments with optional plot cues extracted from their own text")
    write_json(OUT/"training_config.json",meta)
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    initial=eval_supervised(model,valid)
    history=[dict(step=0,loss=initial)]
    best=math.inf
    emit("CONT_START",gpu=gpu[0] if gpu else None,initial=initial,**meta)
    rolling=[]
    for step in range(1,N_STEPS+1):
        if deadline_passed(DEADLINE):
            raise TimeoutError("Continuation deadline reached")
        if step%8==0:
            pieces=[(np.array(train_ids[i:i+CONTEXT+1],dtype=np.int64),mixmask)
                    for i in rng.integers(0,len(train_ids)-CONTEXT,size=BATCH)]
        else:
            pieces=[training[d][int(i)] for d in GROUPS
                    for i in rng.integers(len(training[d]),size=BATCH//len(GROUPS))]
        x,y,mask=batch_examples(pieces)
        logits=model(x)
        loss=cross_entropy(logits[mask],y[mask])
        opt.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(),1.0,1e-6)
        for group in opt.param_groups:
            group["alpha"]=learning_rate_schedule(step-1,lr_peak,lr_end,warmup,N_STEPS)
        opt.step()
        v=loss.item()
        if not math.isfinite(v):
            raise FloatingPointError((step,v))
        rolling.append(v)
        if step%50==0:
            emit("CONT_STEP",step=step,mean_loss=sum(rolling)/len(rolling))
            rolling.clear()
        if step%250==0:
            score=eval_supervised(model,valid)
            history.append(dict(step=step,loss=score))
            emit("CONT_VALID",step=step,loss=score)
            if sum(score.values())/len(score)<best:
                best=sum(score.values())/len(score)
                save_atomic(torch,model,opt,step,OUT/"best.pt")
            if step in {500,1000}:
                torch.save(dict(model_state=model.state_dict(),iteration=step),OUT/f"step{step}.pt")
    save_atomic(torch,model,opt,N_STEPS,OUT/"last.pt")
    elapsed=time.perf_counter()-start
    stats=meta|dict(seconds=elapsed,peak_gib=torch.cuda.max_memory_allocated()/2**30,history=history)
    write_json(OUT/"training_result.json",stats)
    emit("CONT_TRAIN_DONE",seconds=elapsed,peak_gib=stats["peak_gib"])
    evaluate("development")

def stock_generate(model, tokenizer, domain, opening, hints, seed, maximum=144, temperature=.72):
    from inference import naive_decode
    return naive_decode(tokenizer,model,temperature,format_input(domain,opening,hints),.90,
                        max_tokens=maximum,seed=seed).strip()

def evaluate(part, target=None):
    seed_to_gpu()
    torch,tokenizer=runtime()
    from inference import eval_model,naive_decode
    slots=SLOTS if part=="development" else INDEPENDENT
    ckpts=[RUN/"best.pt",OUT/"best.pt",OUT/"step500.pt",OUT/"step1000.pt",OUT/"last.pt"] if part=="development" else [CHECKPOINT,RUN/"best.pt",target]
    seen=set()
    stats=[]
    heldout=stored_report("classical_chinese", "narrative/test_windows")
    for ckpt in ckpts:
        model,step=init_from(torch,ckpt)
        key=(ckpt.parent,step)
        if key in seen:
            continue
        seen.add(key)
        model.eval()
        rows=[]
        for domain in GROUPS:
            for i,(opening,hints) in enumerate(slots[domain]):
                out=stock_generate(model,tokenizer,domain,opening,hints,336+i)
                raw=None
                no_hints=None
                if part=="independent":
                    raw=naive_decode(tokenizer,model,.72,opening,.90,max_tokens=144,seed=336+i).strip()
                    no_hints=stock_generate(model,tokenizer,domain,opening,"",336+i)
                rows.append(dict(domain=domain,opening=opening,hints=hints,continuation=out,
                                 plain_continuation=raw,no_hints_continuation=no_hints))
        item=dict(checkpoint=str(ckpt.relative_to(ROOT)),step=step,outputs=rows)
        if part=="independent":
            item["next_token_loss"]={d:eval_model(model,DATA/"test.npy",128,heldout[d]) for d in GROUPS}
        stats.append(item)
        emit("CONT_EVALUATED",split=part,checkpoint=str(ckpt.relative_to(ROOT)),step=step)
        del model
    save_report("classical_chinese", f"narrative/continuation_{part}", stats, replace=False)

if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="independent":
        evaluate("independent",Path(sys.argv[2]).resolve())
    else:
        fit()
