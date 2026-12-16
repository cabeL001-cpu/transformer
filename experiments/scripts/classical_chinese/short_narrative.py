"""比较短段落续写的多候选采样与自然结束条件。"""

from argparse import ArgumentParser
from collections import Counter
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import report as stored_report, save_report, has_report
import re
import time

from finetune import CHECKPOINT,ROOT,WORK,emit,write_json
from expanded_train import OUT
from narrate import BAD,candidate_score,init_selected

PROMPTS=[
    ("小说","书生夜行，忽遇急雨，乃叩道旁一门。里有老翁，开门延之入，",("翁","雨","客","生")),
    ("小说","渔翁暮归，闻岸边有儿啼，乃泊舟就视。见一童衣湿，独立树下。",("翁","童","儿","舟")),
    ("小说","村人夜闻犬吠，开门视之，见一只白狐困于篱下。其子欲击之，父止之曰：",("狐","子","犬","父")),
    ("小说","客夜迷路，见远处灯火。趋而就之，乃一小寺。老僧问客所由来，",("僧","客","寺","路")),
    ("史传","夏，大雨，河水入城。令见民多困于屋上，乃命吏取舟往救。",("舟","水","民","吏")),
    ("史传","县仓亡粟，吏以罪归于守门者。县令按其簿，知守门者是日不在，乃召吏问之。",("粟","吏","簿","令")),
    ("史传","使者将渡江，舟人为风所阻。使者使众且休于岸上，自往问津，",("舟","江","风","使")),
    ("小说","商人归家，见门外有一封书，上书其弟之名。发而读之，知其弟病于邻县。",("弟","书","病","商")),
]
STOP=re.compile(r"[。！？]+(?:[」』）])?")

def generate_batch(model,tokenizer,opening,count,seed,maximum):
    import torch

    device=model.norm.weight.device
    eos=tokenizer.reverse_vocab[b"<|endoftext|>"]
    pref=tokenizer.encode(opening.strip())
    limit=model.rope.max_seq_len
    if not 1<=len(pref)<limit:
        raise ValueError(f"Opening uses {len(pref)} tokens, context is {limit}")
    temperatures=(.64,.72,.81,.76,.85,.69,.79,.60)
    modifiers=(.00,.20,.10,.26)
    rng=torch.Generator(device=device).manual_seed(seed)
    endings=[False]*count
    out=[[] for _ in range(count)]
    seen=[{} for _ in range(count)]
    with torch.inference_mode():
        for _ in range(min(maximum,limit-len(pref))):
            active=[i for i in range(count) if not endings[i]]
            if not active:
                break
            length=len(pref)+len(out[active[0]])
            batch=[pref+out[i] for i in active]
            batch+=[[eos]+out[i]+[eos]*(len(pref)-1) for i in active]
            x=torch.tensor(batch,device=device,dtype=torch.long)
            k=len(active)
            logits=model(x)
            conditioned=torch.log_softmax(logits[:k,length-1],dim=-1)
            background=torch.log_softmax(logits[k:,len(out[active[0]])],dim=-1)
            strengths=torch.tensor([modifiers[i%len(modifiers)] for i in active],device=device).unsqueeze(1)
            scores=conditioned+strengths*(conditioned-background)
            scores=torch.where(conditioned>=conditioned.max(dim=-1,keepdim=True).values-4.1,scores,-torch.inf)
            for row,i in enumerate(active):
                counts=Counter(out[i])
                if counts:
                    keys=list(counts)
                    values=torch.tensor([counts[k] for k in keys],device=device)
                    scores[row,keys]-=.26*values+.33*(values-1).clamp(min=0)
                bad=seen[i].get(tuple(out[i][-2:])) if len(out[i])>=2 else None
                if bad:
                    scores[row,list(bad)]=-torch.inf
                if len(out[i])<24:
                    scores[row,eos]=-torch.inf
                if not torch.isfinite(scores[row]).any():
                    scores[row,eos]=0
            temp=torch.tensor([temperatures[i%len(temperatures)] for i in active],device=device).unsqueeze(1)
            probs=torch.softmax(scores/temp,dim=-1)
            values,order=probs.sort(descending=True)
            values=torch.where(values.cumsum(dim=-1)-values<.91,values,0)
            next_ids=order.gather(-1,torch.multinomial(values,1,generator=rng)).flatten().tolist()
            for i,tok in zip(active,next_ids):
                if tok==eos:
                    endings[i]=True
                    continue
                if len(out[i])>=2:
                    seen[i].setdefault(tuple(out[i][-2:]),set()).add(tok)
                out[i].append(tok)
    return [(tokenizer.decode(tokens),done) for tokens,done in zip(out,endings)]

def scored_short(text,anchors,done):
    row=candidate_score(text,anchors,done)
    display=row["text"]
    if len(display)>93:
        ends=[m.end() for m in STOP.finditer(display) if 29<=m.end()<=93]
        if ends:
            display=display[:ends[-1]]
            row=candidate_score(display,anchors,done)|dict(raw=row["raw"],ended_at_original_boundary=False)
    letters="".join(re.findall(r"[\u3400-\u9fff]",display))
    bigrams=[letters[i:i+2] for i in range(len(letters)-1)]
    repeats=Counter(bigrams)
    excess=sum(max(0,n-2) for n in repeats.values())
    close=bool(STOP.search(display) and STOP.search(display[-2:]))
    quotation_penalty=(abs(display.count("「")-display.count("」"))+abs(display.count("『")-display.count("』")))
    row["score"]+=1.1*(row["sentences"]>=2)+.7*close
    row["score"]-=.65*excess+.5*quotation_penalty+1.6*bool(BAD.search(display))
    return row

def run_prompt(model,tokenizer,opening,anchors,count,maximum,seed):
    generated=generate_batch(model,tokenizer,opening,count,seed,maximum)
    scored=[scored_short(text,anchors,done) for text,done in generated]
    return dict(pick=max(range(len(scored)),key=lambda i:scored[i]["score"]),samples=scored)

def compare(checkpoint,count):
    report=[]
    for path in (CHECKPOINT,checkpoint):
        now=time.perf_counter()
        model,tokenizer,step=init_selected(path)
        from inference import naive_decode
        cases=[]
        for i,(genre,opening,anchors) in enumerate(PROMPTS):
            plain=naive_decode(tokenizer,model,.72,opening,.9,max_tokens=74,seed=811+i)
            selected=run_prompt(model,tokenizer,opening,anchors,count,74,811+i)
            cases.append(dict(genre=genre,opening=opening,anchors=anchors,plain=plain,**selected))
        report.append(dict(checkpoint=str(path.relative_to(ROOT)),step=step,seconds=time.perf_counter()-now,tests=cases))
        emit("SHORT_SAMPLES_READY",path=str(path.relative_to(ROOT)),step=step)
        del model
    save_report("classical_chinese", "narrative/short_independent", dict(candidates=count,models=report), replace=False)

def main():
    parser=ArgumentParser()
    parser.add_argument("--benchmark",action="store_true")
    parser.add_argument("--opening")
    parser.add_argument("--anchor",action="append",default=[])
    parser.add_argument("--candidates",type=int,default=10,choices=range(1,17))
    parser.add_argument("--max-tokens",type=int,default=74,choices=range(24,151))
    parser.add_argument("--seed",type=int,default=811)
    args=parser.parse_args()
    if args.benchmark:
        compare(OUT/"best.pt",args.candidates)
    elif args.opening:
        model,tokenizer,_=init_selected(OUT/"best.pt")
        result=run_prompt(model,tokenizer,args.opening,args.anchor,args.candidates,args.max_tokens,args.seed)
        print(result["samples"][result["pick"]]["text"])
    else:
        parser.error("--opening or --benchmark is required")

if __name__=="__main__":
    main()
