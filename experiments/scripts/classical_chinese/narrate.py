"""比较叙事检查点的独立窗口损失与固定开头生成样例。"""

from argparse import ArgumentParser
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import report as stored_report, save_report, has_report
import math
import re
import time

from finetune import BASE,CHECKPOINT,DATA,ROOT,WORK,emit,write_json
from expanded_train import CONFIG,OUT,create_model,setup,vectorized_forward

CASES=[
    ("史传","县令顾延闻西桥坏，老弱不得入城，乃遣吏视之。吏归曰：「桥可修，然木少。」延曰：",
     ("桥","木","顾延"),"县令针对桥已坏而木不足作出安排，百姓得以过桥或获得安置"),
    ("史传","吏报仓粟少百斛。县丞沈直查其旧簿，知前月水灾，所出之粟犹有收领之人。乃遣一吏问于里正，",
     ("粟","里正","沈直"),"核对赈粮去向并处理短缺，县丞或派出的吏继续推动同一件事"),
    ("史传","使者陆衡暮至河边，见渡口无舟。问之，舟人言桥下系舟，待急流退而后可渡。衡乃",
     ("舟","河","陆衡"),"使者针对急流和待渡作有因果的决定，情节保持在同一渡口"),
    ("小说","渔翁夜归，忽闻芦苇中有人呼救。移舟近之，见一童子抱木浮水，自言舟覆。翁乃",
     ("童","舟","翁"),"渔翁救助落水孩子，叙事继续围绕救援或送还"),
    ("小说","书生陈简暮雨投宿古寺，寺中唯老僧一人。僧与之火，又告曰：「东廊屋漏，勿置书囊其下。」简从其言，",
     ("书","僧","寺"),"书囊、漏雨或二人的相处产生一个后续事件，人物稳定"),
    ("小说","客夜迷于山道，见一老妇秉灯独坐。客问归路，老妇指溪上木桥曰：「循桥东行，顷刻可到村中。」",
     ("老妇","桥","客"),"旅客按提示走向木桥或村中，事件能接续"),
]

STOP=re.compile(r"[。！？]+(?:[」』）])?")
BAD=re.compile(r"[�\x00-\x08]|体裁：|续文：|線索：|线索：")

def candidate_score(text, anchors, natural_stop):
    compact=re.sub(r"\s+","",text)
    endings=list(STOP.finditer(compact))
    display=compact[:endings[-1].end()] if endings else compact
    chunks=[display[i:i+5] for i in range(len(display)-4)]
    repeats=1-len(set(chunks))/max(1,len(chunks)) if chunks else 0
    matched=sum(term in display for term in anchors)
    enough=32<=len(display)<=165 and len(endings)>=2
    strength=1.6*matched+1.6*int(enough)+0.4*natural_stop+0.006*min(95,len(display))-9*repeats
    strength-=2.0*bool(BAD.search(display))
    return dict(text=display,raw=compact,natural_stop=natural_stop,matched_anchors=matched,score=strength,
                ended_at_original_boundary=(display==compact),sentences=len(endings),chars=len(display))

def draw(model, tokenizer, opening, seed, max_new, temperature):
    import torch
    eos=tokenizer.reverse_vocab[b"<|endoftext|>"]
    prompt=tokenizer.encode(opening.strip())
    max_len=model.rope.max_seq_len
    if not 1<=len(prompt)<max_len:
        raise ValueError(f"Opening uses {len(prompt)} tokens and model context is {max_len}")
    gen=torch.Generator(device=model.norm.weight.device).manual_seed(seed)
    q=[]
    fourgram={}
    stopped=False
    device=model.norm.weight.device
    with torch.inference_mode():
        for _ in range(min(max_new,max_len-len(prompt))):
            full=prompt+q
            simple=[eos]+q
            pad=[eos]*(len(full)-len(simple))
            ids=torch.tensor([full,simple+pad],device=device,dtype=torch.long)
            logits=model(ids)
            conditioned=torch.log_softmax(logits[0,len(full)-1],dim=-1)
            background=torch.log_softmax(logits[1,len(simple)-1],dim=-1)
            scores=conditioned+.62*(conditioned-background)
            scores=torch.where(conditioned>=conditioned.max()-4.2,scores,-torch.inf)
            forbidden=fourgram.get(tuple(q[-3:])) if len(q)>=3 else None
            if forbidden:
                scores[list(forbidden)]=-torch.inf
            if len(q)<28:
                scores[eos]=-torch.inf
            if not torch.isfinite(scores).any():
                break
            probs=torch.softmax(scores/temperature,dim=-1)
            values,order=probs.sort(descending=True)
            selected=values.cumsum(0)-values<.9
            values=torch.where(selected,values,0)
            token=int(order[torch.multinomial(values,1,generator=gen)].item())
            if token==eos:
                stopped=True
                break
            if len(q)>=3:
                fourgram.setdefault(tuple(q[-3:]),set()).add(token)
            q.append(token)
    return tokenizer.decode(q),stopped

def best_candidate(model,tokenizer,opening,anchors,candidates,max_new,seed):
    rows=[]
    for i in range(candidates):
        temperature=(.67,.76,.83,.72)[i%4]
        text,finished=draw(model,tokenizer,opening,seed+37*i,max_new,temperature)
        rows.append(candidate_score(text,anchors,finished)|dict(seed=seed+37*i,temperature=temperature))
    return dict(selected=max(range(len(rows)),key=lambda i:rows[i]["score"]),candidates=rows)

def init_selected(checkpoint):
    torch,_=setup()
    import layers
    from prepare import init_worker
    import prepare
    layers.MHA.forward=vectorized_forward
    init_worker()
    cfg=json.loads(CONFIG.read_text())
    model,step=create_model(torch,cfg,checkpoint)
    model.eval()
    return model,prepare.TOK,step

def benchmark(chosen):
    torch,slot=setup()
    import layers
    from inference import eval_model,naive_decode
    from prepare import init_worker
    import prepare
    layers.MHA.forward=vectorized_forward
    init_worker()
    cfg=json.loads(CONFIG.read_text())
    windows=stored_report("classical_chinese", "narrative/test_windows")
    output=[]
    for path in (CHECKPOINT,chosen):
        t=time.perf_counter()
        model,step=create_model(torch,cfg,path)
        model.eval()
        score={k:eval_model(model,DATA/"test.npy",128,v) for k,v in windows.items()}
        cases=[]
        for i,(genre,opening,anchors,goal) in enumerate(CASES):
            seed=4242+i
            plain=naive_decode(prepare.TOK,model,.72,opening,.90,max_tokens=108,seed=seed)
            result=best_candidate(model,prepare.TOK,opening,anchors,4,108,seed)
            cases.append(dict(genre=genre,opening=opening,goal=goal,anchors=anchors,plain=plain,**result))
        output.append(dict(checkpoint=str(path.relative_to(ROOT)),step=step,independent_loss=score,seconds=time.perf_counter()-t,cases=cases))
        emit("NARRATIVE_TESTED",checkpoint=str(path.relative_to(ROOT)),step=step,loss=score)
        del model
    report=dict(gpu=slot[0] if slot else None,context_lookahead_weight=.62,windows_by_domain={k:len(v) for k,v in windows.items()},rows=output)
    save_report("classical_chinese", "narrative/expanded_independent", report, replace=False)

def main():
    parser=ArgumentParser()
    parser.add_argument("--opening")
    parser.add_argument("--anchor",action="append",default=[])
    parser.add_argument("--checkpoint",type=Path,default=OUT/"best.pt")
    parser.add_argument("--candidates",type=int,default=4,choices=range(1,9))
    parser.add_argument("--max-tokens",type=int,default=108)
    parser.add_argument("--seed",type=int,default=4242)
    parser.add_argument("--benchmark",action="store_true")
    args=parser.parse_args()
    if args.benchmark:
        benchmark(args.checkpoint.resolve())
    else:
        if not args.opening:
            parser.error("--opening is required")
        if not 1<=args.max_tokens<=192:
            parser.error("--max-tokens must be between 1 and 192")
        model,tok,_=init_selected(args.checkpoint.resolve())
        result=best_candidate(model,tok,args.opening,args.anchor,args.candidates,args.max_tokens,args.seed)
        print(result["candidates"][result["selected"]]["text"])

if __name__=="__main__":
    main()
