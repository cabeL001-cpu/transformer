"""在扩展语料或史书回放语料上继续训练，并记录开发集采样。"""

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_deadline import deadline_passed
from experiment_store import report as stored_report, save_report, has_report
import time

import numpy as np

from finetune import BATCH, BASE, CONTEXT, DATA, DEADLINE, DEVELOPMENT, ROUND1_CONFIG, ROOT, RUN, SEED, WORK, emit, gpu_gate, write_json

from prepare import DOCUMENTS

MODE=os.environ.get("CS336_NARRATIVE_MODE","expanded")
if MODE not in {"expanded","broad_replay"}:
    raise ValueError(f"Unknown narrative experiment mode {MODE}")
MODEL_ROOT=ROOT/"model_runs/dec14_classical_narrative"
OUT=MODEL_ROOT/MODE
BROAD=MODE=="broad_replay"
STEPS=12000 if BROAD else 6500
LR_MAX=1.6e-4 if BROAD else 2.2e-4
LR_MIN=2e-5
WARM=300 if BROAD else 250
PATIENCE=3500 if BROAD else 2500
CONFIG=ROUND1_CONFIG

def vectorized_forward(self, x):
    import torch
    import torch.nn.functional as F
    length=x.shape[-2]
    packed=self.project(x).reshape(*x.shape[:-1],3,self.num_heads,self.d_k)
    q,k,v=(w.transpose(-3,-2) for w in packed.unbind(-3))
    pos=torch.arange(length,device=x.device)
    q=self.rope(q,pos)
    k=self.rope(k,pos)
    out=F.scaled_dot_product_attention(q,k,v,is_causal=True)
    return self.W_O(out.transpose(-3,-2).reshape(*x.shape[:-1],self.d_model))

def setup():
    slot=None
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        slot=gpu_gate(preferred=3)
        os.environ["CUDA_VISIBLE_DEVICES"]=slot[1]
    sys.path[:0]=[str(BASE),str(ROOT/"model")]
    from runtime import setup_child
    torch=setup_child()
    return torch,slot

def create_model(torch, cfg, checkpoint):
    from transformer import LanguageModel
    state=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
    model=LanguageModel(**cfg["model_configs"],device="cuda",dtype=torch.float32)
    model.load_state_dict(state["model_state"],strict=True)
    return model,state["iteration"]

def verify_and_enable(torch, model):
    import layers
    generator=torch.Generator(device="cuda").manual_seed(202612)
    ids=torch.randint(0,8192,(2,71),generator=generator,device="cuda")
    block=model.blocks[0].attention
    z=torch.randn(2,38,512,generator=generator,device="cuda").requires_grad_()
    model.eval()
    with torch.inference_mode():
        baseline=model(ids)
    old=block(z)
    old_grad=torch.autograd.grad(old.square().mean(), z, retain_graph=False)[0]
    new=vectorized_forward(block,z)
    new_grad=torch.autograd.grad(new.square().mean(), z, retain_graph=False)[0]
    torch.testing.assert_close(old,new,rtol=3e-4,atol=1e-5)
    torch.testing.assert_close(old_grad,new_grad,rtol=4e-4,atol=1e-6)
    layers.MHA.forward=vectorized_forward
    with torch.inference_mode():
        vector=model(ids)
    torch.testing.assert_close(baseline,vector,rtol=3e-4,atol=3e-5)
    emit("VERIFIED_FORWARD",max_logit_delta=float((baseline-vector).abs().max()),
         max_layer_grad_delta=float((old_grad-new_grad).abs().max()))
    model.train()

def train():
    torch,slot=setup()
    from inference import eval_model
    from optimizer import AdamW,gradient_clipping,learning_rate_schedule
    from loss import cross_entropy
    from train_tools import data_loader,save_checkpoint

    manifest=json.loads((DOCUMENTS/"expanded_manifest.json").read_text())
    path=DATA/"expanded_train.npy"
    tokens=np.load(path,mmap_mode="r")
    assert len(tokens)==manifest["total_tokens"]
    cfg=json.loads(CONFIG.read_text())
    initial=(MODEL_ROOT/"expanded/best.pt") if BROAD else (RUN/"best.pt")
    replay=np.load(DATA/"legacy_full_history.npy",mmap_mode="r") if BROAD else None
    model,upstream_step=create_model(torch,cfg,initial)
    verify_and_enable(torch,model)
    rng=np.random.default_rng(SEED+111)
    optimizer=AdamW(model.parameters(),LR_MAX,.9,.98,1e-8,.07)
    OUT.mkdir(parents=True)
    monitor=stored_report("classical_chinese", "narrative/dev_windows")
    starts=sorted(monitor["history"]+monitor["fiction"])
    initial_loss=eval_model(model,DATA/"dev.npy",CONTEXT,starts)
    emit("EXPANDED_START",gpu=slot[0] if slot else None,upstream_step=upstream_step,
         training_tokens=len(tokens),replay_tokens=len(replay) if replay is not None else 0,
         steps=STEPS,baseline_dev_loss=initial_loss,mode=MODE)
    timer=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    recent=[]
    earliest=0
    best=initial_loss if BROAD else math.inf
    validations=[]
    def persist(step, final_path):
        temporary=final_path.with_suffix(".pending")
        save_checkpoint(model,optimizer,step,temporary,rng)
        os.replace(temporary,final_path)
    for step in range(1,STEPS+1):
        if deadline_passed(DEADLINE):
            raise TimeoutError("Training deadline reached")
        dataset=replay if replay is not None and step%3==0 else tokens
        x,y=data_loader(dataset,BATCH,CONTEXT,"cuda",rng)
        out=model(x)
        loss=cross_entropy(out,y)
        optimizer.zero_grad()
        loss.backward()
        gradient_clipping(model.parameters(),1.,1e-6)
        for group in optimizer.param_groups:
            group["alpha"]=learning_rate_schedule(step-1,LR_MAX,LR_MIN,WARM,STEPS)
        optimizer.step()
        v=loss.item()
        if not math.isfinite(v):
            raise FloatingPointError((step,v))
        recent.append(v)
        if step%100==0:
            emit("EXPANDED_STEP",step=step,mean_loss=sum(recent)/len(recent))
            recent=[]
        if step%500==0:
            value=eval_model(model,DATA/"dev.npy",CONTEXT,starts)
            validations.append(dict(step=step,loss=value))
            emit("EXPANDED_VALID",step=step,loss=value)
            if value<best-0.0025:
                best=value
                earliest=step
                persist(step,OUT/"best.pt")
            if step>=PATIENCE and step-earliest>=PATIENCE:
                emit("EXPANDED_EARLY_STOP",step=step,best_step=earliest,best_dev=best)
                break
    persist(step,OUT/"last.pt")
    spent=time.perf_counter()-timer
    report=dict(steps=step,requested_steps=STEPS,gpu=slot[0] if slot else None,
        upstream_step=upstream_step,context=CONTEXT,batch=BATCH,seconds=spent,
        best_step=earliest,best_dev_loss=best,initial_dev_loss=initial_loss,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,lr_max=LR_MAX,lr_min=LR_MIN,
        legacy_replay_every=3 if BROAD else None,upstream_checkpoint=str(initial.relative_to(ROOT)),
        selected_checkpoint=str(((OUT/"best.pt") if earliest else initial).relative_to(ROOT)),validations=validations)
    write_json(OUT/"training_result.json",report)
    emit("EXPANDED_TRAIN_DONE",**report)
    sample()

def sample():
    import torch
    import layers
    from inference import eval_model,naive_decode
    from prepare import init_worker
    import prepare
    from continuation import SLOTS,stock_generate
    layers.MHA.forward=vectorized_forward
    init_worker()
    tokenizer=prepare.TOK
    cfg=json.loads(CONFIG.read_text())
    sets=stored_report("classical_chinese", "narrative/dev_windows")
    candidates=[]
    assessed=set()
    for path in (OUT/"best.pt",OUT/"last.pt"):
        if not path.is_file():
            continue
        model,step=create_model(torch,cfg,path)
        if step in assessed:
            continue
        assessed.add(step)
        score={k:eval_model(model,DATA/"dev.npy",CONTEXT,v) for k,v in sets.items()}
        texts=[]
        for i,(genre,prompt) in enumerate(DEVELOPMENT):
            value=naive_decode(tokenizer,model,.72,prompt,.90,max_tokens=144,seed=336+i)
            texts.append(dict(mode="plain",genre=genre,prompt=prompt,continuation=value))
        for domain, prompts in SLOTS.items():
            for i,(opening,hints) in enumerate(prompts):
                value=stock_generate(model,tokenizer,domain,opening,hints,336+i)
                texts.append(dict(mode="guided",genre=domain,prompt=opening,hints=hints,continuation=value))
        row=dict(checkpoint=str(path.relative_to(ROOT)),step=step,dev_loss=score,outputs=texts)
        candidates.append(row)
        emit("EXPANDED_DEV_SAMPLE",step=step,path=row["checkpoint"],loss=score)
        del model
    save_report("classical_chinese", f"narrative/{MODE}_development", candidates, replace=False)

if __name__=="__main__":
    train()
