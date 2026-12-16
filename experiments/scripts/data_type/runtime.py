"""固定初始化和窗口，对比 TinyStories 三种精度的训练和推理。"""

from datetime import datetime
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_deadline import deadline_passed, read_deadline
from experiment_store import save_report
import re
import runpy
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
EX = ROOT / "experiments/data/data_type"
LOGS = ROOT / "model_runs/logs"
RUNS = ROOT / "model_runs/dec14_experiments"
TINY = ROOT / "model/tokenizer/runs/TinyStories"
TRAIN = TINY / "train_splits/TinyStoriesV2-GPT4-train.npy"
VALID = TINY / "valid_splits/TinyStoriesV2-GPT4-valid.npy"
PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
SEED = 336
DTYPES = ("fp32", "fp16", "bf16")
PYTHON = sys.executable
BASELINE = ROOT / "configs/data_type/tiny_precision.json"
# CS336_DEADLINE bounds GPU waiting and the precision training loop.
DEADLINE = read_deadline("CS336_DEADLINE")

def event(kind, **payload):
    print(kind, json.dumps({"time":datetime.now().astimezone().isoformat(timespec="seconds"), **payload},ensure_ascii=False), flush=True)

def inventory():
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free,utilization.gpu",
                                  "--format=csv,noheader,nounits"],text=True,timeout=8)
    return [(int(i),uuid,int(free),int(util)) for i,uuid,free,util in [[v.strip() for v in r.split(",")] for r in raw.splitlines()]]

def gpu_gate(index=None, prefer_other=None):
    last=None
    announced=False
    while not deadline_passed(DEADLINE):
        available=[r for r in inventory() if r[2]>=14336 and (index is None or r[0]==index)]
        chosen=min(available,key=lambda row:(row[0]==prefer_other,-row[2],row[3])) if available else None
        if chosen and chosen[0]==last:
            return chosen
        if not chosen and not announced:
            event("WAITING_FOR_GPU", free_mib=14336, preferred=index)
            announced=True
        last=chosen[0] if chosen else None
        time.sleep(5)
    raise TimeoutError("GPU availability deadline passed")

def setup_child():
    import torch
    sys.path.insert(0,str(ROOT/"model"))
    assert torch.cuda.is_available()
    gpu=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1,10*1024**3/gpu.total_memory),0)
    return torch

def train_child(args):
    torch=setup_child()
    sys.argv=[str(ROOT/"model/train_model.py"),*args]
    start=time.perf_counter()
    event("CUDA_ENV",torch=torch.__version__,device=torch.cuda.get_device_name(0),
          allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    runpy.run_path(sys.argv[0],run_name="__main__")
    torch.cuda.synchronize()
    event("CUDA_METRICS", seconds=time.perf_counter()-start, allocated_gib=torch.cuda.max_memory_allocated(0)/2**30,
          reserved_gib=torch.cuda.max_memory_reserved(0)/2**30)

def run_train(label,cfg,training,validation,slot,checkpoint=None):
    index,uuid,free,util=slot
    out=RUNS/label
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    cfg=Path(cfg).resolve()
    requested = json.loads(cfg.read_text())["train_configs"]
    precision=label.split("_")[-1]
    assert precision in DTYPES
    cmd=[PYTHON,"-B","-u",str(Path(__file__).resolve()),"train-child","--train_data",str(training),"--valid_data",
         str(validation),"--save_dir",str(out),"--configs",str(cfg),"--dtype",precision,"--device","cuda:0","--optimizer","Adam","--seed",str(SEED)]
    if checkpoint:
        cmd+=["--check_point",str(checkpoint)]
    log=LOGS/("classical_chinese" if label=="classical_fp32" else "data_type")/f"{label}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    event("TRAIN_START",name=label,gpu=index,free_mib=free,utilization_before=util,log=str(log.relative_to(ROOT)))
    rows=[]; vals=[]; nonfinite=False; failed=None; metrics={}
    start=time.perf_counter()
    env=os.environ|{"CUDA_VISIBLE_DEVICES":uuid,"OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"}
    with log.open("x",encoding="utf-8",buffering=1) as file:
        with subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for raw in p.stdout:
                file.write(raw)
                line=raw.strip()
                if m:=re.fullmatch(r"(\d+\.\d+): iteration: (\d+), loss: (\S+)",line):
                    rows.append((int(m[2])+1,float(m[1]),float(m[3])))
                    nonfinite=not math.isfinite(rows[-1][2])
                elif m:=re.fullmatch(r"(\d+\.\d+): (?:验证集|训练集)loss\s+(\S+)",line):
                    vals.append((rows[-1][0],float(m[2])))
                    nonfinite=not math.isfinite(vals[-1][1])
                elif line.startswith("CUDA_METRICS "):
                    metrics=json.loads(line.split(" ",1)[1])
                if nonfinite:
                    p.terminate()
                    break
                if deadline_passed(DEADLINE):
                    failed="deadline"
                    p.terminate()
                    break
            try:
                exit_code=p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                exit_code=p.wait()
    duration=time.perf_counter()-start
    valid_checkpoint=out/"last.pt"
    completed=(exit_code==0 and not nonfinite and len(rows)==requested["max_iteration"] and valid_checkpoint.is_file())
    use=[t2-t1 for (s1,t1,_),(_,t2,_) in zip(rows,rows[1:]) if s1>=50 and s1%500!=0 and t2>t1]
    total=requested["batch_size"]*requested["context_length"]
    result=dict(label=label,gpu=index,dtype=precision,completed=completed,steps=len(rows),elapsed_s=duration,
        training_loop_s=rows[-1][1]-rows[0][1] if len(rows)>1 else None,
        token_rate_active=len(use)*total/sum(use) if use else None,
        token_rate_wall=len(rows)*total/duration,nonfinite=nonfinite,deadline=failed,exit_code=exit_code,
        optimizer_checkpoint=str(valid_checkpoint.relative_to(ROOT)) if completed else None,
        checkpoint_bytes=valid_checkpoint.stat().st_size if completed else None,
        last_train_loss=mean_finite(rows[-100:],2),loss_at_failure_step=rows[-1][0] if nonfinite and rows else None,
        last_native_validation=mean_finite(vals[-1:],1), validations=vals if all(math.isfinite(x) for _,x in vals) else
            [(step,loss if math.isfinite(loss) else None) for step,loss in vals],peak=metrics,log=str(log.relative_to(ROOT)))
    event("TRAIN_RESULT",**result)
    return result

def mean_finite(rows,i):
    return statistics.mean(x[i] for x in rows) if rows and all(math.isfinite(x[i]) for x in rows) else None

def init_tiny():
    import numpy as np
    import torch
    sys.path.insert(0,str(ROOT/"model"))
    from optimizer import AdamW
    from transformer import LanguageModel
    from train_tools import save_checkpoint
    cfg=json.loads(BASELINE.read_text())
    torch.manual_seed(SEED)
    model=LanguageModel(**cfg["model_configs"],device="cpu",dtype=torch.float32)
    o=cfg["optimizer_configs"]
    opt=AdamW(model.parameters(),o["alpha"],o["beta1"],o["beta2"],o["eps"],o["lamda"])
    path=RUNS/"tiny_precision_shared_init.pt"
    if path.is_file():
        saved=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        assert saved["iteration"]==0 and saved["rng"]==np.random.default_rng(SEED).bit_generator.state
        assert all(torch.equal(value,saved["model_state"][name]) for name,value in model.state_dict().items())
    else:
        with path.open("xb") as file:
            save_checkpoint(model,opt,0,file,np.random.default_rng(SEED))
    return path

def width_bench(model, tokens):
    import torch
    device=tokens.device
    def prefill():
        return model(tokens)
    def decode():
        x=tokens[0:1,:32]
        for _ in range(64):
            next_id=model(x)[:,-1].argmax(dim=-1,keepdim=True)
            x=torch.cat((x,next_id),dim=1)
        return x
    def time_it(fn, repeats):
        samples=[]
        for _ in range(repeats):
            torch.cuda.synchronize()
            start=time.perf_counter()
            fn()
            torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
        return statistics.median(samples)
    with torch.inference_mode():
        for _ in range(5):
            prefill()
        decode()
        torch.cuda.reset_peak_memory_stats(device)
        p=time_it(prefill,20)
        d=time_it(decode,5)
        return dict(prefill_batch8_128_ms=p*1000,prefill_token_s=tokens.numel()/p,
                    decode_64_s=d,decode_token_s=64/d,
                    allocated_gib=torch.cuda.max_memory_allocated(device)/2**30)

def tiny_eval_child(results_file):
    torch=setup_child()
    import numpy as np
    from inference import eval_model, naive_decode
    from tokenizer.tokenizer import Tokenizer
    from transformer import LanguageModel
    dtype_map=dict(fp32=torch.float32,fp16=torch.float16,bf16=torch.bfloat16)
    cfg=json.loads(BASELINE.read_text())
    starts=cfg["train_configs"]["valid_starts"]
    model_cfg=cfg["model_configs"]
    shared=torch.load(ROOT/"model_runs/baseline/last.pt",map_location="cpu",weights_only=True,mmap=True)
    valid=np.load(VALID,mmap_mode="r")
    tokens=torch.tensor(np.array([valid[s:s+128] for s in starts[:8]]),dtype=torch.long,device="cuda")
    tokenizer=Tokenizer(None,PATTERN,10000,["<|endoftext|>"],TINY/"vocab.csv",TINY/"merge_rules.txt")
    outputs=[]
    prompts=["One day, Lily found a small box under the tree.","Once upon a time, a little bear wanted to help his friend."]
    for precision in DTYPES:
        dtype=dtype_map[precision]
        model=LanguageModel(**model_cfg,device="cuda",dtype=dtype)
        model.load_state_dict(shared["model_state"],strict=True)
        model.eval()
        score=eval_model(model,VALID,128,starts)
        bench=width_bench(model,tokens)
        samples=[]
        for prompt in prompts:
            samples.append(naive_decode(tokenizer,model,.8,prompt,.9,max_tokens=80,seed=SEED))
        row=dict(dtype=precision,shared_checkpoint_step=shared["iteration"],native_validation_on_shared_weights=score,**bench,samples=samples)
        outputs.append(row)
        event("INFERENCE_RESULT",**row)
        del model
    training=json.loads(Path(results_file).read_text())
    for row in training:
        if row["completed"]:
            model=LanguageModel(**model_cfg,device="cuda",dtype=torch.float32)
            model.load_state_dict(torch.load(ROOT/row["optimizer_checkpoint"],map_location="cpu",weights_only=True,mmap=True)["model_state"],strict=True)
            row["common_fp32_eval_loss"]=eval_model(model,VALID,128,starts)
            event("TRAIN_COMMON_VALIDATION",dtype=row["dtype"],loss=row["common_fp32_eval_loss"])
            del model
    summaries=dict(comparison_gpu=json.loads(os.environ["COMPARISON_GPU"]),seed=SEED,
        baseline_path=str(BASELINE.relative_to(ROOT)),native_precision_training=True,prompt_texts=prompts,
        training=training,inference=outputs,validation_windows=len(starts),validation_context=128)
    save_report("data_type", "precision_results", summaries)

def tiny():
    shared=init_tiny()
    slot=gpu_gate()
    results=[]
    for precision in DTYPES:
        if results:
            slot=gpu_gate(index=slot[0])
        results.append(run_train(f"tiny_baseline_{precision}",BASELINE,TRAIN,VALID,slot,shared))
    records=RUNS/"tiny_training_results.json"
    records.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")
    slot=gpu_gate(index=slot[0])
    env=os.environ|{"CUDA_VISIBLE_DEVICES":slot[1],"COMPARISON_GPU":str(slot[0]),"OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"}
    subprocess.run([PYTHON,"-B","-u",str(Path(__file__).resolve()),"tiny-eval",str(records)],env=env,check=True)
    event("TINY_DONE",results=str((EX/"runs.json").relative_to(ROOT)))

if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="train-child":
        train_child(sys.argv[2:])
    elif mode=="tiny-eval":
        tiny_eval_child(sys.argv[2])
    elif mode=="tiny":
        tiny()
    else:
        raise SystemExit(f"Unknown experiment mode {mode}")
