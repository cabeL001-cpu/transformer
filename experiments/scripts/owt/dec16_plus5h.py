"""记录最后一轮按墙钟调度的 OWT 训练和同窗口复评。历史入口。"""

from pathlib import Path
import os,sys,json,time,math,fcntl,subprocess as sp,datetime,shutil
D=Path("model_runs/dec16_plus5h").resolve()
R=Path("model_runs")
src=R/"owt16_deep/last.pt"
prior=json.loads((R/"dec16_final/result.json").read_text())
assert str(src)==prior["winner"] and prior["windows"]==4096
def record(name,**info):
    obj=dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),**info)
    tmp=D/(name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(D/(name+".json"))
    if name!="config":print(name,json.dumps(obj),flush=True)
def gpu():
    rows=sp.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=12)
    out={}
    for row in rows.splitlines():
        idx,uuid,free,util=map(str.strip,row.split(","))
        if free.isdigit() and int(free)>=13824: out[uuid]=(int(free),idx,util)
    return out
def train():
    sys.path.insert(0,str(Path("model").resolve()))
    import torch,numpy as np
    from train_model import LanguageModel,AdamW,optimizer,cross_entropy,train_tools,eval_model
    dev=torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(12288*1024**2/torch.cuda.get_device_properties(0).total_memory,0)
    torch.manual_seed(336)
    rng=np.random.default_rng(336)
    c=json.loads((D/"config.json").read_text())
    t=c["train_configs"]
    o=c["optimizer_configs"]
    m=LanguageModel(**c["model_configs"],device=dev,dtype=torch.float32)
    opt=AdamW(m.parameters(),o["alpha"],o["beta1"],o["beta2"],o["eps"],o["lamda"])
    start=i=train_tools.load_checkpoint(src,m,opt,rng)
    assert i==1460500 and opt.state and len(t["valid_starts"])==128
    data=Path("model/tokenizer/runs/Owt")
    x=np.load(data/"train_splits/owt_train.npy",mmap_mode="r")
    val=data/"valid_splits/owt_valid.npy"
    assert val.exists()
    print("restored",src,i,len(opt.state),"optimizer states",rng.bit_generator.state["state"]["state"],"TF32",torch.backends.cuda.matmul.allow_tf32,flush=True)
    m.train()
    def save(name):
        p=D/(name+".partial")
        if shutil.disk_usage(D).free<2*1024**3:raise OSError("insufficient free disk for safe checkpoint")
        train_tools.save_checkpoint(m,opt,i,p,rng)
        with p.open("rb") as f:os.fsync(f.fileno())
        state=torch.load(p,map_location="cpu",weights_only=True,mmap=True)
        assert state["iteration"]==i and len(state["model_state"])==len(m.state_dict()) and state["optimizer_state"]["state"] and state["rng"]==rng.bit_generator.state
        del state
        p.replace(D/(name+".pt"))
        print(time.time(),"saved",name,i,flush=True)
    end=c["end_epoch"]-c["eval_reserve_seconds"]
    begin=time.monotonic()
    duration=end-time.time()
    assert duration>600
    best=float("inf")
    best_step=0
    last_val=None
    last_step=0
    loss_sum=0.
    count=0
    while time.monotonic()-begin<duration:
        secs=time.monotonic()-begin
        warm=c["warm_seconds"]
        scale=secs/warm if secs<warm else (1+math.cos(math.pi*(secs-warm)/(duration-warm)))/2
        lr=o["alpha_min"]+(o["alpha_max"]-o["alpha_min"])*scale
        a,b=train_tools.data_loader(x,t["batch_size"],t["context_length"],dev,rng)
        loss=cross_entropy(m(a),b)
        opt.zero_grad()
        loss.backward()
        optimizer.gradient_clipping(m.parameters(),o["max_norm"],o["grad_eps"])
        for g in opt.param_groups:g["alpha"]=lr
        opt.step()
        current=loss.item()
        if not math.isfinite(current):raise FloatingPointError(i)
        del loss,a,b
        i+=1
        loss_sum+=current
        count+=1
        if i%500==0:
            last_val=float(eval_model(m,val,t["context_length"],t["valid_starts"]))
            last_step=i
            print(time.time(),"validation",i,last_val,flush=True)
            if not math.isfinite(last_val):raise FloatingPointError(i)
            if last_val<best:
                save("best")
                best=last_val
                best_step=i
        if i==start+100 or (i-start)%2500==0:
            if best_step!=i:save("latest")
        if i%100==0 or (i-start) in (1,10,25,50):
            record("status",step=i,lr=lr,mean_train_loss=loss_sum/count,mean_steps=count,tokens_sec=round((i-start)*4096/(time.monotonic()-begin)),peak_mib=round(torch.cuda.max_memory_reserved()/2**20),valid128=last_val,valid_step=last_step,best_step=best_step)
            loss_sum=0.
            count=0
    save("last")
    if last_step!=i:last_val=float(eval_model(m,val,t["context_length"],t["valid_starts"]))
    record("trained",step=i,valid128=last_val,best_step=best_step,best128=best,elapsed=time.monotonic()-begin)
def main():
    lock=os.open(R,os.O_RDONLY)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not list(D.glob("*.pt")) and not (D/"config.json").exists()
    assert shutil.disk_usage(D).free>10*1024**3
    a=gpu()
    time.sleep(3)
    b=gpu()
    uid=max(a.keys()&b.keys(),key=lambda k:b[k][0])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS="6",MKL_NUM_THREADS="6",OPENBLAS_NUM_THREADS="1")
    env.pop("NVIDIA_TF32_OVERRIDE",None)
    env.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",None)
    c=json.loads(Path("configs/owt/owt16_deep.json").read_text())
    o=c["optimizer_configs"]
    for k in ("T_w","T_c"):o.pop(k,None)
    o.update(alpha=1e-7,alpha_min=1e-7,alpha_max=1.2e-6)
    c["train_configs"].pop("max_iteration")
    end=time.time()+18000
    record("config",**c,gpu=uid,index=b[uid][1],source=str(src),end_epoch=end,eval_reserve_seconds=240,warm_seconds=480,lr_schedule="linear warmup then cosine in elapsed seconds",seed=336)
    print("gpu",b[uid],"end",datetime.datetime.fromtimestamp(end),flush=True)
    sp.run([sys.executable,"-B","-u",__file__,"train"],env=dict(env,TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1"),check=True,pass_fds=(lock,))
    tr=json.loads((D/"trained.json").read_text())
    paths=[D/"last.pt"]
    if tr["best_step"] and tr["best_step"]!=tr["step"]:paths.append(D/"best.pt")
    if tr["best128"]<tr["valid128"]:paths.reverse()
    scores={str(src):prior["loss"]}
    program="import sys;sys.path.insert(0,'experiments/scripts/owt');import dec16_controller as prev;prev.END=float(sys.argv[2]);prev.worker(sys.argv[1],'4096','cuda')"
    for p in paths:
        if time.time()>end-15:break
        try:
            v=float(sp.check_output([sys.executable,"-B","-c",program,str(p),str(end)],text=True,timeout=max(1,end-time.time()),env=env).strip().splitlines()[-1])
            if math.isfinite(v):scores[str(p.relative_to(Path.cwd()))]=v
        except Exception as exc:print("eval error",p,repr(exc),flush=True)
        record("scores",scores=scores)
    record("result",windows=4096,scores=scores,winner=min(scores,key=scores.get),evaluated_all=len(scores)==1+len(paths))
if __name__=="__main__":
    if sys.argv[1:]==["train"]:train()
    else:main()
