"""Temporary run controller for OWT on Dec 16. Invoke from the project root."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_deadline import read_deadline
from experiment_store import report as stored_report
import os, sys, json, time, subprocess as sp, re, math, hashlib, shutil, signal, traceback
import datetime as dt, statistics as stats, fcntl
import numpy as np
from zoneinfo import ZoneInfo
TZ=ZoneInfo("Asia/Shanghai")
# CS336_OWT_DEADLINE sets the final evaluation cutoff for a scheduled run.
# Standalone evaluation has no cutoff when the environment value is unset.
deadline = read_deadline("CS336_OWT_DEADLINE")
END = deadline.timestamp() if deadline is not None else math.inf

def at(hour,minute=0):
    # Replay the original phase offsets relative to the selected final cutoff.
    return END + ((hour - 17) * 60 + minute - 55) * 60

TRAIN_END = at(16,5)
R=Path("model_runs")
L=R/"logs/owt"
D=R/"dec16_final"
base="owt134_b8_ctx512_tf32_dec16_cool"
config=json.loads(Path("configs/owt",base+".json").read_text())
proto=stored_report("owt", "owt_continue_512_evaluation")
ind=proto["protocols"]["independent_512"]["starts"]
assert hashlib.sha256(json.dumps(ind).encode()).hexdigest()=="d8d84df91e817e0076e2793ccd749074c810a190497fa27c5d833ac6a2f5844e"
data=np.load(proto["dataset"],mmap_mode="r")
assert data.shape==(66401098,) and config["train_configs"]["max_iteration"]==1420500
sys.path.insert(0,str(Path("model").resolve()))
selfpath=str(Path(__file__).resolve())
def write(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(p)
def log(event,**kw):
    msg=json.dumps(dict(time=dt.datetime.now(TZ).isoformat(timespec="seconds"),event=event,**kw),ensure_ascii=False)
    print(msg,flush=True)
    with (D/"events.jsonl").open("a") as out: print(msg,file=out)
def windows():
    blocked=set()
    for x in ind+config["train_configs"]["valid_starts"]:
        blocked.update(range(max(0,x//513-1),x//513+2))
    pool=np.array([i*513 for i in range(len(data)//513) if i not in blocked])
    picks=np.random.default_rng(20261216).choice(pool,5120,replace=False).tolist()
    return {"512":ind,"1024":sorted(picks[:1024]),"4096":sorted(picks[1024:])}
def load(path):
    import torch
    return torch.load(path,weights_only=True,mmap=True,map_location="cpu")
def resume(path):
    st=load(path)
    assert st["optimizer_state"]["state"] and st["rng"] and len(st["model_state"])==87
    assert st["iteration"]%500==0
    return st["iteration"]
def averaged(paths,weights):
    import torch
    ck=[load(f)["model_state"] for f in paths]
    assert len(ck)==len(weights) and abs(sum(weights)-1)<1e-6
    assert all(x.keys()==ck[0].keys() for x in ck)
    out={}
    for k in ck[0]:
        assert ck[0][k].dtype==torch.float32
        a=torch.zeros_like(ck[0][k])
        for w,m in zip(weights,ck): a.add_(m[k],alpha=w)
        out[k]=a
    return out
def gpu():
    text=sp.check_output(["nvidia-smi","--query-gpu=uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=12)
    cards=[]
    for row in text.splitlines():
        uid,mem,util=map(str.strip,row.split(","))
        if mem.isdigit() and int(mem)>=6144:
            cards.append((int(util) if util.isdigit() else 100,-int(mem),uid))
    return min(cards)[-1] if cards else ""
def worker(path,protocol,device):
    import torch
    from transformer import LanguageModel
    from loss import cross_entropy
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(5*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
    model=LanguageModel(**config["model_configs"],device=device,dtype=torch.float32)
    model.load_state_dict(load(path)["model_state"])
    model.eval()
    starts=json.loads((D/"windows.json").read_text())[protocol]
    assert len(starts)==int(protocol)
    b=4 if device=="cuda" else 2
    total=0.
    with torch.inference_mode():
        for j in range(0,len(starts),b):
            if time.time()>END-10:raise TimeoutError()
            batch=torch.as_tensor(np.stack([data[i:i+513] for i in starts[j:j+b]]),device=device,dtype=torch.long)
            total+=cross_entropy(model(batch[:,:-1]),batch[:,1:]).item()*len(batch)
    print(total/len(starts),flush=True)
scores={}
def score(path,n=512):
    k=str(path)
    if n in scores.get(k,{}):return scores[k][n]
    if time.time()>=END-30:raise TimeoutError("evaluation deadline")
    for trial in range(4):
        try:
            card=gpu() if trial<3 else ""
            if not card and trial<3:time.sleep(10);continue
            env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=card,OMP_NUM_THREADS="6",MKL_NUM_THREADS="6")
            env.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",None)
            env.pop("NVIDIA_TF32_OVERRIDE",None)
            device="cuda" if card else "cpu"
            log("evaluate",path=k,windows=n,device=device)
            result=sp.run([sys.executable,"-B",selfpath,"eval",k,str(n),device],env=env,stdout=sp.PIPE,text=True,check=True,timeout=max(1,min(END-time.time()-5,300+n*.7)))
            loss=float(result.stdout.strip().splitlines()[-1])
            assert math.isfinite(loss) and loss>0
            scores.setdefault(k,{})[n]=loss
            write(D/"scores.json",scores)
            log("evaluated",path=k,windows=n,loss=loss)
            return loss
        except Exception as e:
            log("eval_retry",path=k,error=str(e))
            if trial==3 or time.time()>END-40: raise
            time.sleep(5)
def choose(paths,label):
    paths=list(dict.fromkeys(paths))
    assert paths
    ordered=sorted(paths,key=score)
    near=[p for p in ordered if score(p)-score(ordered[0])<.001]
    if len(near)>1 and time.time()<at(16,50):
        win=min(near,key=lambda p:(score(p)+2*score(p,1024))/3)
    else:win=ordered[0]
    log("selection",phase=label,winner=str(win),loss512=score(win),candidates=list(map(str,ordered)))
    return win
def report(name):
    p=L/(name+".log")
    if not p.exists():return [],[]
    text=p.read_text(errors="replace")
    rows=[(int(i)+1,float(t)) for t,i in re.findall(r"^(\d+\.\d+): iteration: (\d+), loss: \S+\n",text,re.M)]
    vals=[float(v) for v in re.findall(r"^\d+\.\d+: 验证集loss (\S+)\n",text,re.M)]
    return rows,vals
def candidates(name):
    found=[]
    for f in ["last.pt","best.pt"]:
        p=R/name/f
        if not p.is_file():continue
        try:
            step=resume(p)
            if not found or step!=resume(found[0]):found.append(p)
        except Exception as e:log("invalid_checkpoint",path=str(p),reason=str(e))
    return found
rates=[]
def metrics(name):
    rows,v=report(name)
    if len(rows)>500:
        n=min(len(rows)-1,10000)
        rate=n/(rows[-1][1]-rows[-n-1][1])
        rates.append(rate)
        log("stage_metrics",run=name,step=rows[-1][0],tokens_s=round(rate*4096),last_fixed=v[-1] if v else None,mean_last5000=stats.mean(v[-10:]) if v else None,gain5000=stats.mean(v[-20:-10])-stats.mean(v[-10:]) if len(v)>=20 else None)
    return v
def budget():
    speed=min(5,stats.mean(rates[-2:])) if rates else 3.
    return max(0,int((TRAIN_END-time.time()-450)*speed/500)*500)
def cfg(start,target,hi,lo,batch=8):
    return {**config,"optimizer_configs":{**config["optimizer_configs"],"T_w":start,"T_c":target,"alpha_max":hi,"alpha_min":lo,"alpha":hi},
    "train_configs":{**config["train_configs"],"batch_size":batch,"context_length":512,"max_iteration":target}}
def stop_child(proc):
    if proc.poll() is None:
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        proc.wait(timeout=45)
def train(tag,src,steps,hi,lo,cutoff,adaptive=False):
    first=resume(src)
    target=first+steps
    assert 0<lo<hi and steps>=500 and steps%500==0
    prev=[]
    batch=8
    for attempt in range(3):
        if time.time()>cutoff-230 or shutil.disk_usage(R).free<7*2**30:break
        start=resume(src)
        if start>=target:break
        top=lo+.5*(hi-lo)*(1+math.cos(math.pi*(start-first)/steps))
        name="owt16_"+tag+("_retry"+str(attempt) if attempt else "")
        c=cfg(start,target,top,lo,batch)
        assert not (R/name).exists() and not (L/(name+".log")).exists()
        with Path("configs/owt",name+".json").open("x") as f:json.dump(c,f,indent=2)
        env=os.environ.copy()
        env.update(TRAIN_GPU_LIMIT_MIB="12288",OWT_MIN_FREE_MIB="13824" if batch==8 else "12288",GPU_MAX_UTILIZATION="100",GPU_POLL_SECONDS="5",TRAIN_SEED="336",TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="1",PYTHON_BIN=sys.executable)
        for k in ["NVIDIA_TF32_OVERRIDE","GPU_ID","CUDA_VISIBLE_DEVICES"]:env.pop(k,None)
        q=D/(name+".queue.log")
        args=["bash","./experiments/scripts/train_schedule.sh","--run",name,"--resume-from",str(src)]
        log("launch",run=name,start=start,target=target,checkpoint=str(src),lr=[top,lo],batch=batch)
        last_check=0
        stopped=False
        with q.open("x") as fd:
            p=sp.Popen(args,env=env,stdout=fd,stderr=sp.STDOUT,start_new_session=True)
            try:
                while p.poll() is None:
                    time.sleep(15)
                    if p.poll() is not None:break
                    lp=L/(name+".log")
                    if lp.exists():
                        with lp.open("rb") as f:
                            f.seek(max(0,lp.stat().st_size-32768))
                            tail=f.read().decode(errors="replace")
                        if re.search(r"loss: -?(nan|inf)\b",tail,re.I):raise RuntimeError("nonfinite training loss")
                    if time.time()>=cutoff:
                        log("time_limit",run=name);stopped=True;break
                    if time.time()-last_check>=240:
                        last_check=time.time()
                        rows,v=report(name)
                        log("progress",run=name,step=rows[-1][0] if rows else start,validation=v[-1] if v else None)
                        if adaptive and len(v)>=40 and stats.mean(v[-40:-20])-stats.mean(v[-20:])<.001:
                            log("plateau",run=name);stopped=True;break
            finally:stop_child(p)
        v=metrics(name)
        ck=candidates(name)
        prev.extend(ck)
        if p.returncode==0 or stopped:break
        lp=L/(name+".log")
        text=(lp.read_text(errors="replace")[-4000:] if lp.exists() else "")+q.read_text()[-1500:]
        log("train_failure",run=name,rc=p.returncode,tail=text[-1300:])
        if "out of memory" not in text.lower() and "OutOfMemory" not in text:break
        if ck:src=ck[0]
        if attempt>=1:batch=7
        time.sleep(15)
    return prev
def wait_cool():
    p=L/(base+".log")
    last=0
    while time.time()<TRAIN_END:
        with p.open("rb") as f:
            f.seek(max(0,p.stat().st_size-4000))
            tail=f.read().decode(errors="replace")
        done="训练完成" in tail and (R/base/"last.pt").is_file()
        if done or not Path("/proc/153959").exists():
            time.sleep(8)
            log("cool_exit",complete=done)
            break
        if time.time()-last>300:
            log("waiting_for_cool",tail=tail.splitlines()[-1])
            last=time.time()
        time.sleep(12)
    if Path("/proc/153959").exists() and "训练完成" not in tail:
        raise RuntimeError("original training still running; no concurrent evaluation")
    ck=candidates(base)
    assert ck
    metrics(base)
    if not (R/base/"last.pt").exists() and budget()>5000:
        start=resume(ck[0])
        if start<1420500:
            hi=2e-6+11e-6*(1+math.cos(math.pi*(start-1300500)/120000))
            ck+=train("recover",ck[0],1420500-start,hi,2e-6,at(10))
    return ck
def averages(chain):
    if len(chain)<2:return []
    import torch
    choices=[("avg2",chain[-2:],[.5,.5])]
    if len(chain)>=3:
        choices.extend([("avg3",chain[-3:],[1/3]*3),("weighted",chain[-3:],[.2,.3,.5])])
    out=[]
    for tag,paths,w in choices:
        if time.time()>at(16,44) or shutil.disk_usage(R).free<4*2**30:break
        path=D/(tag+".pt")
        state=averaged(paths,w)
        assert not path.exists()
        torch.save(dict(model_state=state,iteration=resume(paths[-1]),inference_only=True,parents=list(map(str,paths)),weights=w),path)
        out.append(path)
        log("average",path=str(path),sources=list(map(str,paths)),weights=w)
        del state
    return out
def final():
    pool=wait_cool()
    anchor=choose(pool,"cool")
    chain=[anchor]
    n=min(20000,(budget()//2000)*500)
    branches=[]
    if n>=5000:
        for tag,hi in [("a",2e-6),("b",4e-6)]:
            if budget()<n:break
            opts=train(tag,anchor,n,hi,1.5e-6,at(12))
            if opts:
                branches.append(choose(opts,tag))
                pool+=opts
    winner=choose([anchor]+branches,"branches")
    if winner!=anchor:chain.append(winner)
    current=winner
    total=budget()
    longrun=min(50000 if winner!=anchor else 20000,max(0,total-20000))
    if longrun>=5000:
        opts=train("continue",winner,longrun,1.5e-6,8e-7,at(14,50),True)
        if opts:
            pool+=opts
            selected=choose(opts,"continue")
            current=choose([winner,selected],"continue_vs_previous")
            if current!=winner:chain.append(current)
            vv=report(selected.parent.name)[1]
            if len(vv)>=20 and stats.mean(vv[-20:-10])-stats.mean(vv[-10:])>=.003 and budget()>=30000 and current==selected and time.time()<at(13,40):
                more=train("extend",current,min(20000,budget()-20000),8e-7,7e-7,at(14,50))
                pool+=more
                current=choose([current]+more,"extension")
                if current!=selected:chain[-1]=current
    n=min(20000,budget())
    if n>=2000:
        opts=train("deep",current,n,8e-7,1e-7,TRAIN_END)
        pool+=opts
        if opts:chain.append(choose(opts,"deep"))
    try:pool+=averages(chain)
    except Exception:log("average_error",trace=traceback.format_exc())
    ranked=sorted(set(pool),key=lambda path:(score(path),str(path)))
    finalists=list(dict.fromkeys(ranked[:3]+[anchor]))
    log("shortlist",paths=list(map(str,finalists)))
    for path in finalists:
        if time.time()>at(17,45):break
        score(path,4096)
    publish()
def publish():
    for n in (4096,512):
        ranked=sorted((d[n],p) for p,d in scores.items() if n in d)
        if ranked:
            loss,best=ranked[0]
            write(D/"result.json",dict(winner=best,windows=n,context=512,loss=loss,ranking=ranked,scores=scores,inference_only=Path(best).parent==D))
            log("result",winner=best,windows=n,loss=loss)
            return
    log("no_scores")
def test():
    import torch
    from optimizer import learning_rate_schedule
    from transformer import LanguageModel
    from inference import eval_model
    torch.set_num_threads(3)
    win=windows()
    assert len(set(win["4096"]+win["1024"]))==5120
    assert win["4096"][-1]+512<len(data)
    ck=candidates(base)
    assert ck
    print("resume",resume(ck[0]),"evaluation windows",[len(x) for x in win.values()])
    seed=1420500
    for steps,hi,lo in [(20000,2e-6,1.5e-6),(20000,4e-6,1.5e-6),(50000,1.5e-6,8e-7),(20000,8e-7,1e-7)]:
        c=cfg(seed,seed+steps,hi,lo)
        assert c["train_configs"]["batch_size"]==8
        assert abs(learning_rate_schedule(seed,hi,lo,seed,seed+steps)-hi)<1e-12
        assert abs(learning_rate_schedule(seed+steps,hi,lo,seed,seed+steps)-lo)<1e-12
    a=averaged([ck[0],ck[0]],[.5,.5])
    model=LanguageModel(**config["model_configs"],device="cpu",dtype=torch.float32)
    model.load_state_dict(a)
    from loss import cross_entropy
    ref=eval_model(model,proto["dataset"],512,ind[:2])
    x=torch.as_tensor(np.stack([data[i:i+513] for i in ind[:2]]),dtype=torch.long)
    with torch.inference_mode():y=cross_entropy(model(x[:,:-1]),x[:,1:]).item()
    assert abs(ref-y)<1e-5
    cutoff = dt.datetime.fromtimestamp(END,TZ) if math.isfinite(END) else None
    print("cpu eval",ref,y,"tail",report(base)[0][-1],"cutoff",cutoff,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="eval":worker(*sys.argv[2:])
    elif sys.argv[1]=="test":test()
    elif sys.argv[1]=="run":
        if not math.isfinite(END):
            raise SystemExit("Set CS336_OWT_DEADLINE before starting a scheduled experiment")
        if time.time() >= TRAIN_END:
            raise SystemExit("The training cutoff for the selected schedule has passed")
        lock=(D/"control.lock").open("a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (D/"events.jsonl").exists()
        write(D/"windows.json",windows())
        log("armed",pid=os.getpid(),source=base,deadline=dt.datetime.fromtimestamp(END,TZ).isoformat(timespec="seconds"),batch=8,context=512)
        try:final()
        except Exception:
            log("error",trace=traceback.format_exc())
            publish()
            raise
