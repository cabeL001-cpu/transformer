"""Rebuild report plots from the common train, validation and timing records."""
from pathlib import Path
from plot_losses import style, plt, np, figure_dir
from experiment_store import read_rows, report

colors=["black","#1f77b4","#d62728","#2ca02c","#9467bd","#ff7f0e"]

def pair(title,left,right,x="Update"):
 global fig,axes
 fig,axes=plt.subplots(1,2,figsize=(10,3.25))
 for a,t in zip(axes,(left,right)):
  style(a);a.set_xlabel(x);a.set_ylabel("Cross-entropy");a.set_title(t)
 if title is not None:
  fig.suptitle(title,fontsize=11)
def save(name):
 h,l=axes[0].get_legend_handles_labels()
 fig.legend(h,l,ncol=len(l),loc="lower center",frameon=False,fontsize=9)
 fig.tight_layout(rect=[0,.075,1,1])
 for ext in ["pdf","png"]:fig.savefig(figure_dir(name)/(name+"."+ext),dpi=180,bbox_inches="tight")
 plt.close(fig)
def curve(ax,xy,label,c,mark=False):
 x,y=zip(*xy)
 ax.plot(x,y,color=c,label=label,marker="o" if mark else None,ms=3,lw=1.2,alpha=1 if mark else .8)
def series(group, table, names, predicate=lambda row: True):
    result={name:[] for name in names}
    for row in read_rows(group, table):
        if row["run"] in result and row["step"] and row["loss"] and predicate(row):
            result[row["run"]].append((int(row["step"]), float(row["loss"]), float(row["elapsed_seconds"] or "nan")))
    return result


def averaged(rows, size, column=0):
    a=np.asarray(rows)
    full=len(a)//size*size
    if not full:
        return []
    return zip(a[size-1:full:size,column],a[:full,1].reshape(-1,size).mean(1))


def width128_or_256(row, width, protocols):
    return row["context_length"]==str(width) and row["protocol"] in protocols


def sweep(name,title,groups_and_runs):
    pair(title,"Training","Fixed validation windows")
    for (group,run,label),color in zip(groups_and_runs,colors):
        a=series(group,"train_loss",[run])[run]
        b=series(group,"val_loss",[run],lambda x:x["protocol"]=="fixed_short_sweep")[run]
        curve(axes[0],[(s,l) for s,l,_ in a],label,color)
        curve(axes[1],[(s,l) for s,l,_ in b],label,color,True)
    if name in {"stress","allnorm"}:
        for ax in axes:
            ax.set_yscale("log")
    if name=="stress":
        axes[0].axvline(24,ls="--",lw=.8,color=colors[4])
        axes[0].text(28,.87,"NaN at step 24 (peak 10)",transform=axes[0].get_xaxis_transform(),fontsize=8)
    save(name)


def plot_final40():
    pair(None, "Training (100-step mean)", "Validation", "Step")
    for group,name,label,color in [("tinystory","tiny_final","TinyStories",colors[0]),
                                   ("owt","owt_final","OpenWebText",colors[1])]:
        a=series(group,"train_loss",[name])[name]
        b=series(group,"val_loss",[name],lambda x:width128_or_256(x,256,{"checkpoint_eval","archived_eval"}))[name]
        curve(axes[0],averaged(a,100),label,color)
        curve(axes[1],[(s,l) for s,l,_ in b],label,color,True)
    save("final40")
    return a, b


def long_owt_training(records, last_step):
    # Drop steps repeated on restart and stop at the last plotted best checkpoint.
    limits = {Path(row["best_checkpoint"]).parent.name: last_step for row in records}
    limits.update({
        "owt_scratch_134m_fp32_b8_pilot_first_attempt": 4000,
        "owt_scratch_134m_fp32_b8_pilot": 5000,
        "owt_scratch_134m_fp32_b4_ctx1024_550500_probe": 550500,
        "owt_scratch_134m_fp32_b4_ctx1024_750k_oom_01": 700500,
        "owt_scratch_134m_fp32_b4_ctx1024_750k_oom_02": 701000,
        "owt_scratch_134m_fp32_b4_ctx1024_1050k": 1000500,
    })
    width = 100
    steps = np.arange(width, last_step + 1, width)
    totals = np.zeros(len(steps))
    counts = np.zeros(len(steps), dtype=int)
    for row in read_rows("owt", "train_loss"):
        if row["run"] not in limits or not row["step"] or not row["loss"]:
            continue
        step = int(row["step"])
        if step > min(limits[row["run"]], steps[-1]):
            continue
        bucket, offset = divmod(step - 1, width)
        count = int(row["recorded_steps"])
        if not 0 < count <= offset + 1:
            raise ValueError(f"Training loss record crosses a {width}-step boundary: {row}")
        totals[bucket] += float(row["loss"]) * count
        counts[bucket] += count
    if np.any(counts > width):
        raise ValueError("Overlapping steps in the OWT training curve")
    # The last run already logs means. Weight each by the number of updates recorded.
    means = np.divide(totals, width, out=np.full(len(steps), np.nan), where=counts == width)
    return zip(steps, means)


def plot_owt_long():
    records = report("owt", "long") + report("owt", "long_best_512")["checkpoints"]
    points = sorted((row["best_step"], row["best_loss"]) for row in records)
    pair(None, "Training (100-step mean)", "Validation", "Step")
    curve(axes[0], long_owt_training(records, points[-1][0]), "OpenWebText", colors[1])
    curve(axes[1], points, "OpenWebText", colors[1], True)
    save("long")


def main():
    a, b = plot_final40()
    pair("OpenWebText   /   first 17,000 updates","Training (100-step mean)","Checkpoint evaluation","Elapsed minutes")
    early=[(s,l,t/60) for s,l,t in a if s<=17000]
    times={s:t for s,_,t in early}
    curve(axes[0],averaged(early,100,2),"OWT",colors[1])
    curve(axes[1],[(times[s],l) for s,l,_ in b if s in times],"OWT",colors[1],True)
    for ax in axes:
        ax.set_xlim(0,44.6)
    save("timed")
    for title, group, names, name in [
        ("TinyStories   /   native precision","data_type",["tiny_baseline_fp32","tiny_baseline_bf16","tiny_baseline_fp16"],"precision"),
        ("Classical Chinese   /   8,192 tokens in vocabulary","classical_chinese",["classical_fp32"],"classical"),
    ]:
        pair(title,"Training (25-step mean)","Validation")
        train=series(group,"train_loss",names)
        val=series(group,"val_loss",names,lambda x:x["protocol"]=="fixed_training")
        for run,color in zip(names,colors):
            label=run.split("_")[-1].upper()
            curve(axes[0],averaged(train[run],25),label,color)
            curve(axes[1],[(s,l) for s,l,_ in val[run]],label,color,True)
        save(name)
    plot_owt_long()
    sweep("batch","TinyStories   /   batch size",
          [("batch",f"short_b{b}",f"B = {b}") for b in (1,16,64,128,138)])
    sweep("stress","TinyStories   /   peak learning rate",
          [("lr","short_b64","0.003")]+[("lr",f"short_lr{r}",str(r)) for r in (.01,.1,1.,10.)])
    sweep("allnorm","TinyStories   /   removing all RMSNorm layers",
          [("norm","short_b64","Pre-norm 0.003"),("norm","short_none0.003","None 0.003"),
           ("norm","short_none0.0005","None 0.0005")])


if __name__=="__main__":
    main()
