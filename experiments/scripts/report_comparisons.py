"""Build comparison panels for normalization, batch size and precision."""

from experiment_store import read_rows, report
from plot_losses import load_data,plot_experiment,EXPERIMENTS,figure_dir,DATA,plt
train,val=load_data()
s=EXPERIMENTS["normalization"].copy()
s["runs"]=[x for x in s["runs"] if x[0]!="post_norm"]
s["suptitle"]="Block RMSNorm removal at three peak learning rates"
plot_experiment("norm_remove",s,train,val)
s=EXPERIMENTS["normalization"].copy()
s.update(runs=s["runs"][:2],suptitle="RMSNorm placement: pre-norm vs post-norm",show_uniform=False,divergences=[],early=(0,200),early_ylim=(3.1,9.7))
plot_experiment("norm_order",s,train,val)
def bars(name,labels,rows,titles,formats):
 fig,axes=plt.subplots(1,4,figsize=(11.6,2.95),sharey=False)
 for ax,values,title,fmt,col in zip(axes,zip(*rows),titles,formats,["#1f77b4","#45596e","#2c8390","#9467bd"]):
  ax.set_axisbelow(True)
  ax.grid(axis="y",lw=.6,color="0.86")
  b=ax.bar(range(len(labels)),values,width=.62,color=col)
  ax.set_xticks(range(len(labels)),labels,fontsize=8.5)
  ax.set_title(title,fontsize=10)
  ax.set_ylim(0,max(values)*1.24)
  ax.bar_label(b,labels=[format(v,fmt) for v in values],padding=3,fontsize=7.6)
  ax.spines[["top","right","left"]].set_visible(False)
  ax.tick_params(axis="both",length=0,pad=4)
  ax.locator_params(axis="y",nbins=4)

 fig.tight_layout(pad=.55,w_pad=1.0)
 for ext in ["pdf","png"]:fig.savefig(figure_dir(name)/(name+"."+ext),dpi=220,bbox_inches="tight")
 plt.close(fig)
bs=[1,16,64,128,138]
val={}
for row in read_rows("batch","val_loss"):
    val[row["run"]]=row
duration={row["run"]:row for row in read_rows("batch","timing")}
rows=[]
for b in bs:
    run=f"short_b{b}"
    n=b*128*int(val[run]["step"])
    elapsed=float(duration[run]["seconds"])
    rows.append((n/1e6,elapsed,n/elapsed/1000,float(val[run]["loss"])))
bars("batch_bars",[str(b) for b in bs],rows,["Tokens (millions)","Time (s)","Throughput (k tok/s)","Validation loss"],[".3f",".2f",".1f",".4f"])
j=report("data_type","precision_results")
rows=[]
for dt in ["fp32","fp16","bf16"]:
 tr=next(r for r in j["training"] if r["dtype"]==dt)
 inf=next(r for r in j["inference"] if r["dtype"]==dt)
 rows.append((tr["elapsed_s"],inf["prefill_batch8_128_ms"],inf["decode_64_s"],inf["native_validation_on_shared_weights"]))
bars("precision_bars",["FP32","FP16","BF16"],rows,["Training (s)","Prefill (ms)","64-token decode (s)","Shared-weight loss"],[".2f",".2f",".3f",".5f"])
