"""用保留章节的真实开头评估续写，无需提供情节提纲。"""

from collections import defaultdict
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import report as stored_report, save_report, has_report
import re
import time

from finetune import BASE,CHECKPOINT,DATA,ROOT,WORK,emit,write_json
from expanded_train import MODEL_ROOT
from prepare import DOCUMENTS
from narrate import init_selected
from short_narrative import run_prompt

BOOKS=("史记","三国志","聊斋志异","子不语","阅微草堂笔记","世说新语")
SEPARATOR=re.compile(r"[。！？]+[」』]?$")

def cases():
    collections=defaultdict(list)
    for line in (DOCUMENTS/"test.jsonl").open(encoding="utf-8"):
        row=json.loads(line)
        book=row["book"]
        if book not in BOOKS:
            continue
        text=row["text"].replace("\n","")
        endings=[i.end() for i in re.finditer(r"[。！？]+[」』]?",text)]
        candidates=[(end,j) for j,end in enumerate(endings) if 34<=end<=94 and j+2<len(endings)]
        for end,j in candidates:
            opening=text[:end]
            if opening.count("「")!=opening.count("」") or opening.count("『")!=opening.count("』"):
                continue
            reference=text[end:endings[j+2]]
            key=hashlib.sha256((opening+"cs336-final-story").encode()).hexdigest()
            collections[book].append(dict(book=book,group=row["section"],opening=opening,reference=reference,key=key))
            break
    return [min(collections[b],key=lambda item:item["key"]) for b in BOOKS]

def main():
    report=json.loads((MODEL_ROOT/"broad_replay/training_result.json").read_text())
    path=ROOT/report["selected_checkpoint"]
    chosen=(MODEL_ROOT/"expanded/best.pt") if not report["best_step"] else path
    prompts=cases()
    models=[]
    for path in (CHECKPOINT,chosen):
        t=time.perf_counter()
        model,tok,step=init_selected(path)
        from inference import eval_model,naive_decode
        windows=stored_report("classical_chinese", "narrative/test_windows")
        loss={d:eval_model(model,DATA/"test.npy",128,xx) for d,xx in windows.items()}
        rows=[]
        for i,prompt in enumerate(prompts):
            base=naive_decode(tok,model,.72,prompt["opening"],.90,max_tokens=92,seed=1821+i)
            alts=run_prompt(model,tok,prompt["opening"],(),6,78,1821+i)
            rows.append(prompt|dict(plain=base,**alts))
        models.append(dict(checkpoint=str(path.relative_to(ROOT)),step=step,independent_loss=loss,
                           cases=rows,seconds=time.perf_counter()-t))
        emit("SOURCE_OPENING_TESTED",path=str(path.relative_to(ROOT)),step=step,loss=loss)
        del model
    save_report("classical_chinese", "narrative/original_openings_test", dict(models=models,kind="Six unseen chapter openings without supplied outline"), replace=False)
    print("Selected checkpoint",str(chosen.relative_to(ROOT)),flush=True)

if __name__=="__main__":
    main()
