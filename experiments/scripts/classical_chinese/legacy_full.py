"""为史书回放生成完整的旧语料切分，保留原训练和验证划分。"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np

from finetune import DATA
from prepare import BASE, BASE_TOKENS, DOCUMENTS, init_worker
import prepare
from replay import BOOKS

def main():
    init_worker()
    tokenizer=prepare.TOK
    eot=tokenizer.reverse_vocab[b"<|endoftext|>"]
    old=np.load(BASE_TOKENS/"train_splits/train.npy",mmap_mode="r")
    ends=np.flatnonzero(old==eot)+1
    starts=np.concatenate((np.array([0]),ends[:-1]))
    docs=(BASE/"train.txt").read_text(encoding="utf-8").split("\n<|endoftext|>\n")[:-1]
    assert len(ends)==len(docs)==11875
    positions={hashlib.sha256(text.encode()).digest():i for i,text in enumerate(docs)}
    known={}
    for line in (BASE/"source/corpus.jsonl").open(encoding="utf-8"):
        row=json.loads(line)
        book=row["source"]
        if book not in BOOKS:
            continue
        content=unicodedata.normalize("NFC",row["content"])
        content="\n".join(s.strip() for s in content.splitlines() if s.strip()).strip()
        n=positions.get(hashlib.sha256(content.encode()).digest())
        if n is not None:
            known[n]=(book,row["id"])
    by_tokens=Counter()
    by_docs=Counter()
    spans=[]
    for i,(book,id_) in sorted(known.items()):
        lo,hi=int(starts[i]),int(ends[i])
        if by_docs[book]==0:
            assert tokenizer.decode(old[lo:hi-1].tolist()).strip()==docs[i]
        spans.append(old[lo:hi])
        by_tokens[book]+=hi-lo
        by_docs[book]+=1
    assert set(by_docs)==BOOKS
    total=np.concatenate(spans)
    assert total.dtype==np.uint16 and np.count_nonzero(total==eot)==len(spans)
    np.save(DATA/"legacy_full_history.npy",total)
    summary=dict(tokens=len(total),documents=len(spans),by_book_tokens=by_tokens,by_book_documents=by_docs,
                 source="Existing classical train_ids/train.npy; 12 histories outside focal Shiji and Sanguozhi editions")
    (DOCUMENTS/"legacy_full_history.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(summary,ensure_ascii=False))

if __name__=="__main__":
    main()
