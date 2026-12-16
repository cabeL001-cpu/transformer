"""混合已分词的古文叙事和史书，并记录采样比例及语料来源。"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

import numpy as np


from prepare import ARTIFACTS, BASE, BASE_TOKENS, DOCUMENTS, ROOT, init_worker
import prepare

BOOKS = {
    "北齐书","北史","陈书","后汉书","晋书","梁书",
    "南齐书","南史","宋书","隋书","魏书","周书",
}
BUDGET = 150_000

def main():
    init_worker()
    tokenizer = prepare.TOK
    eot = tokenizer.reverse_vocab[b"<|endoftext|>"]
    old = np.load(BASE_TOKENS / "train_splits/train.npy",mmap_mode="r")
    ends = np.flatnonzero(old == eot) + 1
    starts = np.concatenate((np.array([0]),ends[:-1]))
    docs = (BASE / "train.txt").read_text(encoding="utf-8").split("\n<|endoftext|>\n")
    assert docs[-1] == ""
    docs.pop()
    assert len(ends) == len(docs) == 11875
    positions = {hashlib.sha256(text.encode()).digest(): i for i,text in enumerate(docs)}
    by_book = defaultdict(list)
    with (BASE / "source/corpus.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            book = item["source"]
            if book not in BOOKS:
                continue
            original = unicodedata.normalize("NFC",item["content"])
            original = "\n".join(l.strip() for l in original.splitlines() if l.strip()).strip()
            key = hashlib.sha256(original.encode()).digest()
            if key not in positions:
                continue
            i = positions[key]
            lo,hi = int(starts[i]),int(ends[i])
            if hi-lo >= 300 and not re.search(r"志第|表第|目録|目錄",original[:200]):
                by_book[book].append(dict(book=book,id=item["id"],start=lo,end=hi,index=i))
    assert set(by_book)==BOOKS
    selections = []
    quota=BUDGET//len(BOOKS)
    for book, rows in sorted(by_book.items()):
        spent = 0
        for row in sorted(rows,key=lambda x: hashlib.sha256((x["id"]+"336").encode()).hexdigest()):
            size=row["end"]-row["start"]
            if size > quota-spent:
                continue
            row["tokens"]=size
            lo,hi=row["start"],row["end"]
            decoded=tokenizer.decode(old[lo:hi-1].tolist()).strip()
            assert decoded == docs[row.pop("index")], row
            selections.append(row)
            spent+=size
        assert spent > 0, book
    fresh = np.load(ARTIFACTS/"train.npy",mmap_mode="r")
    passages = [old[r["start"]:r["end"]] for r in selections]
    for r in map(json.loads,(DOCUMENTS/"train.jsonl").open(encoding="utf-8")):
        passages.append(fresh[r["start"]:r["end"]])
    random.Random(20261216).shuffle(passages)
    merged=np.concatenate(passages)
    assert np.count_nonzero(merged==eot)==len(passages)
    np.save(ARTIFACTS/"train_mix.npy",merged)
    by_count=Counter()
    for r in selections:
        by_count[r["book"]]+=r["tokens"]
    report=dict(new_tokens=len(fresh),replayed_tokens=sum(by_count.values()),total_tokens=len(merged),
                source_ids=str((BASE/"train_ids/train.npy").relative_to(ROOT)),
                by_book=by_count,selections=selections)
    (DOCUMENTS/"replay_manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="selections"},ensure_ascii=False))

if __name__=="__main__":
    main()
