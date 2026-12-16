"""清洗附加文言小说、太平广记与史书，混入原语料并记录出处。"""

from collections import Counter, defaultdict
import hashlib
import html
import json
import multiprocessing as mp
from pathlib import Path
import random
import re
import sys
import unicodedata

import numpy as np

from prepare import (
    ARTIFACTS, BASE, BASE_TOKENS, BOOKS, BRACKET_NOTES, DOCUMENTS, Document, HEAD_COMMENT, NUM, QUOTES, SOURCE,
    body, encode_document, group_sections, init_worker, short_title, wrapped_paragraphs, verify_sources,
)
import prepare
from replay import BOOKS as LEGACY_BOOKS

EXTRA = {
    "24229": ("旧唐书卷一","history"),
    "27026": ("艳异编","fiction"),
    "25130": ("夜雨秋灯录","fiction"),
    "25315": ("续子不语","fiction"),
    "25362": ("搜神记","fiction"),
    "25173": ("北梦琐言","history"),
    "25214": ("剑侠传","fiction"),
}
VOLUME = re.compile(r"^(?:第["+NUM+r"]+卷|卷["+NUM+r"]+)(?:\s|$)")
LETTER = re.compile(r"[\u3400-\u9fff]")
META = re.compile(r"^\s*(?:\{\{|==|<|行款|目[錄录]|校[勘記记]|影印|本卷|上卷|下卷|序$|跋$)")
SIZE_REPLAY = 800_000

def with_hash(path, specification):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==specification["sha256"],path
    return path

def by_title(lines):
    current=None
    buf=[]
    for line in lines:
        s=line.strip()
        if short_title(s) and len(s)<=22 and not META.search(s):
            if current and buf:
                yield current,buf
            current=s
            buf=[]
        elif s:
            buf.append(line)
    if current and buf:
        yield current,buf

def ebook_stories(code, raw):
    if code == "24229":
        for group, lines in group_sections(raw,lambda s:s.startswith("舊唐書捲一")):
            yield group,list(wrapped_paragraphs(lines))
    elif code == "25362":
        for group, lines in group_sections(raw,lambda s:bool(VOLUME.match(s))):
            for p in wrapped_paragraphs(lines):
                yield group,[p]
    elif code in {"27026","25315"}:
        for volume, lines in group_sections(raw,lambda s:bool(VOLUME.match(s))):
            for title, bundle in by_title(lines):
                yield volume+"/"+title,list(wrapped_paragraphs(bundle))
    else:
        for title, bundle in by_title(raw.splitlines()):
            yield title,list(wrapped_paragraphs(bundle))

def wikipedia_body(text):
    text=re.sub(r"<noinclude\b[^>]*>[\s\S]*?</noinclude>","",text,flags=re.I)
    text=re.sub(r"<ref\b[^>]*>[\s\S]*?</ref>|<ref\b[^>]*/\s*>","",text,flags=re.I)
    text=re.sub(r"<!--[\s\S]*?-->","",text)
    for _ in range(6):
        text=re.sub(r"\{\{[^{}]*\}\}","",text)
    text=re.sub(r"\[\[([^|\]\n]+\|)?([^\]\n]+)\]\]",r"\2",text)
    text=re.sub(r"<[^>]{1,125}>","",text)
    text=re.sub(r"〈(?:出|見|本)(?:[^〉]{0,40})〉","",text)
    return html.unescape(text.replace("'''","").replace("''",""))

def wiki_stories(path):
    heading=re.compile(r"^={2,4}\s*([^=]{1,45})\s*={2,4}\s*$")
    for line in path.open(encoding="utf-8"):
        page=json.loads(line)
        number=re.search(r"/卷第(\d{3})$",page["title"])
        if not number or "#REDIRECT" in page["source"][:14].upper():
            continue
        cleaned=wikipedia_body(page["source"])
        for section, lines in group_sections(cleaned,lambda line:bool(heading.fullmatch(line))):
            yield f"{number[1]}@{page['revision']} {heading.fullmatch(section)[1]}", list(wrapped_paragraphs(lines))

def normalize_text(conv, paragraphs):
    out=[]
    for original in paragraphs:
        if HEAD_COMMENT.match(original) or META.match(original):
            continue
        text=BRACKET_NOTES.sub("",original)
        text=re.sub(r"\s+","",text.translate(QUOTES))
        text=unicodedata.normalize("NFC",text)
        text="".join(c for c in text if unicodedata.category(c) not in {"Co","Cc","Cf"})
        chinese=len(LETTER.findall(text))
        if chinese<14 or chinese<.72*len(text):
            continue
        out.append(conv.convert(text))
    text="\n".join(out)
    if len(text)>=52 and sum(text.count(c) for c in "。！？")>=2:
        return text
    return ""

def old_history():
    init_worker()
    tokenizer=prepare.TOK
    eot=tokenizer.reverse_vocab[b"<|endoftext|>"]
    old=np.load(BASE_TOKENS/"train_splits/train.npy",mmap_mode="r")
    ends=np.flatnonzero(old==eot)+1
    starts=np.concatenate((np.array([0]),ends[:-1]))
    docs=(BASE/"train.txt").read_text(encoding="utf-8").split("\n<|endoftext|>\n")[:-1]
    assert len(ends)==len(docs)==11875
    positions={hashlib.sha256(text.encode()).digest():i for i,text in enumerate(docs)}
    by_book=defaultdict(list)
    for line in (BASE/"source/corpus.jsonl").open(encoding="utf-8"):
        x=json.loads(line)
        if x["source"] not in LEGACY_BOOKS:
            continue
        text=unicodedata.normalize("NFC",x["content"])
        text="\n".join(line.strip() for line in text.splitlines() if line.strip()).strip()
        head=text[:300]
        if re.search(r"志第|表第|目録|目錄",head):
            continue
        key=hashlib.sha256(text.encode()).digest()
        if key in positions:
            i=positions[key]
            if 350<=ends[i]-starts[i]<=18000:
                quality=1 if re.search(r"列傳|列传|本紀|本纪|傳第|传第|紀第|纪第",head) else 0
                by_book[x["source"]].append((quality,x["id"],i))
    assert set(by_book)==LEGACY_BOOKS
    selections=[]
    for book, rows in sorted(by_book.items()):
        spent=0
        for _,id_,i in sorted(rows,key=lambda x:(-x[0],hashlib.sha256((x[1]+"54").encode()).hexdigest())):
            lo,hi=int(starts[i]),int(ends[i])
            if hi-lo>SIZE_REPLAY//len(LEGACY_BOOKS)-spent:
                continue
            assert tokenizer.decode(old[lo:hi-1].tolist()).strip()==docs[i]
            spent+=hi-lo
            selections.append((old[lo:hi],dict(book=book,id=id_,start=lo,end=hi,tokens=hi-lo)))
        assert spent>0,book
    return eot,selections

def main():
    verify_sources()
    from opencc import OpenCC
    conv=OpenCC("t2s")
    expansion=json.loads((SOURCE/"expansion-sources.json").read_text())
    wiki_meta=json.loads((SOURCE/"taiping-wikisource-source.json").read_text())
    wiki=with_hash(SOURCE/"taiping-wikisource.jsonl",wiki_meta)
    core=np.load(ARTIFACTS/"train.npy",mmap_mode="r")
    additions=[]
    prefixes=set()
    units=[]
    for split in ("train","dev","test"):
        for line in (DOCUMENTS/(split+".jsonl")).open(encoding="utf-8"):
            row=json.loads(line)
            if split=="train":
                units.append(core[row["start"]:row["end"]])
            for para in row["text"].splitlines()[:3]:
                prefixes.add(stable_prefix(para))
    def accept(title, domain, groups):
        for i,(section,paragraphs) in enumerate(groups):
            text=normalize_text(conv,paragraphs)
            key=stable_prefix(text)
            if text and key not in prefixes:
                prefixes.add(key)
                additions.append(Document(title,domain,section,i,text))
    for code,(title,domain) in EXTRA.items():
        if code in expansion:
            with_hash(SOURCE/(code+".txt"),expansion[code])
            accept(title,domain,ebook_stories(code,body(code)))
    accept("太平广记","fiction",wiki_stories(wiki))
    assert sum(d.title=="太平广记" for d in additions)>500
    buckets=defaultdict(Counter)
    with mp.get_context("fork").Pool(8,initializer=init_worker) as p:
        for doc, ids in zip(additions,p.imap(encode_document,additions,chunksize=12)):
            units.append(ids)
            buckets[doc.title]["documents"]+=1
            buckets[doc.title]["chars"]+=len(doc.text)
            buckets[doc.title]["tokens"]+=len(ids)
    eot,selections=old_history()
    counts=Counter()
    for vals,row in selections:
        units.append(vals)
        counts[row["book"]]+=len(vals)
    random.Random(20261216+21).shuffle(units)
    merged=np.concatenate(units)
    assert np.count_nonzero(merged==eot)==len(units)
    np.save(ARTIFACTS/"expanded_train.npy",merged)
    with (DOCUMENTS/"expanded_new_documents.jsonl").open("x",encoding="utf-8") as file:
        for d in additions:
            file.write(json.dumps(d.__dict__,ensure_ascii=False)+"\n")
    report=dict(core_tokens=len(core),added_books=buckets,legacy_by_book=counts,
        legacy_details=[x[1] for x in selections],total_tokens=len(merged),
        sources=expansion,taiping=dict(wiki_meta,revised_forms="section body, wiki markup stripped, OpenCC t2s",
            read_only_source="https://zh.wikisource.org/wiki/太平廣記",revisions="datasets/classical_chinese/source/taiping-wikisource.jsonl"))
    (DOCUMENTS/"expanded_manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in {"legacy_details","sources"}},ensure_ascii=False))

def stable_prefix(text):
    return "".join(c for c in text if c.isalnum())[:48]

if __name__=="__main__":
    main()
