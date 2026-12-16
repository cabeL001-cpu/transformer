"""从 CC0 古文生成预训练数据，训练 BPE 和 FP32 模型，按留出窗口评估。"""

from collections import Counter
import hashlib
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_deadline import deadline_passed
from experiment_store import report as stored_report, save_report
import re
import resource
import subprocess
import time
import unicodedata

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"data_type"))
from runtime import BASELINE, DEADLINE, EX, PATTERN, PYTHON, ROOT, RUNS, SEED, event, gpu_gate, run_train, setup_child

WORK = ROOT / "datasets/classical_chinese"
TOKENIZER_DIR = ROOT / "model/tokenizer/runs/Classical"
CONFIG = ROOT / "configs/classical_chinese/classical_fp32.json"
VOCAB_CAP = 8192
CONTEXT = 256
BATCH = 16
TRAIN_STEPS = 10000
BOOKS_FOR_VALIDATION = frozenset({"汉书", "漢書", "孟子"})
SPECIALS = ["<|endoftext|>"]
PIN = "09a6873e46760f20027e20bf48814f5c5cc05d66"
sys.path.insert(0,str(ROOT/"model"))

def wait_for_source():
    corpus=WORK/"source/corpus.jsonl"
    license_file=WORK/"source/LICENSE"
    event("CLASSICAL_SOURCE_WAIT",source=str(corpus.relative_to(ROOT)))
    while not deadline_passed(DEADLINE):
        if corpus.is_file() and corpus.stat().st_size==53918993 and license_file.is_file():
            assert "CC0 1.0" in license_file.read_text()
            return corpus
        # A caller that sets a deadline can wait for an in-progress download.
        if DEADLINE is None:
            raise OSError(f"Place the complete classical corpus and license in {corpus.parent}")
        time.sleep(5)
    raise TimeoutError("Classical corpus not available by deadline")

def materialize(corpus):
    valid_seen=set()
    train_seen=set()
    found=set()
    duplicates=Counter()
    stats={split:{"documents":0,"characters":0,"han":0,"bytes":0,"books":Counter(),"categories":Counter()}
           for split in ("train","valid")}
    def items(validation):
        with corpus.open(encoding="utf-8") as f:
            for line in f:
                record=json.loads(line)
                book=record["source"]
                if (book in BOOKS_FOR_VALIDATION)!=validation:
                    continue
                content=unicodedata.normalize("NFC",record["content"])
                content="\n".join(l.strip() for l in content.splitlines() if l.strip()).strip()
                if not content:
                    continue
                assert SPECIALS[0] not in content
                # The exact duplicate check ignores whitespace and punctuation, including editorial line breaks.
                clean="".join(c for c in content if unicodedata.category(c)[0] in "LN")
                if not clean:
                    continue
                yield book,record.get("category",""),content,hashlib.sha256(clean.encode()).digest()
    for split,validation in [("valid",True),("train",False)]:
        bucket=stats[split]
        seen=valid_seen if validation else train_seen
        with (WORK/f"{split}.txt").open("x",encoding="utf-8",newline="") as out:
            for book,category,text,key in items(validation):
                if key in seen or (not validation and key in valid_seen):
                    duplicates[split]+=1
                    continue
                seen.add(key)
                if validation:
                    found.add(book)
                out.write(text)
                out.write("\n<|endoftext|>\n")
                bucket["documents"]+=1
                bucket["characters"]+=len(text)
                bucket["han"]+=sum(0x3400<=ord(ch)<=0x9fff or 0x20000<=ord(ch)<=0x323af for ch in text)
                bucket["bytes"]+=len(text.encode("utf-8"))
                bucket["books"][book]+=1
                bucket["categories"][category]+=1
    assert "孟子" in found and {"汉书","漢書"}.intersection(found), found
    assert set(stats["train"]["books"]).isdisjoint(stats["valid"]["books"])
    assert train_seen.isdisjoint(valid_seen)
    with corpus.open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    return dict(source="https://github.com/gujilab/chinese-classical-corpus",commit=PIN,release_license="CC0-1.0",
        source_bytes=corpus.stat().st_size,source_sha256=sha,duplicates_removed=duplicates,
        train=stats["train"],valid=stats["valid"])

def make_corpus():
    from data_processed import chunk_and_encode
    from tokenizer.tokenizer import Tokenizer
    corpus=wait_for_source()
    start=time.perf_counter()
    doc_stats=materialize(corpus)
    prep_time=time.perf_counter()-start
    event("CLASSICAL_TEXT_READY", source_sha256=doc_stats["source_sha256"],
          train_documents=doc_stats["train"]["documents"],valid_documents=doc_stats["valid"]["documents"],
          train_characters=doc_stats["train"]["characters"],valid_characters=doc_stats["valid"]["characters"],
          validation_books=list(doc_stats["valid"]["books"]),seconds=prep_time)
    vocab_dir=TOKENIZER_DIR
    vocab_dir.mkdir()
    at=time.perf_counter()
    model_tokenizer=Tokenizer(WORK/"train.txt",PATTERN,VOCAB_CAP,SPECIALS)
    with (TOKENIZER_DIR.parent/"classical_train.log").open("x",encoding="utf-8",buffering=1) as logfile:
        # Reuse the project trainer and keep per-merge logs out of the orchestration log.
        import contextlib
        with contextlib.redirect_stdout(logfile):
            vocab,_=model_tokenizer.train(num_chunks=128,num_workers=8,save_path=vocab_dir)
    bpe_time=time.perf_counter()-at
    vocabulary=len(vocab)
    assert vocabulary>256 and vocabulary<=VOCAB_CAP
    event("BPE_COMPLETE", vocab=vocabulary,seconds=bpe_time)
    tok=Tokenizer(None,PATTERN,vocabulary,SPECIALS,vocab_dir/"vocab.csv",vocab_dir/"merge_rules.txt")
    samples=["昔者堯舜之治天下也。","太史公曰：讀其書而想見其為人。","孟子見梁惠王。\n王曰：叟！"]
    checks=[]
    for text in samples:
        ids=tok.encode(text)
        decoded=tok.decode(ids)
        assert text==decoded
        checks.append(dict(text=text,ids=ids,decoded=decoded))
    output_times={}
    for split in ("train","valid"):
        dst=TOKENIZER_DIR/f"{split}_splits"
        dst.mkdir()
        start=time.perf_counter()
        chunk_and_encode(WORK/f"{split}.txt",dst,PATTERN,vocabulary,SPECIALS,vocab_dir/"vocab.csv",
                         vocab_dir/"merge_rules.txt",num_chunks=128 if split=="train" else 24,num_workers=8)
        output_times[split]=time.perf_counter()-start
        ids=np.load(dst/f"{split}.npy",mmap_mode="r")
        assert ids.dtype==np.uint16 and ids.ndim==1 and int(ids.max())<vocabulary and len(ids)>CONTEXT
        doc_stats[split].update(tokens=len(ids),tokens_per_character=len(ids)/doc_stats[split]["characters"])
    info=doc_stats|dict(pretokenization_pattern=PATTERN,tokenizer_vocab=vocabulary,round_trips=checks,
        preparation_seconds=prep_time,bpe_seconds=bpe_time,encoding_seconds=output_times,
        parent_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        peak_single_child_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024)
    (WORK/"pretrain_corpus_manifest.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
    event("CLASSICAL_IDS_READY",train_tokens=doc_stats["train"]["tokens"],valid_tokens=doc_stats["valid"]["tokens"],
          preparation_seconds=prep_time,bpe_seconds=bpe_time,encoding_seconds=output_times)
    return info

def configs(vocab):
    cfg=json.loads(CONFIG.read_text())
    assert cfg["model_configs"]["vocab_size"]==vocab
    valid=np.load(TOKENIZER_DIR/"valid_splits/valid.npy",mmap_mode="r")
    width=cfg["train_configs"]["context_length"]
    starts=np.arange(0,len(valid)-width,width+1)
    selected=np.random.default_rng(20261214).choice(starts,size=384,replace=False).tolist()
    monitor,independent=sorted(selected[:128]),sorted(selected[128:])
    if monitor!=cfg["train_configs"]["valid_starts"]:
        raise ValueError(f"{CONFIG} uses a different fixed validation split")
    save_report("classical_chinese", "pretrain/independent_starts", independent)
    return CONFIG

def evaluate():
    torch=setup_child()
    from inference import eval_model,naive_decode
    from tokenizer.tokenizer import Tokenizer
    from transformer import LanguageModel
    cfg=json.loads((CONFIG).read_text())
    sources=TOKENIZER_DIR
    tokenizer=Tokenizer(None,PATTERN,cfg["model_configs"]["vocab_size"],SPECIALS,sources/"vocab.csv",sources/"merge_rules.txt")
    run=RUNS/"classical_fp32"
    valid=TOKENIZER_DIR/"valid_splits/valid.npy"
    starts=stored_report("classical_chinese", "pretrain/independent_starts")
    model=LanguageModel(**cfg["model_configs"],device="cuda",dtype=torch.float32)
    num_params=sum(p.numel() for p in model.parameters())
    results={}
    for marker in ("last","best"):
        state=torch.load(run/(marker+".pt"),map_location="cpu",weights_only=True,mmap=True)
        model.load_state_dict(state["model_state"],strict=True)
        value=eval_model(model,valid,CONTEXT,starts)
        assert math.isfinite(value)
        results[marker]=dict(step=state["iteration"],loss=value,perplexity=math.exp(value))
    chosen=min(results,key=lambda k:results[k]["loss"])
    model.load_state_dict(torch.load(run/(chosen+".pt"),map_location="cpu",weights_only=True,mmap=True)["model_state"])
    prompts=["太史公曰：","臣聞治國之道，","昔者天下未定，","孟子曰："]
    samples=[]
    for p in prompts:
        torch.cuda.synchronize()
        t=time.perf_counter()
        output=naive_decode(tokenizer,model,.8,p,.9,max_tokens=80,seed=SEED)
        torch.cuda.synchronize()
        samples.append(dict(prompt=p,continuation=output,seconds=time.perf_counter()-t))
    report=dict(parameters=num_params,eval_windows=len(starts),eval_context=CONTEXT,checkpoints=results,chosen=chosen,samples=samples)
    save_report("classical_chinese", "pretrain/evaluation", report)
    event("CLASSICAL_EVALUATED",**report)

def run():
    info=make_corpus()
    cfg=configs(info["tokenizer_vocab"])
    slot=gpu_gate()
    result=run_train("classical_fp32",cfg,TOKENIZER_DIR/"train_splits/train.npy",TOKENIZER_DIR/"valid_splits/valid.npy",slot)
    (RUNS/"classical_fp32/training_result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    if not result["completed"]:
        raise RuntimeError("Classical training could not complete; see classical_fp32.log")
    env=os.environ|{"CUDA_VISIBLE_DEVICES":gpu_gate(index=slot[0])[1],"OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"}
    subprocess.run([PYTHON,"-B","-u",str(Path(__file__).resolve()),"eval"],env=env,check=True)
    event("CLASSICAL_DONE",location=str(WORK.relative_to(ROOT)))

if __name__=="__main__":
    if sys.argv[1:]==["eval"]:
        evaluate()
    else:
        run()
