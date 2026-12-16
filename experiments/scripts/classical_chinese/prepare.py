"""核对文献下载哈希，按整篇章节划分叙事语料并生成固定开发和测试窗口。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment_store import report as stored_report, save_report, has_report
import random
import re
import unicodedata
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/data/classical_chinese"
DOCUMENTS = ROOT / "datasets/classical_chinese"
SOURCE = DOCUMENTS / "source"
BASE = ROOT / "datasets/classical_chinese"
BASE_TOKENS = ROOT / "model/tokenizer/runs/Classical"
STATE = ROOT / "model_runs/dec14_experiments/classical_fp32/last.pt"
ARTIFACTS = ROOT / "model/tokenizer/runs/ClassicalNarrative"
TOKENIZER = BASE_TOKENS
sys.path.insert(0, str(ROOT / "model"))
from tokenizer.tokenizer import Tokenizer

BOOKS = {
    "24226": ("史记", "history"),
    "25606": ("三国志", "history"),
    "24047": ("世说新语", "fiction"),
    "51828": ("聊斋志异", "fiction"),
    "25245": ("子不语", "fiction"),
    "23817": ("阅微草堂笔记", "fiction"),
}
NUM = "一二三四五六七八九十廿卅百零〇"
EOT = "<|endoftext|>"
PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
SOURCE_NOTE = re.compile(
    r"(?:曹瞞傳|魏書|江表傳|臣松之|裴松之|魏略|吳書|九州春秋|獻帝春秋|英雄記|孫盛|晉書|漢紀|張璠|世語|蜀記|吳錄|襄陽記)"
    r"(?:載|曰|云|雲|按|言|稱|[：:])|〔.{0,30}〕[：:]"
)
BRACKET_NOTES = re.compile(r"【[^】]*】|〔[^〕]*〕|〖[^〗]*〗|（(?:編按|校按|校記|按語)[^）]*）")
HEAD_COMMENT = re.compile(r"^(?:〖|【|〔|異史氏曰|臣松之|裴松之|太史公曰|索隱述贊|索隱述讚|校記|編按|音注|卷末)")
QUOTES = str.maketrans({"“": "「", "”": "」", "‘": "『", "’": "』", "﹕": "：", "﹐": "，"})

@dataclass(frozen=True)
class Document:
    title: str
    domain: str
    group: str
    index: int
    text: str

def verify_sources():
    metadata = json.loads((SOURCE / "sources.json").read_text(encoding="utf-8"))
    metadata.update(json.loads((SOURCE / "history-sources.json").read_text(encoding="utf-8")))
    for name in BOOKS:
        meta = metadata[name]
        src = SOURCE / (name + ".txt")
        assert src.stat().st_size == meta["bytes"], name
        assert hashlib.sha256(src.read_bytes()).hexdigest() == meta["sha256"], name
    wheel = SOURCE / metadata["opencc"]["file"]
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == metadata["opencc"]["sha256"]
    vendors = DOCUMENTS / "vendor"
    if not (vendors / "opencc/__init__.py").is_file():
        vendors.mkdir(exist_ok=True)
        with zipfile.ZipFile(wheel) as z:
            members = [name for name in z.namelist() if name.startswith("opencc/") and ".." not in Path(name).parts]
            z.extractall(vendors, members=members)
    sys.path.insert(0, str(vendors))
    return metadata

def body(code):
    text = (SOURCE / (code + ".txt")).read_text(encoding="utf-8-sig")
    match = re.search(
        r"(?ims)^\*{3}\s*START OF[^\n]*\n(.*?)^\*{3}\s*END OF[^\n]*",
        text,
    )
    if match is None:
        raise ValueError(f"No valid electronic edition markers: {code}")
    return match[1]

def group_sections(text, heading):
    group = None
    content = []
    for line in text.splitlines():
        if heading(line.strip()):
            if group and content:
                yield group, content
            group = line.strip()
            content = []
        elif group:
            content.append(line)
    if group and content:
        yield group, content

def wrapped_paragraphs(lines):
    current = []
    for line in lines:
        if not line.strip() or line.startswith(("　", "  ", "\t")):
            if current:
                yield "".join(current)
                current = []
        if line.strip():
            current.append(line.strip())
    if current:
        yield "".join(current)

def short_title(line):
    return bool(re.fullmatch(r"[\u3400-\u9fff]{1,23}", line))

def fiction_blocks(code, source):
    volume = lambda s: bool(re.match(r"^第[" + NUM + r"]+卷(?:\s|$)", s))
    if code == "51828":
        for group, lines in group_sections(source, lambda s: bool(re.fullmatch(r"卷[" + NUM + r"]+", s))):
            for _, story in group_sections("\n".join(lines), lambda s: bool(re.fullmatch(r"[〈《].{1,36}[〉》]", s))):
                yield group, list(wrapped_paragraphs(story))
    elif code == "25245":
        for group, lines in group_sections(source, volume):
            for _, story in group_sections("\n".join(lines), short_title):
                yield group, list(wrapped_paragraphs(story))
    elif code == "23817":
        for group, lines in group_sections(source, volume):
            for p in wrapped_paragraphs(lines):
                yield group, [p]
    elif code == "24047":
        typed = source.split("世說舊題", 1)[0]
        for group, lines in group_sections(typed, lambda s: bool(re.fullmatch(r"[\u3400-\u9fff]{1,8}第[" + NUM + r"]+", s))):
            for _, story in group_sections("\n".join(lines), lambda s: bool(re.fullmatch(r"\d{1,3}\.", s))):
                yield group, list(wrapped_paragraphs(story))

def history_blocks(code, source):
    if code == "24226":
        sections = group_sections(source, lambda s: bool(re.fullmatch(r"史記\s+[\u3400-\u9fff、]{2,36}", s)))
    else:
        sections = group_sections(
            source,
            lambda s: bool(re.fullmatch(r"[魏吳蜀]書[" + NUM + r"]+\s+.{1,28}", s)),
        )
    for group, lines in sections:
        if code == "24226" and not group.endswith(("本紀", "世家", "列傳")):
            continue
        passage = []
        for paragraph in wrapped_paragraphs(lines):
            is_note = HEAD_COMMENT.match(paragraph)
            if code == "25606":
                is_note = is_note or SOURCE_NOTE.search(paragraph)
            if is_note:
                if passage:
                    yield group, passage
                    passage = []
                continue
            passage.append(paragraph)
        if passage:
            yield group, passage

def documents(converter):
    for code, (title, domain) in BOOKS.items():
        raw = body(code)
        collect = history_blocks if domain == "history" else fiction_blocks
        for index, (group, paragraphs) in enumerate(collect(code, raw)):
            clean = []
            for p in paragraphs:
                if HEAD_COMMENT.match(p):
                    if title == "聊斋志异":
                        break
                    continue
                p = BRACKET_NOTES.sub("", p)
                p = re.sub(r"\s+", "", p.translate(QUOTES))
                p = unicodedata.normalize("NFC", p)
                p = "".join(c for c in p if unicodedata.category(c) not in {"Co", "Cc", "Cf"})
                if len(p) >= 16 and re.search(r"[\u3400-\u9fff]", p):
                    clean.append(converter.convert(p))
            text = "\n".join(clean)
            if len(text) >= 55 and sum(text.count(c) for c in "。！？") >= 2:
                yield Document(title, domain, group, index, text)

def stable_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def allocate(docs):
    sections = defaultdict(set)
    for doc in docs:
        sections[doc.title].add(doc.group)
    plan = {}
    for book, groups in sections.items():
        assert len(groups) >= 6, (book, len(groups))
        shuffled = sorted(groups, key=lambda group: stable_key(book + "|" + group + "|1366"))
        count = max(1, round(0.10 * len(shuffled)))
        for index, group in enumerate(shuffled):
            plan[(book, group)] = "test" if index < count else ("dev" if index < 2 * count else "train")
    result = {k: [] for k in ("test", "dev", "train")}
    seen = set()
    for doc in sorted(docs, key=lambda row: ("test", "dev", "train").index(plan[(row.title, row.group)])):
        digest = stable_key("".join(c for c in doc.text if c.isalnum()))
        if digest in seen:
            continue
        seen.add(digest)
        result[plan[(doc.title, doc.group)]].append(doc)
    for i, docs_in_split in enumerate(result.values()):
        random.Random(20261214 + i).shuffle(docs_in_split)
    return result, plan, len(docs) - len(seen)

TOK = None

def init_worker():
    global TOK
    TOK = Tokenizer(None, PATTERN, 8192, [EOT], TOKENIZER / "vocab.csv", TOKENIZER / "merge_rules.txt")

def encode_document(doc):
    ids = TOK.encode(doc.text)
    return np.asarray(ids + [TOK.reverse_vocab[EOT.encode('utf-8')]], dtype=np.uint16)

def window_plan(spans, seq_len, quantity, seed):
    rng = random.Random(seed)
    windows = {}
    for domain in ("history", "fiction"):
        candidates = [
            start for l, r, d in spans if d.domain == domain
            for start in range(l, r - seq_len, seq_len + 1)
        ]
        if len(candidates) < quantity:
            raise ValueError(f"Only {len(candidates)} valid {domain} windows at length {seq_len}")
        windows[domain] = sorted(rng.sample(candidates, quantity))
    return windows

def main():
    metadata = verify_sources()
    from opencc import OpenCC
    converter = OpenCC("t2s")
    assert converter.convert("國學圖書館") == "国学图书馆"
    partition, plan, duplicates = allocate(list(documents(converter)))
    ARTIFACTS.mkdir(exist_ok=True)
    for split in partition:
        if (ARTIFACTS / (split + ".npy")).exists() or (DOCUMENTS / (split + ".jsonl")).exists():
            raise FileExistsError(f"Preparation output already exists for {split}")
    stats = {}
    with mp.get_context("fork").Pool(8, initializer=init_worker) as workers:
        for i, (split, docs) in enumerate(partition.items()):
            spans = []
            encoded = workers.map(encode_document, docs, chunksize=16)
            start = 0
            books = defaultdict(Counter)
            domains = defaultdict(Counter)
            for doc, ids in zip(docs, encoded):
                stop = start + len(ids)
                spans.append((start, stop, doc))
                start = stop
                for c in (books[doc.title], domains[doc.domain]):
                    c["documents"] += 1
                    c["chars"] += len(doc.text)
                    c["tokens"] += len(ids)
            all_ids = np.concatenate(encoded)
            assert all_ids.dtype == np.uint16 and int(all_ids.max()) < 8192
            np.save(ARTIFACTS / (split + ".npy"), all_ids)
            with (DOCUMENTS / (split + ".jsonl")).open("w", encoding="utf-8") as f:
                for lo, hi, doc in spans:
                    row = dict(book=doc.title, domain=doc.domain, section=doc.group, index=doc.index,
                               start=lo, end=hi, text=doc.text)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if split != "train":
                quantity = 48 if split == "dev" else 96
                seq = 256 if split == "dev" else 128
                starts = window_plan(spans, seq, quantity, 20261214 + i)
                save_report("classical_chinese", f"narrative/{split}_windows", starts)
            stats[split] = dict(documents=len(docs), tokens=start, books=books, domains=domains)
            print(split, json.dumps(stats[split], ensure_ascii=False), flush=True)
    init_worker()
    phrase = "某夜雨急，旅人叩门。主人启户，见其衣湿，乃引入坐。"
    assert TOK.decode(TOK.encode(phrase)) == phrase
    report = dict(sources=metadata, access="Project Gutenberg mirrors, cataloged as public domain in the USA",
                  normalization="OpenCC t2s with punctuation retained. Editorial blocks omitted by source markers.",
                  original_checkpoint=str(STATE.relative_to(ROOT)), tokenizer=str(TOKENIZER.relative_to(ROOT)),
                  stats=stats, duplicates_removed=duplicates,
                  sections=[dict(book=book,group=group,split=split) for (book,group),split in sorted(plan.items())])
    (DOCUMENTS / "narrative_corpus_manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2) + "\n",encoding="utf-8")

if __name__ == "__main__":
    main()
