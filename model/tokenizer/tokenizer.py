import regex as re
from pathlib import Path
import os
from typing import BinaryIO
import csv
import collections
import itertools
import heapq
import multiprocessing as mp
import time


def pretokenizer(PAT: re.Pattern, special_tokens: list[str], special_token_reg: re.Pattern, text: str, pre_tokens_dict: dict[str, int]) -> dict[str, int]:
    """
    预分词，先按特殊token切开语段，再在每个语段中按PAT分词，返回每个pretoken及其对应的出现次数
    """

    i: int = 0
    if(special_tokens):
        matches:Iterator[Match] = special_token_reg.finditer(text)

        for special_token in matches:

            pre_tokens = PAT.finditer(text[i : special_token.span()[0]])
            for pre_token in pre_tokens:
                if(pre_token.group() in pre_tokens_dict):
                    pre_tokens_dict[pre_token.group()] += 1
                else:
                    pre_tokens_dict[pre_token.group()] = 1

            # 跳过特殊token部分不做PAT预分词
            i = special_token.span()[1]

    # 补充处理最后一段
    pre_tokens = PAT.finditer(text[i:])
    for pre_token in pre_tokens:
        if(pre_token.group() in pre_tokens_dict):
            pre_tokens_dict[pre_token.group()] += 1
        else:
            pre_tokens_dict[pre_token.group()] = 1


    return pre_tokens_dict


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    将训练集文本按照输入的token分块，返回一个块的列表，list[int]

    参考：https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_basics/pretokenization_example.py
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

_w = {}

def _worker_init(PAT: re.Pattern, special_tokens: list[str], special_token_reg: re.Pattern, path: Path):
    _w["PAT"] = PAT
    _w["special_tokens"] = special_tokens
    _w["special_token_reg"] = special_token_reg
    _w["path"] = path

def _count_chunk(args):
    start, end = args
    with open(_w["path"], 'rb') as file:
        file.seek(start)
        text = file.read(end - start).decode("utf-8", errors="ignore")
    pretokens_freq = pretokenizer(_w["PAT"], _w["special_tokens"], _w["special_token_reg"], text, {})
    return pretokens_freq



class Tokenizer():

    def __init__(self, dataset_path: Path, PAT: str, max_vocab_size: int, special_tokens: list[str], vocab_path: Path = None, merge_rules_path: Path = None) -> None:
        """
        输入：
        dataset_path: Path, 数据集路径
        PAT: str, 预分词的正则表达式
        vocab_path: Path, 词表文件路径，要求csv格式，没有则设vocab为默认字节词表
        merge_rules_path: Path, 融合记录路径，要求txt格式，没有则设merge_rules为空; 两个路径要么都有，要么都为空，否则报错
        max_vocab_size: int,
        special_tokens: list[str]
        """
        self.dataset_path = dataset_path
        self.PAT_str = PAT
        self.PAT: re.Pattern = re.compile(PAT)

        if vocab_path is None and merge_rules_path is None:
            self.vocab = {i: bytes([i]) for i in range(256)}
            self.merge_rules: list[tuple[bytes, bytes]] = []
        elif vocab_path is not None and merge_rules_path is not None:

            # 打开CSV文件
            with open(vocab_path, 'r', encoding='utf-8') as file:
                # 创建DictReader对象
                csv_reader = csv.DictReader(file)
                # 遍历CSV文件中的每一行
                # 每行数据都被转换成一个字典
                # 可以通过列标题来访问对应的数据
                self.vocab = {int(row["ID"]) : bytes.fromhex(row["token"]) for row in csv_reader}

            self.merge_rules = []
            with open(merge_rules_path, 'r', encoding='utf-8') as file:
                lines = file.readlines()
                i = 0
                while i < len(lines):
                    self.merge_rules.append((bytes.fromhex(lines[i].strip()), bytes.fromhex(lines[i+1].strip())))
                    i += 3
        else:
            print("vocab路径与merge_rules路径需全为空或全不为空")
            raise RuntimeError

        i = len(self.vocab)
        for token in special_tokens:
            if(token.encode("utf-8") not in self.vocab.values()):
                self.vocab[i] = token.encode("utf-8")
                i += 1

        self.reverse_vocab = {text : ID for ID, text in self.vocab.items()}
        self.max_vocab_size = max_vocab_size
        self.special_tokens = special_tokens
        self.special_token_reg: re.Pattern = re.compile('|'.join([re.escape(token) for token in special_tokens]))
        # 为了encode的方便，维护一个 融合的2个id-> (优先级，融合后id) 的字典
        self.merge_rules_rank = { (self.reverse_vocab[first], self.reverse_vocab[second]) : (i, self.reverse_vocab[first+second]) for i, (first, second) in enumerate(self.merge_rules)}


    def chunk_and_count(self, num_chunks, num_workers) -> dict[str, int]:
        """
        根据给出的路径将训练文本切块，预分词，统计pretokens的总频率
        返回dict[pretokens, freq]
        """
        assert "<|endoftext|>" in self.special_tokens

        ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
        total = collections.Counter()
        with open(self.dataset_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

        ranges = list(zip(boundaries[:-1], boundaries[1:]))
        assert ranges

        with ctx.Pool(processes=num_workers, initializer=_worker_init, initargs=(self.PAT, self.special_tokens, self.special_token_reg, self.dataset_path)) as pool:
            for part in pool.imap_unordered(_count_chunk, ranges, chunksize=1):
                total.update(part)
        return total


    def train(self, num_chunks: int, num_workers: int, save_path: Path) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

        start = time.time()

        if(not save_path.is_dir() or any(save_path.iterdir())):
            print("保存路径非空或不是文件夹")
            raise RuntimeError

        last = time.time()
        # 得到预切词后的总频率表
        sum_freq = self.chunk_and_count(num_chunks, num_workers)
        # 将每个pretoken从str转为bytes
        pretokens_freq: dict[bytes, int] = {pretoken.encode("utf-8") : freq for pretoken, freq in sum_freq.items()}
        # 维护一个字典，记录当前的分词状态
        words_split: dict[bytes, list[int]] = {}
        # 维护两个词典，记录相邻token对出现的频率、出现在那些pretoken中
        merge_freq: dict[tuple[int, int], int] = {}
        merge_index: dict[tuple[int, int], set[bytes]] = {}# 用集合记录每个merge在那些pretoken中出现
        # 维护一个堆，用于快速找出freq最大的pair
        heap: list[tuple[int, bytes, bytes, int, int]] = []
        cmp: dict[int, tuple[int, ...]] = {ID : tuple(-b for b in text) + (1,) for ID, text in self.vocab.items()}

        # 初始化3个字典
        for pretoken, times in pretokens_freq.items():
            words_split[pretoken] = [ self.reverse_vocab[bytes([i])] for i in list(pretoken)]
            split: list[int] = words_split[pretoken]
            # pairwise 返回相邻元素组成的元组组成的列表，Counter 返回列表中元素的计数字典
            tmp_freq = collections.Counter(itertools.pairwise(split))
            for merge, counts in tmp_freq.items():
                if(merge in merge_freq):
                    merge_freq[merge] += counts * times # 频率
                    merge_index[merge].add(pretoken) # 位置
                else:
                    merge_freq[merge] = counts * times # 频率
                    merge_index[merge] = {pretoken} # 位置

        # 初始化堆
        for (id1, id2), freq in merge_freq.items():
            heap.append((-freq, cmp[id1], cmp[id2], id1, id2))
        heapq.heapify(heap)

        print(f"训练初始化... 用时{time.time() - start}")
        print("开始训练...")
        while(merge_freq and len(self.vocab) < self.max_vocab_size):
            # 一个 train step
            last = time.time()
            # 堆中废弃元素太多时，就重建堆
            if len(heap) > 4 * len(merge_freq):
                heap = []
                for (id1, id2), freq in merge_freq.items():
                    heap.append((-freq, cmp[id1], cmp[id2], id1, id2))
                heapq.heapify(heap)

            # 找到出现频率最大的merge
            flag = 0
            while(heap):
                freq, _, _, id1, id2 = heapq.heappop(heap)
                freq = - freq
                if merge_freq.get((id1, id2)) == freq:
                    flag = 1
                    break
                # 若不是，说明这个merge已被改动，在选下一条

            if flag == 0:
                break
            merge_ID = (id1, id2)
            new_ID = len(self.vocab)
            target_merge: tuple[bytes, bytes] = (self.vocab[id1], self.vocab[id2])

            # 写入词表与合并规则

            new_merge = target_merge[0] + target_merge[1]
            self.vocab[new_ID] = new_merge
            self.reverse_vocab[new_merge] = new_ID
            self.merge_rules.append(target_merge)
            self.merge_rules_rank[merge_ID] = (len(self.merge_rules)-1, new_ID)
            cmp[new_ID] =  tuple(-b for b in new_merge) + (1,)

            # 做合并，维护words_split，merge_freq，merge_index
            touch = set()# 记录freq变动过的merge
            for pretoken in tuple(merge_index[merge_ID]):# 必须用tuple(merge_index)创造新对象，否则在遍历merge_index的同时修改它会报错
                old_split = words_split[pretoken]
                new_split: list[int] = []

                # 生成合并后的新队列
                i = 0
                while(i < len(old_split) - 1):
                    first_id = old_split[i]
                    second_id = old_split[i+1]
                    merge = (first_id, second_id)

                    if(merge == merge_ID):
                        new_split.append(new_ID)
                        i += 2

                    else:
                        new_split.append(first_id)
                        i += 1
                # 处理最后一个或零个 ID
                if(i < len(old_split)):
                    new_split.append(old_split[i])

                # 比较新旧分割，维护merge_freq与merge_index
                old_freq: dict[tuple[int, int], int] = collections.Counter(itertools.pairwise(old_split))
                new_freq: dict[tuple[int, int], int] = collections.Counter(itertools.pairwise(new_split))
                times = pretokens_freq[pretoken]
                for merge in old_freq.keys() | new_freq.keys():
                    if merge in old_freq:
                        if merge in new_freq:
                        # 组合在新旧分词中均出现
                            if new_freq[merge] != old_freq[merge]:
                                merge_freq[merge] += (new_freq[merge] - old_freq[merge]) * times
                                touch.add(merge)
                        else:
                        # 组合仅在旧分词出现
                            merge_freq[merge] += - old_freq[merge] * times
                            merge_index[merge].remove(pretoken)
                            touch.add(merge)
                    else:
                    # 组合仅在新分词中出现
                        if merge in merge_freq:
                            merge_freq[merge] += new_freq[merge] * times
                            merge_index[merge].add(pretoken)
                        else:
                            merge_freq[merge] = new_freq[merge] * times
                            merge_index[merge] = {pretoken}
                        touch.add(merge)


                    # 一旦merge的频率归0，说明：
                    # 1.它是老merge
                    # 2.老merge一旦清零，永远不会再出现，故可以删掉它
                    # 3.必须删掉它，否则freq = 0会被放到堆顶，成为freq最大的merge，导致出错！
                    if(merge_freq[merge] == 0):
                        del merge_freq[merge]
                        del merge_index[merge]
                        touch.discard(merge)

                # 跟新words_split
                words_split[pretoken] = new_split

            for merge in touch:
                if merge in merge_freq:
                    heapq.heappush(heap, (-merge_freq[merge], cmp[merge[0]], cmp[merge[1]], merge[0], merge[1]))
            print(f"词表长度：{new_ID}， 新融合：{target_merge}， 一步用时：{time.time() - last}")
            # 一个 train step 结束


        with open( save_path / "vocab.csv", mode = "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["ID", "token"])
            writer.writeheader()
            for ID, token in self.vocab.items():
                writer.writerow({"ID": ID, "token" : token.hex()})

        with open( save_path / "merge_rules.txt", mode = "w", encoding="utf-8") as file:
            for first, second in self.merge_rules:
                file.write(first.hex())
                file.write('\n')
                file.write(second.hex())
                file.write('\n')
                file.write('\n')

        print(f"训练结束，总用时：{time.time()-start}")
        return self.vocab, self.merge_rules


    def encode(self, text: str) -> list[int]:
        """
        text: str -> list[int]
        效法训练过程做encode
        为提高性能：
        1. 以pretoken为单位切词，再拼接
        2. 用heap选出优先级最高的pair merge
        """

        special_token_pos: dict[str, list[int]] = {}
        pretoken_pos: dict[str, list[int]] = {}

        pos = 0 # 记录每个pretoken。special token的位置
        i = 0

        if self.special_tokens:
            # 扫出特殊token做切分
            matches:Iterator[Match] = self.special_token_reg.finditer(text)
            for special_token in matches:
                pre_tokens = self.PAT.finditer(text[i : special_token.span()[0]])
                for pre_token in pre_tokens:
                    token_text = pre_token.group()
                    if(token_text in pretoken_pos):
                        pretoken_pos[token_text].append(pos)
                    else:
                        pretoken_pos[token_text] = [pos]
                    pos += 1
                token_text = special_token.group()
                if(token_text in special_token_pos):
                    special_token_pos[token_text].append(pos)
                else:
                    special_token_pos[token_text] = [pos]
                pos += 1
                # 跳过 special token
                i = special_token.span()[1]

        # 剩下部分
        pre_tokens = self.PAT.finditer(text[i : ])
        for pre_token in pre_tokens:
            token_text = pre_token.group()
            if(token_text in pretoken_pos):
                pretoken_pos[token_text].append(pos)
            else:
                pretoken_pos[token_text] = [pos]
            pos += 1

        cache: dict[str, list[int]] = {}

        for pretoken in pretoken_pos:
            # 对每个pretoken做encode

            # 维护一个双向链表，节点是融合的token id
            # 初始化节点，字节级分词
            ids: list[int] = [self.reverse_vocab[bytes([i])] for i in list(pretoken.encode("utf-8"))]
            # 前指针
            nxt: list[int] = [i+1 for i in range(len(ids))]
            nxt[-1] = -1
            # 后指针
            prv: list[int] = [i-1 for i in range(len(ids))]

            # 维护一个小顶堆，选择pretoken中相邻节点中rank最低的做融合
            heap = []
            # 相邻节点（若可以融合）的融合rank，融合id，新id入堆
            index = 0
            for pair in itertools.pairwise(ids):
                if pair in self.merge_rules_rank:
                    rank, new_ID = self.merge_rules_rank[pair]
                    heapq.heappush(heap, (rank, pair[0], pair[1], index, index+1, new_ID))
                index += 1

            # 堆非空时：
            while heap:
                rank, a, b, pos1, pos2, new_ID = heapq.heappop(heap)
                while(heap and (nxt[pos1] != pos2 or prv[pos2] != pos1 or ids[pos1] != a or ids[pos2] != b)):
                    # 若满足上述条件，说明这个pair中的一部分已经被别人merge了，出堆，再选次小rank的pair
                    rank, a, b, pos1, pos2, new_ID = heapq.heappop(heap)

                if not (nxt[pos1] == pos2 and prv[pos2] == pos1 and ids[pos1] == a and ids[pos2] == b):
                    break

                # 最终选定可以merge的pair，进行merge，维护链表
                ids[pos1] = new_ID
                nxt[pos1] = nxt[pos2]
                if nxt[pos1] != -1:
                    prv[nxt[pos1]] = pos1

                if prv[pos1] != -1 and (ids[prv[pos1]], ids[pos1]) in self.merge_rules_rank:
                    rank, new_ID = self.merge_rules_rank[(ids[prv[pos1]], ids[pos1])]
                    heapq.heappush(heap, (rank, ids[prv[pos1]], ids[pos1], prv[pos1], pos1, new_ID))
                if nxt[pos1] != -1 and (ids[pos1], ids[nxt[pos1]]) in self.merge_rules_rank:
                    rank, new_ID = self.merge_rules_rank[(ids[pos1], ids[nxt[pos1]])]
                    heapq.heappush(heap, (rank, ids[pos1], ids[nxt[pos1]], pos1, nxt[pos1], new_ID))

            # 最后根据链表结果写入cache
            cache[pretoken] = []
            i = 0
            while i != -1:
                cache[pretoken].append(ids[i])
                i = nxt[i]

        IDs = [None] * pos
        for special_token, pos_list in special_token_pos.items():
            for index in pos_list:
                IDs[index] = [self.reverse_vocab[special_token.encode("utf-8")]]
        for pre_token, pos_list in pretoken_pos.items():
            for index in pos_list:
                IDs[index] = cache[pre_token]

        IDs = list(itertools.chain.from_iterable(IDs))

        return IDs



    def decode(self, IDs: list[int]) -> str:
        bytes_str: list[bytes] = []
        for ID in IDs:
            bytes_str.append(self.vocab[ID])

        text = b"".join(bytes_str).decode("utf-8", errors="replace")
        return text
