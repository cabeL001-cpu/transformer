## 数据源
### 英文数据

#### Tinystory
- https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
- https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

#### OpenWeText
- https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
- https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz

### 中文数据



- 中国古典文献结构化语料集：(https://github.com/gujilab/chinese-classical-corpus/tree/09a6873e46760f20027e20bf48814f5c5cc05d66)
- 《史记》《三国志》《世说新语》《聊斋志异》《子不语》《阅微草堂笔记》等： [source/sources.json](classical_chinese/source/sources.json)、[source/history-sources.json](classical_chinese/source/history-sources.json) 和 [source/expansion-sources.json](classical_chinese/source/expansion-sources.json)。
- 《太平广记》： [Kanseki Repository](https://github.com/kanripo/KR3l0118/tree/7990feeb9c302e37942661d1b29abc22818cc204) 和[维基文库](https://zh.wikisource.org/wiki/太平廣記)

古文预训练按书划分，整部《汉书》和《孟子》留作验证集，其余书目去重后用于训练。


## 哈希值


| sha256 | file |
| --- | --- |
| b19ae88cfbc4016b304c348522455fe38ebac48fffed955adcc7191a89e38ccf | owt_train.txt.gz |
| bc73db5da2f19c360836b9c8a88094e13346ec83798c2f40060be39135768c80 | owt_valid.txt.gz |
| 6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443 | TinyStoriesV2-GPT4-train.txt |
| 6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d | TinyStoriesV2-GPT4-valid.txt |
| 41f2b6105754dc1f384ecc5c3805cfca85be355f0d6314b855ebd4747f225381 | classical_chinese/source/corpus.jsonl |
| 830457322229f0cb22573cee8ab5d479bc5e7f46bc5be9e5f334fdc981c37e43 | classical_chinese/train.txt |
| 2d6a3c11a157a1d11c267d276160dfb89ab6274d3b674598578eb9391362cce2 | classical_chinese/valid.txt |
| 35625551a4d2afc43280dba2de5158f3f5b1fbd6bccbb6c2dbc34b9b710f2e9c | classical_chinese/source/taiping-kanripo.tar.gz |
| 8fac3b424f6c3026344725214336a6f0d0035b07aec4566d1bf417c7ebd738d2 | classical_chinese/source/taiping-wikisource.jsonl |
| 6ba70c497b498b932af635f278146c6b7d164496614bbc3db28d68df2fc3084a | classical_chinese/train.jsonl |
| 7d4a56fb1c2aa23f9d57f433f8aa36282d8853bb09bc8b0e909da49bc8b68018 | classical_chinese/dev.jsonl |
| b8eb5c35f906fbbfca2cc89df8c7f079777833dd71a20757fc3c0fea25be94fb | classical_chinese/test.jsonl |
| 73faf10cd919eed5941d72ff850341d16b143cc1b6414f6871d30eea24028e73 | classical_chinese/expanded_new_documents.jsonl |


