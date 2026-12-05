# 数据来源与示例

三份示例来自 Liu 等在 MIDSim 中整理的 ICLR 2026 审稿信息泄露事件。使用的版本为 `4e8ba215c3793d8466ee92c485b19a64f8adb679`。本地压缩包中 15 份 CSV 的 Git blob 散列与该版本一致。MIDSim 仓库随附 Apache-2.0 许可，原平台帖文未随本项目分发。示例只保留本地编号、相对时间、交互类别、关系和数值文本特征。[论文](https://arxiv.org/abs/2606.13140) · [源数据快照](https://github.com/CarrieLLx/MIDSim/tree/4e8ba215c3793d8466ee92c485b19a64f8adb679/datasets) · [原项目许可副本](../MIDSim-LICENSE.txt)

## 运行示例

每个平台取最早出现的 6 条讨论线程，保留其中按时间排序的前 160 条事件。该快照中三个平台均未达到 160 条上限。这种取样保留同一线程内回复的先后顺序，不依据讨论的最终热度筛选。线程按平台自身口径划分。

| 文件 | 线程 | 账号（含仅被提及者） | 事件 | 含新增文本的事件 | 首末事件相距（小时） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [微博](demo/weibo.json) | 6 | 90 | 94 | 54 | 151.66 |
| [小红书](demo/rednote.json) | 6 | 100 | 106 | 99 | 26.15 |
| [Twitter](demo/twitter.json) | 6 | 70 | 105 | 103 | 176.70 |

在项目根目录执行以下命令可从持有的原始快照重建示例。去掉两项取样参数，可转换全部具备时间记录的事件。

```bash
python prepare_data.py /path/to/datasets.zip --output data/demo --max-threads 6 --max-events 160
python prepare_data.py /path/to/datasets.zip --output /path/to/private/full
```

## 原始记录怎样转成事件

| 平台 | 主题及时间 | 上游事件与互动 |
| --- | --- | --- |
| 微博 | 原帖用 `notes.note_id` 定义线程，原帖和转发均取 `create_time`（秒） | `reposts.repost_id` 标识一次转发，`retweeted_note_id` 指向数据记录的原帖。记录中的转发链引文不会被当作该转发者的附言。 |
| 小红书 | 以 `note_id` 为线程，原帖取 `notes.time`，评论取 `comments.create_time`（毫秒） | `comment_id` 标识评论。`parent_comment_id` 为零的一级评论指向原帖，其余回复指向父评论。 |
| Twitter | 以 `conversation_id` 为原生会话，`tweet_id` 标识事件，`create_time` 以秒计 | `replyedTweet_id`、`quotedTweet_id`、`retweetedTweet_id` 分别标明回复、引用和转推。引用可以指向其他会话；同一推文同时回复和引用时，以回复为主关系，两个上游事件均保存在 `references`。 |

每条事件的作者来自 `user_id`。提及关系分别按 `at_relations` 中的 `repost_id`、`comment_id`、`tweet_id` 匹配事件，被提及账号取 `at_user_id`。同一事件对同一人的多次提及只记一次。微博仅能追溯源表记录的转发对象。小红书的缺省父评论标记可以解释为一级评论，Twitter 的缺失时间则无法给出事件的先后位置。

| 平台 | 原帖行 | 后续互动行 | 时间处理与去重 | 全量时间序列事件 |
| --- | ---: | ---: | --- | ---: |
| 微博 | 22 | 114 | 全部有时间；无重复事件 | 136 |
| 小红书 | 110 | 1,257 | 合并 17 条重复评论记录，重复行仅末次采集时间不同 | 1,350 |
| Twitter | 44 | 1,674 | 788 条普通转推缺少发布时间，未放入序列；另合并 5 条一推兼有回复和引用的重复记录 | 925 |

微博原帖数采用压缩包逐行统计值；MIDSim 论文表 1 报告 23 条。Twitter 的 925 条记录涵盖 265 个原生会话，引用帖可以开启新的会话。三平台的 `historical_notes.csv` 在该压缩包中为 Git LFS 指针。随源数据提供的 BGE 向量只覆盖部分帖子。示例按统一方法就地计算字符向量。

## 输入字段

- `schema_version` 为 1，`platform` 为 `weibo`、`rednote` 或 `twitter`。`users`、`threads` 只列本地 ID。仅在提及关系中出现的账号也收录于 `users`。
- `events` 按时间升序排列。每条记录含 `id`、`user`、`thread`、`time`、`kind`、`parent`、`has_text`。`time` 自该平台最早的可定时事件起，以小时计。不同平台的零点各自独立。`kind` 取 `post`、`comment`、`reply`、`quote` 或 `repost`。
- `parent` 是样本内可见的主上游事件 ID。原帖、样本外上游或上游晚于本事件时取 `null`。`references` 保留观测到的关系类别，目标不可见时其 `event` 为 `null`。`mentions` 为本事件直接提及的账号。截点建图时，只纳入该截点以前的记录。
- 清洗环节移除网址、@账号、微博转发引文和常见无附言标记。清洗后仍有内容的事件记为 `has_text=true`。这项标记表示有可编码的文字或表情，无法据此认定帖子明确表态。其余事件只保留传播联系。
- 示例的 `embedding_source` 为 `hashed_char_ngram`，`embedding_dim` 为 32。单条事件自身的字符二元组和三元组经有符号哈希、计数与逐条 L2 归一化后写入 `embedding`。该方法无需用整个语料拟合词表。无新增文本的事件省略向量。粉丝数、点赞数等采集终值未经时点核验，未加入早期特征。
- 这三个源数据集没有本文所需的独立逐帖立场、逐窗口共识和机器人身份标注。示例用于验证数据转换、特征提取与仿真流程；评估预测误差须另行提供观测目标。

## 本地编码与匿名编号

用户、线程和事件分别用 `u`、`t` 和 `e` 开头的顺序号表示。编号按全平台可定时事件首次出现的顺序生成，再截取样本。因此在同一原始快照中，示例与全量导出的同一对象具有相同编号。三个平台各自编号。如需跨修订快照对齐，首次及其后每次运行均指定同一私有映射目录。转换器以 SQLite 事务保留每个平台已有的编号，表 `aliases(kind, raw_id, local_id)` 可供人工标注对齐。该目录包含原始 ID，请留在本地项目之外。

如需本地 BERT 编码，使用 `--local-text` 在项目目录之外导出清洗后的 `text`。此模式省略哈希向量，供本地分词器和编码器读取。默认命令不写原文或原始 ID 映射。

```bash
python prepare_data.py /path/to/datasets.zip --output /path/to/private/text --local-text --id-map-dir /path/to/private/id_maps
```
