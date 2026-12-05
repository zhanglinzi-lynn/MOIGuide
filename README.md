# MOIGuide

MOIGuide 用于研究社交机器人参与讨论时群体共识如何演化。模型将发言者、文本及其所属的讨论串组织为观点超图，在给定观察截点上提取三类特征，再通过边与节点互换的图卷积估计共识。仓库提供两个实验入口。`demo.py` 在历史讨论结构上模拟其后的人人、人机交互，`train.py` 用截点之前的信息预测下一时间窗的共识。

论文表3使用 `group_windows.py` 调用统一预测程序。五个外部基线、完整模型及其消融在各平台共用预测起点。一个窗口须有至少三名作者在至少两场讨论中就同一命题表态，才参与群体误差计算。可直接用已发布的匿名立场标签复跑。详见[表3实验记录与复算命令](TABLE3.md)和[中英文原文抽样核对](results/audit_notes.md)。

## 快速运行

在仓库根目录执行以下命令。推荐使用 Python 3.10 或更新版本。示例自带文本向量，安装依赖后可在 CPU 上离线运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py --data data/demo/weibo.json --out runs/weibo.json
python demo.py --data data/demo/rednote.json --no-bot --out runs/rednote_no_bot.json
python demo.py --data data/demo/twitter.json --topology WS --out runs/twitter_ws.json
python -m unittest -v test_moiguide
```

## 数据

示例取自 MIDSim 收录的 ICLR 2026 审稿信息泄露事件。每个平台保留最早出现的六个讨论串，仅将能够确定发布时间的记录纳入序列。纯转发仍可形成互动联系，有新增表达的记录才作为文本节点。

| 平台 | 讨论串 | 事件 | 有新增文本的事件 | JSON |
| --- | ---: | ---: | ---: | --- |
| 微博 | 6 | 94 | 54 | [weibo.json](data/demo/weibo.json) |
| 小红书 | 6 | 106 | 99 | [rednote.json](data/demo/rednote.json) |
| Twitter | 6 | 105 | 103 | [twitter.json](data/demo/twitter.json) |

JSON 可用 Python 标准库直接读取。事件含平台内匿名编号、相对时间、作者、讨论串及可追溯的上游关系。公开示例采用 32 维字符 n-gram 哈希向量。持有原始压缩包的研究者可以调整取样范围，也可以在本地用预训练模型重新编码。源数据修订号、字段说明、缺失值处理及重建命令见[数据说明](data/README.md)。

```python
import json
from pathlib import Path
from features import build_snapshot

records = json.loads(Path('data/demo/twitter.json').read_text(encoding='utf-8'))
snapshot = build_snapshot(records, cutoff=24.0, embedding_dim=records['embedding_dim'])
print(len(snapshot.user_ids), len(snapshot.text_ids), len(snapshot.thread_ids))
```

## 模型与实验

| 模块 | 对应实现 | 输入与输出 |
| --- | --- | --- |
| 多视角观点表示 | [features.py](features.py) | 读取截点前可见的活动与文本，生成用户、文本、讨论串特征及稀疏关联矩阵。缺少带时间戳的注册资料时，以已观测发言频率代理活跃度，并记录代理覆盖情况。 |
| 边–节点互换与共识识别 | [models.py](models.py) | 在三种表示上进行图卷积。读出时先在讨论串内汇聚文本，再对有文本的讨论串等权汇总。 |
| 多智能体交互与观点演化 | [simulation.py](simulation.py) | 给定初始立场、接触情景及用户关系，逐轮计算邻居影响、人机接触增量和关系变化，保留各轮的用户立场与共识。 |
| 预测与评价 | [train.py](train.py)、[evaluation.py](evaluation.py) | 构造下一窗观测目标，按时间顺序训练、选模并计算 MAE 和 RAE。另提供多次仿真的情景指标。 |

### 比较机器人接触情景

固定平台、随机种子及其他参数，可比较有无机器人时的立场轨迹。`--topology observed` 使用可追溯互动形成的用户关系；`BA` 和 `WS` 分别生成无标度与小世界对照网络。`--bots` 为机器人数量 $R$，`--contacts` 为每台机器人每轮连接数 $L$。游走速度 $\theta$ 由 `--theta` 指定，在更新式中作为机器人立场与所选讨论串平均立场之差的触发阈值。`--entry` 指定开始接触的轮次，默认从第 0 轮起算。`--no-human`、`--no-bot` 与 `--fixed-network` 分别用于关闭人人交互、关闭人机交互和固定初始关系。

```bash
python demo.py --data data/demo/weibo.json --seed 7 --steps 8 --no-bot --out runs/control.json
python demo.py --data data/demo/weibo.json --seed 7 --steps 8 --bots 2 --contacts 2 --theta 0.2 --out runs/contact.json
```

三个数据集均缺少经核实的账号机器人身份和个体立场。默认演示以固定种子生成初始立场，把机器人数量与接触条件作为外生设定。`scheduled_contacts` 记录安排的接触次数，`contacts_included_in_update` 记录满足阈值、实际进入更新式的次数。`equal_discussion_mean_of_simulated_stances` 先在讨论串内对模拟用户立场求均值，再对讨论串等权平均，可用于配对比较这两组情景。多个机器人同时影响同一用户时，论文的加性更新允许个体立场越出初始区间。

`neural_consensus` 单列神经网络读出的共识，`model_weights` 标明权重来源。默认演示使用固定种子的未训练权重，训练后可通过 `--checkpoint` 加载模型。沿用预测起点的文本及其归属时，用户关系变化只进入用户表示的更新，不能单独改变当轮基于文本与讨论串的神经读出。仿真接口支持在新文本实际可用后更新关联矩阵。单次演示的情景指标使用模拟立场均值，依赖多次独立运行方差的指标返回 `null`。

### 预测下一时间窗的共识

下列 `train.py` 命令演示单模型的固定时长训练。每个样本仅使用时间窗起点前的记录，先求各讨论串已标注帖文的平均立场，再对讨论串等权平均。论文表3采用多作者、多讨论的窗口参照，训练、验证和测试的时间切分及样本准入见[三平台预测实验](TABLE3.md)。

```bash
# 用合成的有标签序列验证训练与评价入口
python train.py --toy --epochs 2

# 用自行标注的真实数据训练，保存模型后供同一特征口径的示例调用
python train.py --data data/demo/weibo.json --labels /path/to/weibo_stances.csv --hours 6 --save runs/weibo.pt
python demo.py --data data/demo/weibo.json --checkpoint runs/weibo.pt
```

立场标注 CSV 包含 `event_id,stance` 两列。`event_id` 对齐相应平台 JSON 的匿名事件编号，`stance` 按同一争议命题编码为 −1、0 或 1。请仅提供有依据的文本标注；缺失标注直接留出。至少需要五个既有已标注目标、又有可见历史文本的时间窗。三份公开样本不附人工立场或共识真值；`--toy` 的标注和指标只供检验程序是否运行。使用相同划分和 `--user-only` 可训练仅保留用户视角输入的消融模型。

若希望使用 BERT，先按数据说明在本地导出带清洗文本的 JSON，安装可选依赖 `python -m pip install "transformers>=4.40,<5"`。随后在训练与演示命令中传入该 JSON 及相同的 `--bert-dir /path/to/local/bert`。程序从本地目录加载编码器，并在载入检查点时核对模型与分词器指纹。

## 参考项目

代码按数据准备、模型和实验入口组织，参考了 [MCMLP](https://github.com/zhanglinzi-lynn/MCMLP) 与 [TCNASA](https://github.com/zhanglinzi-lynn/TCNASA) 的仓库结构。事件序列与训练入口的组织也参考了 Okawa 与 Iwata 的[观点动力学公开实现](https://github.com/mayaokawa/opinion_dynamics)。三平台原始数据及相应许可见 [MIDSim 固定版本](https://github.com/CarrieLLx/MIDSim/tree/4e8ba215c3793d8466ee92c485b19a64f8adb679/datasets)。
