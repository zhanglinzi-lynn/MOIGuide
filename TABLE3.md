# 表3　下一观测窗口的话题共识预测

三个平台的发言均围绕 ICLR 2026 审稿人身份泄露事件。预测任务是在起点已知的用户、文本和联系基础上，预测下一窗口中公开表达的、针对本轮评审公正性的总体立场。下表列出每个平台能进入比较的发言与窗口。[逐窗预测与数据散列](results/table3.json) · [逐帖匿名立场审计](results/context_stances.csv) · [双语开发样本与分类比较](results/audit_notes.md)

| 平台 | 有正文发言 / 可判立场 | 支持 / 反对 / 明确保留 | 入选窗口规格 | 有效训练 / 验证 / 测试窗 | 测试窗的可判发言 / 不同作者 / 讨论数 |
| --- | --- | --- | --- | --- | --- |
| 微博 | 78 / 9 | 8 / 0 / 1 | 开发期支持不足 | 1 / 0 / 0 | 无 |
| 小红书 | 1157 / 88 | 79 / 0 / 9 | 48 条新增发言 | 10 / 2 / 2 | 9/8/7，3/3/2 |
| Twitter | 903 / 101 | 94 / 1 / 6 | 48 条新增发言 | 7 / 3 / 1 | 4/4/4 |

## 立场与窗口的选择

“此次身份泄露损害了本轮评审的公正性”为三个平台的共同命题。明确陈述或从发言者自己的叙述中可辨认的支持、反对和明确保留判断分别记为 +1、−1、0。仅报道事件或表达一般情绪的发言留空。Qwen3-8B 在四种判断中选分数最高者，仅用严格早于本条发言的直接父帖解释省略与指代。在可定时的 2,411 条记录中，有 273 条没有新增正文，49 条没有可供判读的词语。Twitter 源表另有 788 行缺少可用时间，无法进入任何预测窗口。开发样本独立于时间上留出的验证和测试记录。标注核对使用模型辅助阅读，样本分层、类别不均衡，尚无人工金标准。情感与对象立场的区别亦见相关任务研究。[逐条审读及候选方法比较](results/audit_notes.md) · [立场判别共享任务](https://aclanthology.org/S16-1003/)

按各平台正文到达时间的 60% 和 80% 分位点固定训练、验证和测试段，同时间戳的发言进入同一段。候选包括 3、6、12、24、48 小时时钟窗和 6、12、24、48 条发言的到达量窗，均不重叠。计数窗在每段内自起点连续划分，末条发言与其他发言同时到达时纳入整批。先在训练和验证段比较可判发言进入合格窗的比例。优先满足至少两个训练窗、一个验证窗，然后以两段覆盖率中的较小值、合计覆盖的发言数以及验证和训练窗数依次择优。起始窗无历史或窗长跨越分段边界时舍去。测试发言的立场分布和误差均不参与选择。计数窗预测时已知篇数，需用时长的模型只利用此前同等篇数发言的用时作估计。[窗口选择规则和边界](group_windows.py)

合格窗口须同时涉及至少三位有立场的作者和两场有立场的讨论。先求同一讨论内每位作者的平均立场，再按作者、按讨论依次等权平均。模型共用预测起点，对具备开发期支持的平台先生成各个完整测试窗的预测，事后根据实际参与情况筛出可计分窗。这一参照反映已表态参与者。沉默用户的意见、未就此命题表态者的态度以及被排除时段的预测误差均未知。

## 模型误差

| 模型 | 微博 MAE / RAE | 小红书 MAE / RAE | Twitter MAE / RAE |
| --- | --- | --- | --- |
| 偏向同化 | 不可估 | 0.14208 / 0.99454 | 0.45093 / 无定义 |
| 活动驱动 | 不可估 | 0.19228 / 1.34594 | 0.21466 / 无定义 |
| 三体共识 | 不可估 | 0.14290 / 1.00033 | 0.39800 / 无定义 |
| SINN-DeGroot | 不可估 | 0.66989 / 4.68925 | 0.40964 / 无定义 |
| UniGO_s | 不可估 | 0.79783 / 5.58484 | 0.45224 / 无定义 |
| MOIGuide | 不可估 | 0.14286 / 1.00000 | 0.49999 / 无定义 |
| 仅保留用户视角 | 不可估 | 0.14286 / 1.00000 | 0.49999 / 无定义 |
| 去除人际交互 | 不可估 | 0.14286 / 1.00000 | 0.49999 / 无定义 |
| 固定预测起点关系 | 不可估 | 0.14286 / 1.00000 | 0.49999 / 无定义 |
| 完整模型（已确认机器人接触） | 不可估 | 不可估 | 不可估 |
| 去除人机交互（同一窗口） | 不可估 | 不可估 | 不可估 |
| 训练窗参照均值 | 不可估 | 0.14286 / 1.00000 | 0.44388 / 无定义 |

MAE 的单位为立场量表单位。RAE 以测试窗观测参照围绕其均值的绝对离差总和作分母，参照为常数时无定义。“训练窗参照均值”是可在预测起点给出的常数预测，与 RAE 的分母含义不同。两个接触子集模型只比较预测时已掌握机器人身份及直接接触证据的窗口，本次未能取得符合条件的记录。逐窗明细包含对完全相同文本规范化去重后、使用同一预测重新计分的敏感性比较。

小红书的两个参照为 5/7 和 1。MOIGuide 在两个起点均预测接近 1。训练期均值为 0.8442，与 MOIGuide 得到相同 MAE，因为落在这两个参照之间的任何常数预测都具有相同的平均绝对误差。Twitter 的唯一自动参照为 0.5，低于完整模型接近 1 的预测。小红书的偏向同化和 Twitter 的活动驱动分别给出该平台五个外部基线中的最小误差。窗数有限，无法据此确立模型排名。

### 换用逐帖复读参照

对留出段全部 429 条有正文的发言进行了另一套模型辅助阅读（微博 16、小红书 232、Twitter 181）。按作者本人是否判断事件影响本轮公正编码，分别有 0、5、9 条可判。审读者使用原文与严格更早的直接父帖，未用逐条预测方向或误差来改标。部分记录曾在覆盖诊断中见过。这是一次测量敏感性检验，没有人工金标准。仅替换测试参照，各模型预测值、候选规格、入窗门槛、参数和训练均保持固定。[逐条匿名复读记录](results/heldout_readings.csv) · [冻结预测的二次计分](results/heldout_sensitivity.json)

| 平台 | 自动 / 复读合格窗 | 共同合格窗 | MOIGuide 复读 MAE / RAE |
| --- | ---: | ---: | --- |
| 微博 | 0 / 0 | 0 | 不可估 |
| 小红书 | 2 / 0 | 0 | 不可估 |
| Twitter | 1 / 2 | 1 | 1.24999 / 4.99996 |

Twitter 两个复读窗口分别有 3 位作者在 2 场、3 场讨论中表态，窗口参照为 −0.5、0。第一个窗口也是自动标注下唯一合格的窗口，自动参照为 +0.5。参照方向发生改变而该窗预测保持 0.999989，说明标签归属本身已足以改变模型误差的解释。按窗内相同文本去重，两个平台在自动参照下的可评分窗口及 MOIGuide 误差均未变。这里的指标仅描述这些有条件计分的窗口。

## 复算

逐窗预测、观测参照以及 MAE 和 RAE 的分子与分母可通过下列命令核对，无需安装模型。查看 `runs[平台].window_protocol` 可追踪各候选窗口在训练、验证段的覆盖，以及最终测试窗的发言、作者和讨论数。[误差与群体窗口校验](table3_release.py) · [完整结果](results/table3.json)

```bash
python3 table3_release.py check
python3 measurement_sensitivity.py --out /tmp/moiguide-heldout-check.json
```

重跑预测需要完整 MIDSim 数据快照、Python 3.10 或以上版本及 PyTorch。输入为包含三个平台 CSV 的 `datasets.zip`，处理后各平台的匿名编号须与公开审计一致。下列命令使用本次归档的立场标签，Linux、macOS 均可在 CPU 上执行。原始文本在仓库外处理。原始数据版本与本次实验相同。[MIDSim 数据快照](https://github.com/CarrieLLx/MIDSim/tree/4e8ba215c3793d8466ee92c485b19a64f8adb679/datasets)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt "transformers==4.57.6" "sentencepiece==0.2.3"

archive=/path/to/datasets.zip
work=$(mktemp -d)
python prepare_data.py "$archive" --local-text --output "$work/raw"
python table3_release.py labels --out "$work/labels"
python auto_stance.py encode --data "$work/raw" --out "$work/encoded" --device cpu --batch-size 16
python audit_contacts.py "$archive" --output "$work/contacts"
for platform in weibo rednote twitter
do
    python group_windows.py --data "$work/encoded/$platform.json" --raw "$work/raw/$platform.json" \
        --labels "$work/labels/$platform.csv" --contacts "$work/contacts/${platform}_contacts.csv" \
        --epochs 8 --seed 7 --out "$work/runs/$platform.json"
done
```

实际预测环境为 Python 3.13.9、PyTorch 2.15.0、NumPy 2.5.5、Transformers 4.57.6、NetworkX 3.7。预测特征为冻结的多语种 BERT 对各帖单独编码得到的 768 维表示，采用非填充词元的末层均值，文本最大长度为 128 个词元。特征在 Apple MPS 上提取，模型在 CPU 上训练；其他硬件可能产生微小的浮点差异。程序仅以训练窗的发言与立场拟合文本估计，用验证窗 MAE 选择模型参数。单平台从头训练的 UniGO 使用 UniGO$_s$ 设置，SINN 使用 DeGroot 动力学约束。[文本编码与固定修订号](auto_stance.py) · [神经基线适配](neural_baselines.py) · [完整模型与消融](forecast_ablations.py)

如需重新推断立场，在 Apple Silicon 的独立虚拟环境安装 `mlx-lm==0.32.2`（本次使用 MLX 0.32.5、Transformers 5.26.0），执行下列命令。分类器只看到本条发言和此前已发表的直接父帖，记录四个候选词元归一化后的分数。分数仅供诊断，不代表经校准的正确概率。[原始提示与固定模型修订号](context_stance.py) · [模型权重](https://huggingface.co/Qwen/Qwen3-8B-MLX-4bit/tree/383413e909f3bc5303ce195ebbdf0339c5a1a2a3)

```bash
python context_stance.py --data "$work/raw" --out "$work/labels"
```

第一版的六小时单条发言评测及其数值可通过历史版本复查。仓库保留原始 NLI 匿名输出，便于比较哪些发言被改判。[历史实验记录](https://github.com/zhanglinzi-lynn/MOIGuide/blob/61cdd80debddf84e38be4b69ebeae1214efdc698/TABLE3.md) · [原始 NLI 判定](results/stance_audit.csv)
