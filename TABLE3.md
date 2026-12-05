# 表3　下一时间窗的话题共识预测

本次实验使用 ICLR 2026 审稿信息泄露事件在微博、小红书和 Twitter 的完整可定时记录。评价参照来自多语种模型的自动立场判定。三平台共有 7 个测试窗，每个窗口恰有 1 条表达通过判定阈值。因此，表中误差衡量预测值与该条表达的自动立场分值相差多少。Kpop 巡演和校园充电宝两个话题留待数据齐备后评测。[逐窗预测、输入散列与模型参数](results/table3.json) · [全部 2,411 条记录的匿名判定明细](results/stance_audit.csv)

## 立场与时间窗

三个平台统一回答“此次身份泄露是否损害了本轮评审的公正性”。冻结的 mDeBERTa 分别检验发言是否支持三项假设，即“损害了公正性”（+1）、“没有损害公正性”（−1）、“发言者明确保留判断”（0）。程序取各假设在自然语言推断三分类中的蕴含概率。最高分达到 0.40 且超过次高分至少 0.08 时保留，单纯报道事件、缺少词语或判断不明的记录可能留出。对无新增文字的互动仅保留传播关系。逐条明细按平台内匿名事件编号索引，给出三个蕴含分、分差、判定结果及排除原因。这些分数未经本事件的人工标注校准。[固定的中英文假设与判定程序](auto_stance.py) · [mDeBERTa 模型卡](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c)

| 平台 | 可定时事件 | 含新增表达 | 通过阈值（支持／明确中立／反对） | 训练／验证／测试窗 | 测试共识序列 |
| --- | ---: | ---: | --- | --- | --- |
| 微博 | 136 | 78 | 4（3／1／0） | 1／1／1 | 1 |
| 小红书 | 1,350 | 1,157 | 48（4／42／2） | 8／2／4 | 0，0，0，0 |
| Twitter | 925 | 903 | 9（8／0／1） | 4／1／2 | 1，1 |

时间从各平台最早的可定时事件起算，按 6 小时划分不重叠的窗口。对于窗口 $[t,t+6)$，输入仅使用 $t$ 前已有的发言、用户及联系。目标先对窗口内各场讨论中通过阈值的表达取均值，再对有可判表达的讨论等权平均。需有更早的文本历史，并能观察到窗口的结束时点。可计分窗口按时间顺序划入训练、验证和测试；仅使用训练窗口的立场校准文本估计，验证窗口选择参数。文本预测特征由独立的多语种 BERT 逐帖编码，取最后一层非填充位置的均值，形成 768 维向量。[窗口划分与统一评价入口](benchmark.py) · [多语种 BERT 固定版本](https://huggingface.co/google-bert/bert-base-multilingual-cased/tree/3f076fdb1ab68d5b2880cb87a0886f315b8146f8)

## 预测误差

| 模型 | 微博 MAE | 小红书 MAE | Twitter MAE |
| --- | ---: | ---: | ---: |
| 偏向同化 | 0.000000 | 0.222970 | 0.545501 |
| 活动驱动 | 0.097334 | 0.139896 | 0.750566 |
| 三体共识 | 0.000000 | 0.184697 | 0.690433 |
| SINN-DeGroot | 1.355479 | 0.112041 | 0.785936 |
| UniGO_s | 0.977041 | 0.019695 | 0.975230 |
| MOIGuide | 0.000159 | 0.001891 | 0.000009 |
| 仅保留用户视角 | 0.000058 | 0.004132 | 0.001146 |
| 去除人际交互 | 0.000159 | 0.001891 | 0.000009 |
| 固定初始关系网络 | 0.000159 | 0.001891 | 0.000009 |
| 去除人机交互（已核实接触子集） | 无可用窗 | 无可用窗 | 无可用窗 |

MAE 是各测试窗口绝对误差的平均值。RAE 的分母为同平台测试窗观测值相对其均值的绝对离差之和。此处各平台的测试序列分别恒为 1、0 和 1，故所有可计分行的 **RAE 均无定义**。人机消融还要求预测时已有可核实且具备时间信息的机器人接触记录；本次三个平台均有 0 个可用测试窗，该行和同一子集上的完整模型均无法计分。汇总文件中可凭窗口数区分两类空值。

偏向同化模型根据既有立场对邻居的正反信息赋予不同权重。活动驱动模型以截点前的发言活动估计激活率，并对同质选择、互惠条件下的接触求期望。三体模型在截点前实际共同参与讨论的作者之间构造三元组。[偏向同化原文](https://doi.org/10.1073/pnas.1217220110) · [活动驱动原文](https://doi.org/10.1103/PhysRevLett.124.048301) · [三体共识原文](https://doi.org/10.1103/PhysRevE.101.032310)

SINN 采用 DeGroot 动力学约束，在目标窗口中点按三类别的概率期望计算个体立场。UniGO 采用单数据集从头训练的 UniGO_s，使用前 10 个历史分箱和训练期校准的用户观点，未加载跨图预训练权重。比对各模型时使用相同的训练、验证与测试窗口。[SINN 原文](https://doi.org/10.1145/3534678.3539228) · [UniGO 原文](https://doi.org/10.1145/3696410.3714636) · [本仓库的适配实现](neural_baselines.py)

完整模型、去除人际交互和固定关系网络三行的误差相同。单步预测沿用截点已有的文本、作者–文本与文本–讨论关系。人际增量可改变个体观点，用户关系更新也可改变用户间的联系，但在这一条件下，两者不能单独改变当轮以文本和讨论表示计算的共识读出。模型逐窗计算了三个版本，并核对了读出的一致性。据此无法估计这些机制在后续新增发言或多轮演化中的作用。[消融实现及单步记录](forecast_ablations.py)

## 复算

从项目根目录执行以下命令。原始压缩包对应 MIDSim 修订号 `4e8ba215c3793d8466ee92c485b19a64f8adb679`，含 `weibo`、`rednote`、`twitter` 三个 CSV 目录。若希望从该公开版本重建压缩包，可获取该版本的 Git 对象后执行 `git archive -o datasets.zip 4e8ba215c3793d8466ee92c485b19a64f8adb679 datasets`。下列命令的 `work` 位于系统临时目录，可改为仓库外的持久目录以保留中间数据。[MIDSim 固定数据快照](https://github.com/CarrieLLx/MIDSim/tree/4e8ba215c3793d8466ee92c485b19a64f8adb679/datasets) · [输入文件说明](data/README.md)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt "transformers==4.57.6" "sentencepiece==0.2.3"

archive=/path/to/datasets.zip
work=$(mktemp -d)
python prepare_data.py "$archive" --local-text --output "$work/raw"

# 本次文本推理在 Apple Silicon 上使用 mps；其他主机可选 cpu 或 cuda。
device=mps
python auto_stance.py labels --data "$work/raw" --out "$work/labels" --device "$device" --batch-size 8
python auto_stance.py encode --data "$work/raw" --out "$work/encoded" --device "$device" --batch-size 16

python audit_contacts.py "$archive" --output "$work/contacts"
for platform in weibo rednote twitter
do
    python benchmark.py --data "$work/encoded/$platform.json" \
        --labels "$work/labels/$platform.csv" \
        --contacts "$work/contacts/${platform}_contacts.csv" \
        --target-source automatic_stances --hours 6 --epochs 8 --seed 7 \
        --out "$work/results/$platform.json"
done
```

首次运行会下载固定版本的两个文本模型，并验证权重、分词器与配置文件。也可以在 `labels` 和 `encode` 命令中分别用 `--model-dir` 指定对应的本地快照。默认输出不含原文和原账号。预测训练使用 CPU。可在汇总 JSON 的 `environment`、`forecast_text_features` 和 `runs` 中查看实际软件版本、数据散列及所选超参数；使用不同硬件作浮点推理时，逐位散列可能不同。[两种编码的模型修订号与校验逻辑](auto_stance.py)

如只需复算误差，以下命令直接读取已发布的目标和逐窗预测，无需模型或原始帖子。

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import fmean

runs = json.loads(Path("results/table3.json").read_text(encoding="utf-8"))["runs"]
for platform, run in runs.items():
    for name, row in run["rows"].items():
        pairs = row["predictions"]
        if pairs:
            errors = [abs(p["predicted"] - p["observed"]) for p in pairs]
            print(platform, name, len(pairs), fmean(errors))
PY
```
