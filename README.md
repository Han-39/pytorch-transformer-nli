# 从零实现 PyTorch Transformer：中文自然语言推理（NLI）

用 **PyTorch 手写 BERT Transformer 编码器、WordPiece 分词器和 NLI 分类头**，加载真实的预训练模型
[`IDEA-CCNL/Erlangshen-Roberta-110M-NLI`](https://huggingface.co/IDEA-CCNL/Erlangshen-Roberta-110M-NLI)
权重，判断两个中文句子之间的逻辑关系：

| 标签 ID | 英文标签 | 中文含义 | 例子 |
|---:|---|---|---|
| 0 | `CONTRADICTION` | 矛盾 | 前提「价格很高」 vs 假设「价格很便宜」 |
| 1 | `NEUTRAL` | 中立 | 前提「小红周末去爬山」 vs 假设「小红有哥哥」 |
| 2 | `ENTAILMENT` | 蕴含 | 前提「每天喝牛奶」 vs 假设「有喝牛奶的习惯」 |

> 这里的「从零」是指 **模型结构、注意力、层归一化、池化、分类头、权重映射、WordPiece 分词和前向推理全部自己实现**；
> 不调用 `nn.TransformerEncoder`、`transformers` 模型或 `AutoModel`。核心运行路径只依赖 `torch` 和 Python 标准库。
> 预训练权重来自公开的第三方模型，不是本仓库训练得到。模型是 Encoder-only 的 Transformer（BERT 系列），用于理解/分类，不是文本生成模型。

> **仓库内容**：这里只提交源代码、测试、文档和聚合指标。约 390 MB 的预训练权重与 OCNLI
> 原始数据不进入 Git，请按下方「快速开始」用下载脚本获取。

## 实测结果

运行环境：Python 3.13.2、PyTorch 2.9.1+cpu（14 线程 CPU）。

### 1. 自然语言推理演示

```text
（节选：省略了部分样例的概率行；完整输出可运行复现）
模型: Erlangshen-Roberta-110M-NLI | 参数量: 102,269,955
权重: 201 个张量全部加载 | 设备: cpu | 最大长度: 512
标签: 矛盾 / 中立 / 蕴含 (CONTRADICTION / NEUTRAL / ENTAILMENT)

[1] 预测: 蕴含 (ENTAILMENT) | 置信度: 97.20%
  前提: 小明每天早上都会喝一杯牛奶。
  假设: 小明有早上喝牛奶的习惯。
  概率: 矛盾 CONTRADICTION: 0.03% | 中立 NEUTRAL: 2.76% | 蕴含 ENTAILMENT: 97.20%

[2] 预测: 蕴含 (ENTAILMENT) | 置信度: 84.43%
  前提: 这只狗在院子里追着球跑。
  假设: 这只狗在院子里玩球。

[3] 预测: 矛盾 (CONTRADICTION) | 置信度: 99.90%
  前提: 这家超市的商品价格很高。
  假设: 这家超市的商品价格很便宜。

[4] 预测: 矛盾 (CONTRADICTION) | 置信度: 97.96%
  前提: 他花了三个小时才修好自行车。
  假设: 他用了不到一个小时就修好了自行车。

[5] 预测: 中立 (NEUTRAL) | 置信度: 98.55%
  前提: 小红打算周末去爬山。
  假设: 小红有一个哥哥。

[6] 预测: 中立 (NEUTRAL) | 置信度: 99.38%
  前提: 这家餐厅的菜很好吃，价格也不贵。
  假设: 这家餐厅在市中心。

演示抽查: 6/6 与人工参考标签一致。
```

这 6 条是手工编写的演示/抽查样例，不是基准测试结果。完整输出可用 `python run_nli.py` 复现。

### 2. OCNLI 开发集评估（10097 条）

```bash
python evaluate_ocnli.py --limit 0 --batch-size 64 --output evaluation/ocnli_full_results.json
```

| 指标 | 数值 |
|---|---:|
| 评估条数 | 10097 / 10097（全量，无抽样） |
| Accuracy | **89.94%**（9081 / 10097） |
| Macro-F1 | **90.01%** |
| 用时 / 吞吐 | 265.48 s / 38.0 条/秒（CPU，batch=64） |

| 类别 | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `CONTRADICTION` 矛盾 | 93.64% | 90.46% | 92.02% | 3334 |
| `NEUTRAL` 中立 | 85.20% | 89.15% | 87.13% | 3448 |
| `ENTAILMENT` 蕴含 | 91.52% | 90.23% | 90.87% | 3315 |

混淆矩阵（行 = 真实标签，列 = 预测标签）：

| 真实 \ 预测 | CONTRADICTION | NEUTRAL | ENTAILMENT |
|---|---:|---:|---:|
| CONTRADICTION | 3016 | 260 | 58 |
| NEUTRAL | 155 | 3074 | 219 |
| ENTAILMENT | 50 | 274 | 2991 |

说明：

- 数据来自 Hugging Face 数据集 `Fred666/ocnli` 的 `ocnli_test_std.csv`，即 CLUE OCNLI `dev.json` 的 UTF-8 CSV 转换版；
  来源和字段见 [`evaluation/ocnli/DATASET_SOURCE.md`](evaluation/ocnli/DATASET_SOURCE.md)（原始 CSV 不随仓库分发）。仅做推理评估，没有在本项目里训练或微调。
- OCNLI 原始数字标签是 `0=entailment, 1=neutral, 2=contradiction`，与模型分类头的 ID 顺序正好相反；
  [`evaluate_ocnli.py`](evaluate_ocnli.py) 的 `OCNLI_LABELS` 做了显式映射，没有把数字直接当成模型标签。
- 聚合指标保存在 [`evaluation/ocnli_metrics.json`](evaluation/ocnli_metrics.json)。本次运行生成的逐条结果（含原句、概率、预测）保存在本地
  `evaluation/ocnli_full_results.json`，约 4.3 MB；它包含数据集内容，因此已加入 `.gitignore`，重新运行评估即可生成。
- 这是 OCNLI dev 上的结果；模型卡报告的 OCNLI 数值使用不同评测设置/划分，不能直接比较。

### 3. 与 Hugging Face 参考实现数值核对

可选运行 `python compare_with_transformers.py`（需要额外安装 `transformers==4.46.3`，主程序不依赖它）。
本次验证结果：

- 9 组句对的 `input_ids`、`token_type_ids`、`attention_mask` 与官方 tokenizer **逐元素一致**；
- 10 条边界文本（空串、重音字母、CJK 混合、emoji、全角字符、多空白、长词等）的 tokenizer 输出一致；
- 9 组句对的 logits **最大绝对误差 `3.144e-06`**（CPU，float32）。

详见 [`compare_with_transformers.py`](compare_with_transformers.py)。

### 4. 自动化测试

```bash
python -m unittest discover -s tests -v
# Ran 22 tests in 7.012s — OK
```

覆盖：手写 LayerNorm 对 `F.layer_norm`、logits/loss/反向梯度、padding 不污染 logits、位置越界等异常输入、
显式 checkpoint key 映射与缺键/多余键/形状错误拒绝、分词/截断/segment ID/未知字、端到端真实权重加载、
batch padding 与单条推理一致、6 条演示样例、截断、JSON 导出。没有下载权重时，真实模型相关测试会自动跳过。

## 快速开始

### 1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

需要 Python ≥ 3.10；开发环境为 Python 3.13.2 + PyTorch 2.9.1+cpu。CPU 可运行，有 CUDA 时 `--device auto` 会自动使用 GPU。
`requirements.txt` 只含 `torch` 和用于下载脚本的 `huggingface_hub`。

### 2. 下载预训练模型与 OCNLI 数据

```bash
python download_checkpoint.py
python download_ocnli.py
# 可选镜像：python download_checkpoint.py --endpoint https://hf-mirror.com
# 可选镜像：python download_ocnli.py --endpoint https://hf-mirror.com
```

预训练权重会下载到 `pretrained/Erlangshen-Roberta-110M-NLI/`，OCNLI 开发集 CSV 会下载到
`evaluation/ocnli/ocnli_test_std.csv`；这两个目录都被 Git 忽略。模型目录包含：

| 文件 | 用途 |
|---|---|
| `config.json` | 12 层、768 隐藏维度、12 头、FFN 3072、词表 21128、最大位置 512、3 个 NLI 标签 |
| `vocab.txt` | 21128 个 BERT WordPiece 词元表，我们自己的 tokenizer 读取它 |
| `pytorch_model.bin` | 官方预训练权重，约 409 MB；自写加载器读取并映射 |
| `README.md` | 原模型说明（Apache-2.0，模型作者 IDEA-CCNL） |

### 3. 运行中文 NLI 推理

```bash
# 默认：6 条演示样例
python run_nli.py

# 单条推理（显示 WordPiece 词元）
python run_nli.py --premise "这家超市的商品价格很高。" --hypothesis "这家超市的商品价格很便宜。" --show-tokens

# JSON 输出（适合程序集成）
python run_nli.py --premise "猫在沙发上睡觉。" --hypothesis "猫在休息。" --json

# 交互模式，输入空前提退出
python run_nli.py --interactive

# 指定设备/最大长度（上限 512）
python run_nli.py --device cuda --max-length 128 --premise "前提" --hypothesis "假设"
```

在 Python 中调用：

```python
from transformer_from_scratch.pipeline import NLIPipeline

pipeline = NLIPipeline("pretrained/Erlangshen-Roberta-110M-NLI", device="auto")
pred = pipeline.predict(
    "小明每天早上都会喝一杯牛奶。",
    "小明有早上喝牛奶的习惯。",
)
print(pred.label, pred.label_zh, f"{pred.confidence:.2%}")
# ENTAILMENT 蕴含 97.20%
print(dict(zip(pipeline.labels, pred.probabilities)))
```

批量推理：`pipeline.predict_batch([(前提1, 假设1), (前提2, 假设2), ...])`。

## 实现细节

### 目录结构

```text
transformer_from_scratch/
  model.py        # 手写 BERT Encoder、Backbone、Pooler、分类头、权重加载器（无 transformers）
  tokenizer.py    # 手写 BERT WordPiece 分词器、句子对拼装、截断、mask/segment IDs
  pipeline.py     # NLIPipeline：分词 → 张量化 → 模型前向 → softmax → Prediction
__init__.py       # 导出公共 API
run_nli.py               # 命令行推理：演示 / 单条 / JSON / 交互
evaluate_ocnli.py        # OCNLI CSV 评估：指标、混淆矩阵、逐条 JSON
compare_with_transformers.py # 可选：与官方 Hugging Face 实现做数值核对
download_checkpoint.py   # 从 Hugging Face Hub 下载权重/词表/配置
download_ocnli.py        # 从 Hugging Face Hub 下载 OCNLI 开发集 CSV
tests/                   # 22 个 unittest 用例
evaluation/              # OCNLI 来源说明、数据文件（本地）与聚合指标
```

### 1. Transformer 编码器（`model.py`）

使用到的 PyTorch 基础算子只有 `nn.Embedding`、`nn.Linear`、`nn.Parameter`、`nn.Dropout`、`F.gelu` 等；
注意力、归一化、mask 都手写。前向路径完全不用 Hugging Face 的类。

```text
input_ids (B, L) ──► Embedding ──┐
token_type_ids ────► Embedding ──┼─ 相加 ──► LayerNorm ──► Dropout
position_ids ──────► Embedding ──┘
                                                │
                         ┌──────────────────────▼──────────────────────┐
                         │  Transformer Block × 12                    │
                         │   MultiHead Self-Attention (12 heads)       │
                         │   └─ 残差相加 + LayerNorm                   │
                         │   FFN: 768 → 3072 → GELU → 768             │
                         │   └─ 残差相加 + LayerNorm                   │
                         └──────────────────────┬──────────────────────┘
                                                │
                  [CLS] 位置的隐状态 ──► tanh(Linear(768→768)) ──► Dropout ──► Linear(768→3) ──► logits
```

- **缩放点积注意力**：对每个头手写
  $Q=XW_Q,\ K=XW_K,\ V=XW_V$，
  $A=\operatorname{softmax}(QK^\top/\sqrt{d_k})\,V$。
  `attention_mask` 中 padding 位置（0）在 softmax 前被加上一个极小负数（masked），真实词元才参与注意力。
- **多头**：768 维拆分为 12 个头，每头 64 维；多头结果拼接后再做输出投影。
- **Post-LN**：Attention 和 FFN 后都采用 `LayerNorm(x + drop(x))`，与官方 BERT 一致。
- **LayerNorm 手写**：按最后一维计算均值、方差，使用可学习的 `weight`（初始 1）、`bias`（初始 0），`eps=1e-12`。
- **Pooler**：取 `[CLS]` 最后隐状态，经 `tanh(W x + b)`；再经过分类 dropout 和 `Linear(768, 3)` 得到三个类的 logits。
- **GELU**：与 PyTorch 的精确 GELU 一致（BERT 原始实现；非 tanh 近似）。
- **只支持检查点配置**：`BertConfig` 从 `config.json` 读取本模型需要的字段；验证头维度可整除、最多 512 个位置、分类数 3 等。
- `forward` 返回 `SequenceClassifierOutput(loss=None, logits=logits)`；传入 `labels` 时额外计算交叉熵 loss，方便扩展训练。

模型参数量合计 **102,269,955**：词嵌入 21128×768、12 层 Transformer、pooler 和 768→3 分类头。

### 2. WordPiece 分词器（`tokenizer.py`）

纯 Python 实现，读取模型的 `vocab.txt`：

1. 文本清洗：去掉 NUL/替换字符/控制字符，连续空白合并成单个空格；
2. CJK 字符前后插空格；ASCII/Unicode 标点拆分；
3. 英文小写、去重音符号（NFD 后移除组合音标）；
4. 贪心最长匹配 WordPiece：首个子词无 `##`，后续子词带 `##` 前缀；整词找不到匹配时输出一个 `[UNK]`；
5. 句对拼装：`[CLS] 前提 [SEP] 假设 [SEP]`，生成
   `input_ids`、`attention_mask`、`token_type_ids`（前提+第一 SEP 为 0，假设+第二 SEP 为 1）；
6. 长度控制：总长超过上限时，从当前更长的句子尾部逐个删除子词，直到保留三个特殊 token 后满足预算；
   `truncated` 标记是否发生截断。模型位置编码上限 512，`--max-length` 不能超过 512。

对于本模型词表：`[PAD]=0`、`[UNK]=100`、`[CLS]=101`、`[SEP]=102`。
词表实际共 21128 个 token（id 0..21127），与 `config.vocab_size` 一致。`vocab_limit` 作为防御性检查，
会把任何越界词元 ID 映到 `[UNK]`，避免嵌入层索引错误。

说明：本 tokenizer 处理的是自然文本；原文里的 `[CLS]` 等字面量会被当普通标点文本而不是特殊词元（内部模板只由 `encode_pair` 添加）。
在 CPU 上，6 条演示首次运行主要耗时是加载约 409 MB 的权重。

### 3. 加载官方预训练权重

`pytorch_model.bin` 是 Hugging Face 的官方检查点（不是本项目导出的副本）。我们的模块命名与官方不同，因此
[`model.py`](transformer_from_scratch/model.py) 中的 `convert_checkpoint_key()` 做了显式、确定性的名称映射，例如：

| 官方 checkpoint key | 本项目模型 key |
|---|---|
| `bert.embeddings.word_embeddings.weight` | `embeddings.word_embeddings.weight` |
| `bert.embeddings.LayerNorm.weight` | `embeddings.norm.weight` |
| `bert.encoder.layer.0.attention.self.query.weight` | `encoder.layers.0.attention.q_proj.weight` |
| `bert.encoder.layer.0.attention.output.dense.weight` | `encoder.layers.0.attention_out.weight` |
| `bert.encoder.layer.0.intermediate.dense.weight` | `encoder.layers.0.ffn.fc1.weight` |
| `classifier.weight` | `classifier.weight`（原样加载） |

加载流程（`load_pretrained_checkpoint`）：

1. `torch.load(..., map_location="cpu", weights_only=True)` 安全读取 PyTorch 权重；
2. 校验 `state_dict`/`model_state_dict` 包装（兼容常见导出）；
3. 按键映射转换，忽略非参数的 `bert.embeddings.position_ids` 缓冲区（本项目位置编码由 `register_buffer` 自动生成）；
4. **严格**核对缺失键、多余键、每个张量的形状；任何不一致直接抛错，避免悄悄保留随机初始化；
5. `model.load_state_dict(mapped, strict=True)`，永久迁入 CPU/GPU 并 `eval()`；推理时使用 `@torch.inference_mode()`。

本模型加载报告：**201 个参数张量全部成功加载，102,269,955 个参数**；只忽略 1 个 position buffer。
[`tests/test_pipeline.py`](tests/test_pipeline.py) 还抽查了第 0 层 Q 投影和分类头权重，与原始 checkpoint 逐元素相等。

### 4. 推理流水线（`pipeline.py`）

`NLIPipeline` 负责把 tokenizer、模型和输出后处理串起来：

1. 对每个 `(前提, 假设)` 调用 `encode_pair`，生成长度不超过 `max_length` 的 `Encoding`；
2. 一个 batch 内右对齐 padding 到最长序列；根据 `attention_mask` 屏蔽 padding，`token_type_ids` 区分前提/假设；
3. 前向得到 logits，`softmax(logits.float(), dim=-1)` 得到三类概率，`argmax` 为预测标签，最大概率为置信度；
4. 返回 `Prediction`：原文本、标签 ID、英文/中文标签、置信度、概率、logits、WordPiece 词元、是否截断。

标签顺序读取自 `config.json` 的 `id2label`（0=CONTRADICTION、1=NEUTRAL、2=ENTAILMENT），中文名由 `LABEL_ZH` 给出。
批推理时按 `batch_size` 分块；padding 位置不会影响真实词元的 logits（已由测试验证）。
`resolve_device("auto")` 有 CUDA 就选 CUDA，否则 CPU。

## 常用命令汇总

```bash
python -m pip install -r requirements.txt
python download_checkpoint.py
python download_ocnli.py
python run_nli.py
python run_nli.py --premise "这家超市的商品价格很高。" --hypothesis "这家超市的商品价格很便宜。" --show-tokens
python run_nli.py --interactive
python evaluate_ocnli.py --limit 1000
python evaluate_ocnli.py --limit 0 --batch-size 64 --output evaluation/ocnli_full_results.json
python -m unittest discover -s tests -v

# 可选：与 HF 官方实现对照（会额外安装 transformers）
python -m pip install -r requirements-parity.txt
python compare_with_transformers.py
```

`evaluate_ocnli.py` 的 `--limit` 默认 1000（按标签分层、固定随机种子 2026 抽样）；`--limit 0` 表示全量评估。

## 验证与调试记录

- 修过分词器清洗中把英文单词间空格删掉的早期错误；修复后用中英文普通句子与 HF 对照，词元 ID 完全一致。
- 修过测试中 `\x00`/`\ufffd` 的字符串字面量写法，以及测试临时目录在受限 Windows 沙箱下创建/清理的问题；
  最终测试使用项目内普通目录，跑完后自动清理。
- 自查词表时注意：不要用 `str.splitlines()` 统计 `vocab.txt`（Unicode 行分隔符会被误拆）；应按 `open(..., newline=...)` 的
  实际行序读取。真实词表末尾 `##😂=21126`、`##😎=21127` 都是合法 ID，无越界。
- 对同一批输入，padding batch 推理与逐条推理的 logits/probabilities 在 `1e-4`/`1e-5` 内一致（测试断言）。
- 主流程无网络调用；只有 `download_checkpoint.py` 需要联网。模型推理不会 import `transformers`。

## 已知边界

- 这是 **BERT Encoder 的推理实现**，没有实现解码器、生成式语言模型训练或微调。
- 结构/超参数针对当前 3 分类、512 长度检查点校验；换用不同结构/标签数的 BERT 模型需调整 `BertConfig`、`_LAYER_KEY_MAP`/校验逻辑。
- 输入超过 `--max-length` 会按 BERT 句对规则截断，可能丢失语义；`Prediction.truncated` 与 CLI 会提示。
- 预训练权重和 OCNLI 数据来自第三方；权重为 Apache-2.0（见模型内 README），引用信息见原模型卡。本项目仅用于学习和推理验证。
