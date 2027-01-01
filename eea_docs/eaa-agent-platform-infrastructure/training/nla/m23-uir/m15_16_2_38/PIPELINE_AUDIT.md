# v38 后续只读接口与训练数据审计

## 范围

检查已固定的模型文件、tokenizer、训练/推理代码路径和非 sealed 的训练数据；没有训练、改权重、重跑 v36 或重跑 128 题基准。另做了 9 个 16-token 以内的推理路径一致性 smoke checks（每模型 3 个完整原题），这不是能力评分或基准样本缩减。未打开任何 sealed 文件或 `final.json`，未运行 final。

## 结论摘要

**未发现 tokenizer—checkpoint—基础生成器错配的证据。发现更强的训练/评测目标格式与任务分布差异，以及训练数据来源/多样性限制。**因此当前零正确率不应归因于 v38 的 token 解码、special token、模型载入或评分接线；但这份审计也不能单独证明根因一定是训练数据或模型容量。

## 已通过的接口核验

- 训练/推理共用的 SentencePiece 模型 SHA-256 为 `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013`，词表 32,768；BOS/EOS/PAD 分别为 `3/4/0`。该 tokenizer 文件在 D、B、E 各自的基准提交（D `217faa85…`、B `e84e15f…`、E `6197686…`）中哈希一致。
- 三个检查点均与已 pin 的 SHA、step 对齐；配置均为 `vocab=32768, d_model=384, 6 层, 6 头, head_dim=64, max_seq_len=2048`，输入 embedding 为 `(32768, 384)`，special token IDs 与 tokenizer 一致。严格载入通过，基础权重均为有限值；E50465 的独立 Engram state 也严格载入，312,256 个参数均有限。模型采用 tied input/output embedding。
- 活跃推理模块是仓库 `m15_16_2_36/evaluate.py`，训练 tokenizer/template 模块是 `m15_16_2_15/sft_v2/train_and_eval.py`。冻结套件 128/128 道题的 `plain` 提示都与训练模块的 `template(language, question)` 完全一致；plain、target-focused 和 evidence-first 三种原题提示的 SentencePiece encode/decode 往返均无差异、无替换字符，提示预算均低于 2048。
- 对 GSM 数学、英文自然阅读、中文受控阅读各一题，在 D/B/E 三个检查点上逐一比较模型标准 greedy `generate` 与 v38 带激活采集的 greedy 路径：**9/9 token 序列完全一致**。这些使用完整提示、最多 16 个新 token，只验证实现一致性，不是能力指标。

实际全量实验提示长度最大值仍为 plain 246、target-focused 272 tokens；受控阅读 evidence-first 的最大长度为 99。原题输入没有截断。

## 训练数据与任务格式审计

### D44465 的训练池

- 校验的 `train_d.jsonl.gz` SHA 与 D 清单一致；共 105,234 行，按 NFKC/casefold/空白规范化后的题面没有完全重复（0 个重复）。其中 27,345 条为 agent-generated math contrast，15,611 条为 agent-generated paired-context reading，另有 11,016 条 instruction、6,541 条 GSM、162 条 chat；62,152 条记录未带 `source` 字段，因而仅靠该文件无法细分其来源。
- 对 71,904 条带数学 expression 的训练记录，用同一安全计算器复算：答案与 response 中的 expression **71,904/71,904 一致**。对 15,611 条程序生成的 paired-context 阅读题，用题面中的物品/位置关系独立匹配目标项：标签与题面 **15,611/15,611 一致**。这是机械一致性检查，不代表语义质量或独立人工审核。
- D 的训练 checkpoint 记录了 63,580 次样本曝光：zh_tool 18,857、math_tool 16,830、GSM 12,857、instruction 8,153、reading 4,522、chat 2,361。阅读曝光约 7.1%；自然阅读能力不能仅从训练行数推断，且 15,611 条新增 paired reading 本身是模板化合成内容。

### B50465 / E50465 的继续训练

- `m15_16_2_35` 的数据 manifest hashes 与现存 `train.jsonl`、`dev.jsonl` 一致：训练 72 行、开发 32 行，由同一 agent 按相关模板生成，未独立人工审核。新增训练集是 20 条中英数学 tool 题与 32 条阅读题；数学 expression 标签 40/40 经安全计算器复核一致。开发集同样小且非盲测。
- 两个 6,000-update arm 各有 24,000 次样本曝光；其中新 pilot 484 次（约 2.02%），其余 23,516 次为旧训练池 replay。484 次抽样来自 72 行新训练数据，平均约 6.7 次/行（不是每行恰好相同次数）。所以这次继续训练没有带来大量独立、自然文本监督。

### 训练目标与当前评测接口不完全同分布

- D 的 `train_d.py` 对 zh_tool/math_tool 训练题在题面后追加 `INSTRUCTION`（要求 Known、Goal、Plan、Expression）；约一半目标是结构化列式，另一半是结构化输出后接“Calculator result / Final answer”的工具反馈。GSM 训练样例则监督多句解题文本。
- B/E 的 `train.py` 沿用相同工具题采样形式。当前 v38 plain 数学题面没有追加该结构化指令；target-focused 使用另一种“直接给最终值”的指令。因此 prompt wrapper/tokenizer 虽正确，**答案格式、是否调用工具、以及监督目标和当前直接短答案评分之间确有分布差异**。
- 阅读训练中大量样例是简单的 agent-generated 物品—位置配对；v38 自然阅读包含自然段落，受控阅读还需辨别时间先后/否定。验证过模板标签，不等同于自然语言覆盖或独立审查。

## 建议的下一项实验

如果要继续做能力区分，下一步应先比较**训练原生的结构化/tool 数学接口**与当前直接答案接口，而不是再换一个提示位置：在同一冻结、非 sealed 的完整 48 道自然数学题上保留原题全文，按训练格式请求 Known/Goal/Plan/Expression，分开报告字段、表达式执行正确、最终答案正确；不得把列式格式正确当作解题正确。此项是新的模型行为评估，不属于本次只读审计，运行前应单独确认范围。若训练原生接口仍失败，再进入独立人工审查数据和训练目标/容量审计。

## 范围偏差记录

在首次并行查看历史训练文件时，我误打开了 `m15_16_2_33/RESULTS.md`；该报告包含历史 final 结果摘要。这超出了“不读取 sealed/final”的要求。我没有打开 `final.json` 或 sealed 数据，也没有运行 final；本审计结论不引用该报告内容。后续已停止查看这类结果文件。
