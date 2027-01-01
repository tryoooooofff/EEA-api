# v36 扩展：更大规模人写来源的数学和自然阅读

首批 5×116 题已完成并查看了类别汇总；因此本扩展的立项是**事后探索性**，不称预注册 confirmatory 检验，不用它挑选或部署模型。为减少模板诊断的权重，固定增加：96 道 GSM8K train 人写数学（首批未使用的、可访问历史排重后按同一固定哈希序列选择）；64 道 SQuAD v1.1 train 众包问题与对应维基百科段落（固定提交、一个文章至多一题、只选原文完整段落 150–600 字符及长度合适的问题/答案，哈希排序）。64 题在看到任何 SQuAD 模型输出前冻结并提交。筛选不使用模型得分或生成结果。

相同五模型、温度 0，数学延用首批直接/结构化/计算器回读流程。SQuAD 提供原始段落，要求只输出对应短语，评分同时记录严格规范化精确匹配和 SQuAD 风格 token F1（参考仅 train 标注中的第一个答案，不等同官方多参考答案验证集），保留原始输出；字段示例、切题与事实错误再做非盲代理定性审核。多领域比较仍是探索性的。

来源：Stanford SQuAD v1.1（Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, Percy Liang, *SQuAD: 100,000+ Questions for Machine Comprehension of Text*, EMNLP 2016，https://aclanthology.org/D16-1264/；维基百科段落与众包问题；CC BY-SA 4.0，https://creativecommons.org/licenses/by-sa/4.0/ ），来源固定 commit `eee5fdbf62f8613a7812b03419e6b29617b74fd1` 的 `dataset/train-v1.1.json`。本次 `supplement.jsonl` 中 SQuAD 项按 CC BY-SA 4.0 提供，标注了来源、ID、标题和无删改全文片段；增加了模型提示模板。GSM8K 来源、MIT 许可同主方案。

将问题及上下文与首批、可访问历史 train 和公开评测的题目字段进行精确比较（没有穷举旧记录的所有上下文字段）；旧 sealed 禁止读取、旧 SFT 缺失、语义变体/网上预训练污染未排除；SQuAD/GSM8K 均高度公开，不能称从未见过。筛选使题集偏短，英文为主，不代表真实世界分布。无需历史 final 或 sealed，出现上下文溢出或错误应记录，不得静默丢题。阅读 F1 仅字符词面，不证明事实理解。
