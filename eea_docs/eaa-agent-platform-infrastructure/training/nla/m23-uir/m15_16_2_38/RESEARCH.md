# 方法依据与适用限制

## 采用的诊断方法

- **成对对照 + 连续答案分数**：使用共享故事、不同目标问题及互换答案的条件 log-prob margin。这样即使 exact match 为零，也能观察正确目标相对竞争目标是否更受偏好；仍须并列报告准确率与答案长度。
- **激活缓存与逐层干预**：仅在语义相关的配对输入之间交换某层 assistant-readout residual，观察答案 margin 如何变化；先检查原始 clean/corrupt 行为间隔，再解释 patch 效果。没有间隔时不把归一化恢复率当作结果。
- **多种方向和度量**：同时检查两个 patch 方向、答案 log-prob 差与离散正确率。注意力聚合和 logit lens 用于生成假说，不单独支持因果结论。

## 参考

1. Stefan Heimersheim, Neel Nanda, “How to use and interpret activation patching”, arXiv:2404.15255 (2024). 讨论 clean/corrupt 配对、denoising/noising、交互/冗余、patching 度量及 prompt 分布限制。<https://arxiv.org/abs/2404.15255>
2. Fred Zhang, Neel Nanda, “Towards Best Practices of Activation Patching in Language Models: Metrics and Methods”, ICLR 2024, arXiv:2309.16042. 实证比较 corruption 与评价度量，强调实验选择会改变解释。<https://arxiv.org/abs/2309.16042>

这两项方法论文不意味着该 20M 架构上必然存在可定位电路；v38 的每个发现仍限于固定 checkpoint、冻结题集及所选干预位置。
