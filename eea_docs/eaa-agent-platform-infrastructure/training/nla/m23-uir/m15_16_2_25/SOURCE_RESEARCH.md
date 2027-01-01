# 数据源调查（进行中）

* **GSM8K**：OpenAI 人工编写的 grade-school word problems，官方源 MIT；训练集已有 6,543 条在历史 SFT 使用，v23 又使用 37 条经同 agent 审查的 train 子集。题意、单位及非注释推导仍需逐条检查，算式校验不代表可靠标注。来源 https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c ，原始训练集 SHA `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`。
* **IGCSE 真题和评分标准**：Cambridge 官网说明不授权电子出版历年试题或复制评分标准，且不授权完整试卷。https://help.cambridgeinternational.org/hc/en-gb/articles/115004418469-How-do-I-apply-for-permission-to-use-Cambridge-copyrighted-material 。暂不下载、复制、训练或归档，除非明确获得所需使用权限；类似难度的新生成题也不能称作官方真题或官方评分标准。
* **OpenMathInstruct-2**：NVIDIA 数据卡标 CC BY 4.0，问题含 GSM8K/MATH 原题及扩展，生成解由 Llama 3.1 405B 产生，扩展题的 expected answer 是多数投票，不是人工真值；长问题及底层来源权利、污染均需评估。数据集 https://huggingface.co/datasets/nvidia/OpenMathInstruct-2 ，当前沙箱网络允许的主机不含 huggingface.co，未下载数据，不当作训练材料。Llama 及来源署名和其他适用条款待核。
* **NuminaMath-CoT**：现行数据卡显示 Apache 2.0，源含试卷 PDF、论坛、奥赛及合成题，历史版本出现过不同许可；OCR/翻译、下游原始材料的权利和答案质量须逐项核查，不能以卡片一行直接推断所有底层权利。https://huggingface.co/datasets/project-numina/NuminaMath-CoT/blob/main/README.md 。沙箱未下载该数据。
* **OpenR1-Math-220k**：数据卡标 Apache 2.0，题源 NuminaMath 1.5，DeepSeek 生成多条思路；多数按最终答案做 Math Verify，约 12% 用模型判别，不能当所有推导逐步验证。https://huggingface.co/datasets/open-r1/OpenR1-Math-220k 。沙箱未下载。
* **OpenMathReasoning**：NVIDIA 数据卡标 CC BY 4.0；问题来自 AoPS 论坛、经模型整理，解答是模型生成的长 CoT/TIR，部分 expected answer 来源于多数投票；底层论坛权利不因数据卡标注而自动明确。生成文本可能很长，与本模型上下文/算力不匹配，当前不放行。https://huggingface.co/datasets/nvidia/OpenMathReasoning 。沙箱未下载。
* **DeepMind Mathematics Dataset generator**：Apache 2.0 的学校数学合成生成代码，多种算术、代数和数论模块；https://github.com/google-deepmind/mathematics_dataset/tree/427f45075f84b8b9774950196ad63867ca20ffb3 。生成结果不是自然考试题，需自行校验答案，去除有歧义或无验证器的类别，课程范围受到模板局限。固定源码归档 SHA-256 `e0d3e1d19d601d51af21c06ace48d2be6cdd8e7396f3f5a714c05372208601ed`，运行环境 numpy 1.26.4、sympy 1.14.0、six 1.16.0、absl-py 2.1.0；后两者安装在临时目录。

当前已检查并释放的空间：将 F1080、F1205 已验证的冗余恢复副本与各自原件逐文件 SHA 比对一致，确认私人远端仍有对应提交后，仅删除这些可重建副本；保留原件和远端，没有删除任何唯一历史权重或 optimizer。根盘紧张，训练产物将使用 tmpfs 分区并验证远端恢复。
* **SVAMP**（最终一次公开对照候选而非训练集）：Arkil Patel 等，以 ASDiv-A 示例改写的 1,000 条低年级文字题；仓库 MIT（版权和许可见 `SVAMP_LICENSE.txt`），底层 ASDiv 题源权利不自动由仓库许可证完全消解，不再分发原始数据。固定 commit `78e727689e1c1bebfc4be39c446898e8e10b0518`，文件 Git blob `aad093525105c6331581d7082250b9c22578271e`；与生成式训练数据来源不同，但公开题可能被预训练见过，与未知历史语义或不可访问 sealed 的排除无法证明。只准在冻结候选后一次性测试，不可依据结果再训练/选参；不访问 GSM8K test，因为 v17 的 restricted 候选包含其中部分题而无法在不读取其保密选择的前提下保证排除。

* **撤回 SVAMP 使用**：后续核实 [ASDiv 数据集 README](https://github.com/chaochun/nlu-asdiv-dataset) 标注 CC BY-NC 4.0，且题目来自第三方网站；SVAMP 改写题不应只凭其仓库 MIT 自动推断可用于任意商业用途。未确定用户用途，故不运行最终 SVAMP 评测，也不分发原题/标签。对应 manifest/代码保留为此前冻结计划的历史记录，不表示可用授权。
