# 资产保存与恢复记录

* 最终候选 F26870（20,108,160 参数）及完整优化器提交在当前私人 Git 分支资源提交 `9e897124f534711d3d3417fa2d7c2997053f7a91`；模型 SHA256 `ce937671ceef23a86f01f9d7a15a5e72c22646ba367f4521dcd7d2f9b26c9c58`，优化器重组 SHA256 `afac22063f43fae9e2f683c0a650e39e7c02679d4f62d0ce7e8f070d8824a04a`。资源为实验版本，不推广。
* 从该远端提交下载到同一台机器新目录，模型及 4 个 optimizer 分块逐个通过字节数、SHA256 与 Git blob SHA1；重组 optimizer SHA 通过，模型 strict-load、参数数目、有限性、56 个状态 step=26870、固定 tokenizer 和中英确定性推理通过。此为同机恢复，不是异机验证或 GitHub Release。
* `text_remote_verify.json` 记录从同一个远端提交重新下载核对的 40 个小文件，字节数、SHA256 和 Git blob SHA1 均通过；这不等于独立机器复现训练。
* 原始本轮轮换策略先删掉了第一轮 F14870；虽然第一轮 dev 得分较高，但已无法恢复该轮 checkpoint，不能虚称最优选模。中途更改规则后，最终按开发集从第二轮起可用 checkpoint 选出 F26870。末尾 F38870 随后另存入当前分支提交 `d874d6b36b3e93b51d3bc2bb2fafeafa348fbc20`，并已同机远端恢复；它未参与最终测试选择。
* 第一次归档失败：`git commit` 尝试懒加载历史 blob 导致共享内存满；已删除该失败的临时 pack，采用 `write-tree --missing-ok` 和 `commit-tree` 成功推送，未修改或清理任何用户应用改动。后续尝试将主仓 index 与远端对齐时一次 `read-tree -m` 再次触发懒加载且根盘满；删除该次失败留下的临时 pack，改用仅对 46 个新增路径 `--info-only` 填充索引并对本地不存在的大资源设置 skip-worktree，现 HEAD 与远端一致，用户原有未暂存改动保留。
* 小文件多数在工作树可直接查看；5 个压缩逐样本日志与 5 个模型/optimizer blob 为避免磁盘不足设置 skip-worktree，仍在该远端提交。临时目录和仓库根盘空间紧张，不要直接检出大 blob；使用已有恢复脚本流式下载至空间充足的目标。

* F38870 模型 SHA256 `f3cf0807138fc1184e230efdd39c7aa9184fddd808e7c15de28dda445bcac5fe`；完整 optimizer SHA256 `99f9c1279afa14224ae8c833cba6364e01b681ff63442d9d7cce292e55a92c05`。其模型与 4 块 optimizer 均从远端重新下载并验证字节、SHA256 和 Git blob；完整优化器重组校验通过，模型 strict-load，56 个状态均为 step 38870，中英确定性推理通过。仍是同机恢复，不代表模型有效或推荐推广。

* 从 `dd778391d15abc6e365aefaa56ad59cfb67a7511` 的远端新建干净目录，下载合同测试所需 19 个开放小文件，逐一核对 Git blob SHA1；在同一机器、复用本机 Python/torch/sentencepiece 的条件下运行全部 5 项合同测试，通过。记录见 `clean_remote_verification.json`。这并非独立机器复现，测试也不能保证数据标签的语义正确。

* 固定种子从已曝光 dev 抽取 12 题，分别重放选中 F26870（本地文件与远端清洁恢复副本逐字节一致）和 F38870（远端恢复副本），字段输出、EOS、工具结果及最终答案均与各自已保存逐题记录一致。见 `replay_verification.json`；这是同机重复性测试，不是准确率或异机验证。

* 约定窗口结束前的 03:14–03:26 UTC，每两分钟复核两个 checkpoint 的模型与 optimizer SHA，并核对当前分支和远端 HEAD；各次检查无错误。心跳见 `integrity_watch.jsonl`；它不替代长期异机备份或持续监控。
