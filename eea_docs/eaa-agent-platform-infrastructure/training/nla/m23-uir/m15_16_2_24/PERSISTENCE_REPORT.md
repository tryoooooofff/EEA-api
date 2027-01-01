# F1205 持久化与恢复

当前仓库经 `gh repo view` 确认为 private；研究性 F1205 模型与完整优化器分四段已推送当前私人分支，资源 commit 为 `3c438120a985d88f1e43dd4e2e5179b4439f5fec`。该保存不是 GitHub Release，GitHub 对 76.73 MiB 模型文件给出超过推荐 50 MiB 的警告。所有前代 checkpoint 原件与私人远端保留。

从该远端 commit 经 GitHub API 下载到新目录 `/run/eea_v24/clean_recovered`：5 个 blob 均首次下载通过大小、SHA-256 和 Git blob SHA-1 校验；重组优化器完整 SHA-256 与 manifest 一致。模型 strict-load、20,108,160 参数及权重有限性检查通过；56 个 optimizer 状态均为 step 1205，状态张量有限。用冻结 tokenizer 对英文和中文输入各做两次确定性推理，均生成 8 tokens；这是文件可加载和推理可执行的验证，不代表回答质量。

恢复发生在同一台机器，**不声称异机恢复通过**；`/run` 是临时文件系统。为释放有限的临时空间，已推送并核实远端指向正确 commit 后移除打包用一次性 clone，保留原训练产物、干净恢复副本及远端；未删除历史唯一模型。数据、计划和结果提交在本私人分支，清单参见 `SHA256SUMS`。
