# 持久化与同机干净恢复

数据、代码与评估固定在本私人仓库当前分支，训练权重及完整 optimizer 在私人远端 commit `d14d5adfbe7a095dd10ebb9067dcab354bd36c59` 中保存（5 个 Git blob，优化器按 45,000,000 字节分 4 段），不是 GitHub Release。仓库被 `gh repo view` 实测为 private，推送成功；存在 GitHub 对 76.73 MiB 模型文件超过 50 MiB 推荐值的警告。

从该远端 commit 经 GitHub Contents API，写入新目录 `/run/eea_v23/clean_recovered2`，逐 blob 核验字节数、Git blob SHA-1 与 SHA-256，重组优化器并核验完整 SHA。模型 strict-load 成功，参数数目 20,108,160，权重与优化器均有限，56 个 optimizer 状态 step 均为 1125；使用既有固定 tokenizer 对英中各做两次确定性推理，均生成 8 tokens。结果是格式与可加载性验证，**不是质量评估或性能保证**。

首次尝试的模型下载中途 HTTP/2 `INTERNAL_ERROR`，失败且只留下部分文件；改用 HTTP/1 并从远端重新下载，全部 5 个 blob 首次尝试通过。`recover_artifacts.py` 对每个单独 blob 校验失败最多重试三次，并在重试前截断该段以防拼接损坏。没有删除历史资产；打包用临时 clone 在确认推送后被移除，原始模型和完整 optimizer 仍在当前临时目录。`/run` 仅为临时内存盘，最终能否长期保留取决于私人 Git 远端；**没有在另一台机器做恢复，也不宣称异机验证通过**。

文本资产曾从私人远端 `7e29b8700955f66b07bc43310c63fe6210e51565` 全新稀疏 clone（排除大模型文件），逐文件 SHA-256 全部通过；后续补充的事后重合检查为单独提交，需按新版本清单再核验。
