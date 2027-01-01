# F8270 持久化与恢复

研究性 20M Language Student F8270 模型与完整 AdamW optimizer 保存于私人 Git 当前分支资产 commit **`8b90d18af601de06dfde42bbb2b0ef843b57909b`**，不是 GitHub Release；主目录的资产路径为 skip-worktree，正文代码和清单在本分支。GitHub 对模型 76.73 MiB 超过建议 50 MiB 发出警告；optimizer 分四片（45,000,000 + 45,000,000 + 45,000,000 + 25,915,872 bytes）。

* 模型 80,453,870 bytes，SHA256 `1216546277b7b65364ef042eff5ad7d8048602d657f9314ef3cba81d9469e399`。
* 完整 optimizer 160,915,872 bytes，重组 SHA256 `b8ca6c2e11816a502596ad505fc0ef03ede6158ecc453ccf7286e7341cdf9245`。
* 新目录 `/dev/shm/eea_v25_clean_recovered` 经 GitHub API 从该远端 commit 重新下载五个 blob；每个均首次通过大小、SHA-256 和 Git blob SHA-1，optimizer 重组 SHA 正确。随后模型 strict-load，20,108,160 参数且权重有限；56 个 AdamW state 的 step 都为 8270、state tensor 有限，冻结 tokenizer SHA 正确。英文/中文各执行两次确定性推理，分别生成 7/8 个 token。推理能执行不代表内容正确。
* 恢复是在**同一台机器**的新目录，并非异机验证。`/run` 和 `/dev/shm` 均是临时存储，不可替代远端。为留出恢复空间，仅删除已推送且远端提交已核对的本次临时打包 clone；未删除原始训练产物、恢复副本或历史唯一模型。通过 `recover_artifacts.py` 和 `artifact_manifest.json` 可再次下载与核验，不需在命令行输入密钥。

文本、数据和结果另外在 `/run/eea_v25/clean_text` 从远端 commit `13aa3466da995b4eec1dbf472b264933aa5a503c` 稀疏干净检出；清单中 **42 个文件 SHA256 全通过**，六项测试全部通过。测试复用同机原仓库的冻结模型环境和架构依赖，并不是自包含异机重建；检出显式排除了大模型二进制，模型和 optimizer 的干净下载验证如上所述。之后追加本条说明会产生新的文档提交，不改变已验证的训练、测试和模型资产。
