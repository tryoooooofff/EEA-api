# F1080 资产持久化与恢复

- 实验权重和恢复所需 AdamW 状态已存于授权私人 Git 当前分支，资产提交 `8c8f34148aaff21b0cbbf06bd33f1d459e495939`。模型为 80,453,486 字节；优化器按顺序 4 段（45,000,000、45,000,000、45,000,000、25,915,872 字节），组合 160,915,872 字节。逐段 SHA-256 和 Git blob、组装 SHA、原 checkpoint、训练数据源见 `artifact_manifest.json`。未经证实的原始中文候选没有被纳入。
- 在**同一设备的全新目录**从远端重新下载，五份资产逐一核对大小、Git blob 与 SHA-256；optimizer 流式组装 SHA-256 `8266d3c2c68253e9be536614384a8c840d7c963ffd0b2391723eddb5088a74ea`。模型严格加载，20,108,160 参数有限；optimizer 56 个状态均有限且 step 1080，冻结 tokenizer SHA 匹配，中英 CPU 确定性推理可执行。推理可执行不代表回答质量合格；此模型已暴露严重答非所问，不得部署推广。
- 当前根分区仅余几十 MiB，本地工作树的 5 个大资产以 Git `skip-worktree` 标记为**远程保留、未在根分区展开**；不要在空间不足时取消标记或强制 checkout。原模型、已有历史数据和旧恢复副本未被删除；仅清除了本轮用于打包且已成功推送的临时重复 Git 对象克隆。两份本轮临时模型/优化器位于内存盘，不是持久保存依据。私人 Git 是授权永久存储，本轮未创建 GitHub Release。
- 恢复不依赖此机器的 `/dev/shm` 原始文件：准备至少 242 MB 空间及已认证的 `gh`，从私人 Git 取回本目录的 `artifact_manifest.json`、`recover_artifacts.py`、历史冻结架构 `m15_16_2_12/scripts/nla_foundation_model.py` 和 tokenizer，再执行：

```sh
PYTHONPATH=/path/to/torch-and-sentencepiece python3 recover_artifacts.py \
  --manifest artifact_manifest.json --commit 8c8f34148aaff21b0cbbf06bd33f1d459e495939 \
  --outdir /new/empty/recovery/path --verify-load \
  --architecture /path/to/nla_foundation_model.py \
  --tokenizer /path/to/nla_bilingual_spm32k.model
```

输出目录必须不存在；代码按分段流式校验，重新组装，验证模型及 optimizer。失败保留未完成目录供检查，不要把它当恢复通过。本次不涉及 sealed 密钥及其备份，亦非第二设备恢复。
