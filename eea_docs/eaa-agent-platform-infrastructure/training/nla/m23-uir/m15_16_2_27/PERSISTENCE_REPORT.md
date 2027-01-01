# F8870 模型与优化器的持久化

F8870 模型与完整 AdamW optimizer 存于私人 Git 当前分支资源提交 **`84917bc175fd731536c7ad498661bc20680f7e85`**，为实验版本，不推广；不是 GitHub Release。GitHub 对 76.73 MiB 模型发出超过建议 50 MiB 的提示。原始模型和 optimizer 未覆盖。

* 模型：80,453,550 bytes，SHA256 `077a21707502b421950678e2a37de6a1531c82df23582e3eac5e4fbfd0d81dce`。
* 完整 optimizer：160,915,872 bytes，重组 SHA256 `d937be8e8aceefcb4dbb3ba0d494b23e2ac0f3bf742253cf1b32ae217d664784`，四个块尺寸在 `artifact_manifest.json`。
* 从该远端 commit 下载到新目录 `/dev/shm/eea_v27_clean_recovered`，五个 blob **均首次**通过字节数、SHA256、Git blob SHA1；完整优化器重组 SHA 通过。模型 strict-load 和权重有限性通过，唯一参数 20,108,160；56 个 optimizer state step 均为 **8870**、状态张量有限，原词表 SHA 正确。英文和中文各执行两次确定性推理，分别生成 8 和 3 token；能够运行不等于回答正确。
* 同一台机器新目录，不是异机验证。临时打包 clone 已在远端 commit 确认后删除；`/dev/shm` 为临时文件系统不能替代远端。第一次准备打包时脚本读取了错误元数据字段 `global_step`、抛 KeyError，尚未写资产；修为本次的 `step` 后提交并成功保存。详见 `stage_artifacts.py`、`recover_artifacts.py`。

文本、配置和结果从远端提交 `bfa1d3d421536b23e394738830e3510ebd234a72` 新建稀疏 clone 到 `/run/eea_v25/clean_v27`，20 个清单文件 SHA256 全通过。初次运行合同测试因稀疏检出漏掉此前跟进题目录而 FileNotFoundError；补全该依赖后 3 项测试全部通过。Python 模型环境和部分架构模块仍复用同机原目录，不是自包含异机验证。后续再添加诊断与此记录会生成新的文档提交。

为释放打包空间，另删除了已核实工作树干净、各自历史 commit 为远端祖先的 v19、v21 文本 clean 临时 clone；其源文件/模型和远端未删。任何新目录均不是历史资产的唯一副本。

包括事后反馈和过拟合诊断在内的最终文本版本，另从远端 commit `f46126a63ef49204701d41f315591b6763d53c48` 更新同一干净稀疏 clone，24 个文件 SHA256、3 项合同测试通过；模型 blobs 未检出，依赖仍复用同机环境。该说明作为后续文档提交，不改变训练/评测/权重。
