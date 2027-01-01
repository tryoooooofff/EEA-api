# EEA 内的语言模型体验（实验性）

EEA Studio 的「语言模型体验」现在默认加载 v33 研究候选 **D44465**（step 44465；20,108,160 参数）。此前的 F28570 仍可显式切回；没有覆盖或删除原检查点。浏览器仍通过同源 `/api/nla/f28570` 访问，路径保留以兼容旧页面；Python 后台仅作内部 API，默认只监听本机。不要把该后台直接暴露到公网，也不要提交敏感信息。

**能力限制：**D44465 在小型合成最终集上，结构化简单题生成的算式结果代理匹配 8/12、干扰数字及两步题 2/8；直接算术 0/20，对话也不可靠。完整报告见 `../m15_16_2_33/RESULTS.md`。这些不是独立人审或真实用户分布的准确率。模型生成的 Known/Goal/Plan 是文字输出而非可靠内部推理；计算器只计算生成的表达式，不能纠正错误列式。数学模式对 D 的中文输入使用与本轮评估相同的中文对话模板与英文结构提示；英文使用英文模板。F28570 回退时沿用原来的英文数学模板。自由对话不调用计算器。

## 恢复和启动

权重已归档在当前私有分支，但 `/dev/shm` 是临时内存盘，环境重启后可能消失。仓库根目录运行（需已经配置的 `gh` 身份和 Python CPU 的 PyTorch/SentencePiece；不在聊天或命令中输入凭据）：

```sh
# 如模型已存在并匹配哈希，这一步只验证；不会覆盖已有的不同文件。
python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_31_web/fetch_checkpoint.py --checkpoint D

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/user/EEA/.local/nla-cpu \
  python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_31_web/server.py --host 127.0.0.1 --port 8765
```

另在 `eaa-agent-platform-infrastructure` 中运行 `npm run dev`，打开 EEA Studio 里的「语言模型体验」。默认路径 `/dev/shm/eea_v33_D_model.pt`，默认哈希 `004ff62df809dd0ee2ac185119978ab0dd9c3e35c88b43af97b51a342cef7007`。启动时检查模型 SHA-256、tokenizer 哈希、严格加载和参数数量；检查失败则拒绝启动，不会回退到其他权重或模拟答案。`--model PATH` 或 `EEA_MODEL_PATH` 可指定相同哈希的其他位置。

### 回退原模型

先停止当前 Python 后台，再恢复并启动原模型：

```sh
python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_31_web/fetch_checkpoint.py --checkpoint F28570
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/user/EEA/.local/nla-cpu \
  python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_31_web/server.py --checkpoint F28570 --host 127.0.0.1 --port 8765
```

也可以设置 `EEA_CHECKPOINT=F28570`；对应默认路径 `/dev/shm/eea_v31/candidate/model.pt`、SHA-256 `5b18494dcca87c3ee40cb7057f1caf67fb50f60ac3b010183d4d1b58eb370a7d`。健康接口返回真实 checkpoint 的模型名、步数和哈希，前端只接受这两个明确固定的身份，防止旧模型被误显示成 D。恢复工具只下载模型用于推理；若要继续训练，使用 `../m15_16_2_27/recover_artifacts.py` 和 `../m15_16_2_33/D_artifact_manifest.json` 从提交 `7041a053524aaad51972e4ee864c8ae90585e77f` 恢复完整模型及优化器，先确认存储空间足够。

## 测试

```sh
PYTHONPATH=/home/user/EEA/.local/nla-cpu python3 -m unittest discover \
  -s eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_31_web -p 'test_*.py' -v
cd eaa-agent-platform-infrastructure && npm run typecheck
```

该预览为单用户 CPU 研究服务，没有身份认证或聊天持久化；最多同时处理一个推理请求，输入最多 800 字符。模型答案与计算器结果分别返回，算式无效时不伪造结果。
