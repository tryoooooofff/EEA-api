# M15.16.2.16 — 最终报告

**最终状态：PARTIALLY READY — QUALITY OR INDEPENDENCE GAPS**  
仓库检查状态：PARTIAL（不改变上述唯一任务状态）。仅 CPU；未训练、量化、转换或覆盖任何 checkpoint、架构和 tokenizer。没有运行新 sealed，也没有用它选模型。

## 实际交付与差距

| 项目 | 目标 | 实际与限制 |
|---|---:|---|
| 开放 dev | 240 | 48：32 通用、16 数学；中英各 24 |
| 私有 sealed 候选 | 240 | 48：32 通用、16 数学；中英各 24；**同一 agent 编写并看过，非独立盲集** |
| 新指令语料 | 3,000–6,000 | 52 条 agent 审核候选（40 agent 自写、12 既有 GSM8K 人类来源），非独立人审；705 条翻译隔离 |
| 先前机械数据 | 23,016 条全审 | 每条有处置；40 条样例 ACCEPT、56 REJECT、22,920 QUARANTINE，均未自动进入新语料 |
| 冻结模型诊断 | 仅 dev | original / adapted / A / B / F 已在开放 dev 上运行；见结果 JSON；general 精确匹配 0 不能直接等同人工评分 |

这不是准备就绪的盲测或训练集。单一作者、样本规模、真实人类自然对话、独立审核、粗糙的结构判定、未知预训练污染均为重大缺口；数量目标不是质量替代品。

## 开放 dev 诊断

16 数学题 exact：original 0、adapted 0、A 1、B 0、F 0；32 通用题自动精确匹配全部 0，均标 unresolved，不自动判成语义错误。Agent 抽看 16 个中英通用题的五模型输出，未发现可接受答案，**不是全部通用题的人类判分**。类别样本极小，不作选择和统计结论。结果仅用于开发诊断，不能视为盲评；模型生成、脚本和分组详见 `M15_16_2_16_DEV_RESULTS.json`、`dev_predictions.jsonl`。模型见 `artifact_manifest.json`，区分 95M general / 95M arithmetic / 20M arithmetic Student / 20M language Student；此处只评估后者原版、适配版和 A/B/F 历史版本。

## 封存与恢复

新 sealed 的问题、答案、评分映射及创建器在受限目录；AES-256-GCM 密文和旧已曝光 sealed 的独立密文可放在**私人仓库**，密钥分别在本机 `.local/m15_16_2_16/keys/`（0700/0600），不得提交。私有明文 SHA 清单位于 `.local/m15_16_2_16/private/M15_16_2_16_PRIVATE_SHA256SUMS`。本机认证解密、内部文件哈希和篡改拒绝测试通过。密钥仅在本机且该目录不进入快照，**异机永久密钥保存和恢复未建立**；远端密文不等于可永久解密。远程恢复证据见 `CLEAN_RECOVERY_REPORT.md`；未经该报告确认不声称远端成功。

## 污染、许可及检查

可访问历史 43 文件、128,812 个可识别问题以及四个原始源 127,376 个问题无 exact/字符 5-gram Jaccard ≥0.8 命中；不是对所有历史上下文、所有模型预训练数据或语义改写的证明。原 1.054B 预训练 shard 不可取得。结构 OOD 的粗 AST 对扫描来源为零共享，但其他数学有共享，不能声称依赖图独立。32 个数学答案的给定公式以独立 SymPy 有理数复算，公式是否忠实题意仍需独立人核。许可、下游权利及排除项见 source register 和 quality report。

## 下一行动

**补充并独立人工审核自然中英数据与独立 benchmark，再重新审计和安全保存密钥。** 在条件满足、获得明确新授权以前不启动 SFT。详见 `SFT_READINESS_PROPOSAL.md`。
