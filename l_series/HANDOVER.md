# L 系列预训练交接文档（2027-01-01）

本文档是当前唯一权威状态说明。任何新接手的人先读完第 0、5 节再动手。

- 仓库：`tryoooooofff/EEA-api`，分支 `arena/242d2736-eea-api`
- 关键提交：`4a3456b`（prep r6 硬门槛）、`ee32468`（训练脚本）、`523ff1f`（prep r5 日志/进度节流）
- Kaggle 账号：`tryoooooofff`

## 0. 一句话状态

中文语料已齐（主体 + 尾段共 9,900,645,329 token）；英文直读挂载的 FineWeb-Edu，不需要生成；**代码语料 1.8B 还没生成（0/1.8B）**，是下一步唯一的数据工作。训练脚本已备好，GPU 首腿未验证。

立刻要做的三件事（细节见第 5 节）：

1. 把 Version 2 输出里的中文尾段 `l-zh-ocsg-16/17` 抢救成新数据集 `l-series-zh-tail`（若还没保存）。
2. 用 prep r6 在交互会话生成代码 1.8B，存新数据集 `l-series-code-v1`。
3. 用训练脚本先 bench 20 分钟，再 formal 分腿训练，每腿存新 checkpoint 数据集。

## 1. 目标与模型

- 目标：约 200M 参数对话预训练模型，Kaggle 2×T4 + 4CPU，单会话约 12h，多会话分腿接力，累计约 30h。
- 数据预算 18B token：zh 9.9B（55%）+ en 6.3B（35%）+ code 1.8B（10%）。
- 模型 `L0.2B-v1`（`l_series/model.py`，202,215,936 参数）：vocab 50257（GPT-2）、26 层、d_model 768、12 Q 头 / 4 KV 头（GQA，head_dim 64）、SwiGLU ff=2048、RoPE、RMSNorm、QK-Norm、tied embeddings；每 4 层一个全局注意力层，其余窗口注意力（512）。
- 训练默认（`l_series/train.py`）：LR 3e-4、warmup 200、WSD（min_lr 3e-5）、AdamW wd 0.1（只衰减矩阵）、全局 batch 65,536 token/步（2 卡 × micro 4 × accum 4 × seq 2048）、fp16 autocast + GradScaler（T4）、梯度检查点默认开、RoPE/CE 走 fp32。
- 检查点：原子保存单个 `checkpoint_last.pt`（约 2.4GB，tmp + os.replace）到 `/kaggle/working/l02b-v1-run/`，每 15 分钟或 500 步一次，腿结束强制保存；恢复需模型 + AdamW + GradScaler + RNG，数据游标由 step 无状态推导（`data.py`）。日志 `train_log.jsonl` + 每 20 步/60 秒一行 stdout。

## 2. 数据资产总表

所有 chunk 都是 `uint16` 裸 `.bin`（每 token 2 字节）+ 同目录 `manifest.json` + `progress.json`。段目录名全局唯一，**永不重命名、永不重排**。

| 部分 | token 数 | 段 | 权威存放 | 状态 |
| --- | --- | --- | --- | --- |
| zh wiki（主体） | 2,763,467,514 | `l-zh-wiki-1..7` | notebook `pre-training-meterial-generation` output | 已耗尽（exhausted） |
| zh ocsg 1–15（主体） | 6,945,285,012 | `l-zh-ocsg-1..15` | 同上 | 未耗尽，未满额部分由尾段补 |
| **zh 主体小计** | **9,708,752,526** | 22 段 | 同上 | 已验证完好（manifest/progress/shards 齐全） |
| zh ocsg 尾段 16–17 | 191,892,803 | `l-zh-ocsg-16/17` | 超时运行 Version 2 的 Output（待抢救成 `l-series-zh-tail`） | 已生成，待保存 |
| **zh 合计** | **9,900,645,329** | 24 段 | 主体 + 尾段两个挂载 | **达标（≥9.9B）** |
| code | **0 / 1,800,000,000** | `l-code-*`（未生成） | 待生成存 `l-series-code-v1` | **未做** |
| en | 0 / 6,300,000,000（不生成） | 无 chunk | 直接读挂载集 `namanchanana/fineweb` 的 `.npy` | 训练直读 |

英文集细节（`namanchanana/fineweb`，标题 FineWeb-Edu | 9.95B GPT-2 Token Shards）：GPT-2 预分词 `.npy` uint16，总 9,953,989,344 token，99 train 分片 + 1 val 分片（自动排除），EOS=50256，约 19.9GB。训练只消费前段（30h 实际只碰前约 1–3B）。

代码源（已定）：`zavadskyy/lots-of-code`（CC BY-SA 4.0，41 语言纯文本拼接文件）。目标语言与文件：Python `python.txt`（0.911GB）、Java `java.txt`、JavaScript `js.txt`、C++ `cpp.txt`、Go `go.txt`、Rust `rust.txt`、C `c.txt`。语言配额（Python 600M / Java 300M / JS 500M / C++ 300M / Go 250M / Rust 150M / C 250M）是超额设定、总量 1.8B 封顶回填；每段 ≤500M token。代码段用 `--block-chars 8192` 按行累积成块再分词（GPT-2）。

历史包袱（不要再用）：原 `l-series-data-v1` 数据集已被删除且不可恢复，主体以 notebook output 为准；不要尝试恢复它，也不要对任何已有数据集点 New Version（见第 6 节铁律）。

## 3. 关键脚本地图

| 文件 | 作用 | 版本/注意 |
| --- | --- | --- |
| `l_series/kaggle_prep_only.py` | 生成语料（zh 续段 + code），整文件粘贴到 Kaggle cell 运行 | **现行 r6（`2027-01-01-r6`）**：/tmp 全新克隆、日志与进度写入节流 60s、磁盘护栏、copy-back 全有全无、**新增 `EXPECTED_MIN_ZH_TOKENS` 硬门槛**。粘贴时必须用仓库最新版全文（门槛在 cell 文本里，旧 r3 文本没有） |
| `l_series/kaggle_train_only.py` | 训练专用一键入口：自动发现挂载、按段号排序、bench/formal/resume | `2027-01-01-train-r1`。formal 显式 `--resume never` 防误续 |
| `l_series/prepare_data.py` | 单源分词写片（被 prep 子进程调用） | r5 起默认 `--log-every-seconds 60 --progress-every-seconds 60`；进度仍断点安全（中断强制写入，kill 最多丢一个间隔，重跑截断重写） |
| `l_series/train.py` | DDP 训练本体 | Kaggle 首腿（bench）未验证 GPU 路径 |
| `l_series/data.py` | 纯标准库 uint16 加载器（`.bin` + `.npy`、跨片拼接、周期 20 配比） | 已验证 |
| `l_series/kaggle_all_in_one.py` | 旧一键入口（含 prep/bench/formal/resume） | **不再推荐**：复用旧克隆兜底逻辑与 prep-only 不一致；新工作只用上面两个 only 脚本 |
| `l_series/README.md` | 企划背景文档 | 部分细节滞后于本文档，以本文档为准 |

版本判读：prep 启动横幅必须是 `prep-only 2027-01-01-r6`；训练启动横幅 `train-only 2027-01-01-train-r1`。

## 4. 事故复盘（2027-01-01，12 小时超时那轮）

发生了什么：

1. 一轮 Save & Run All 在独立干净 session 里跑了 43213.2 秒（12h00m13s）被 Kaggle 超时强杀（exit 137）。脚本本体其实在 41045.6 秒（11h24m）正常收尾（600 分钟会话预算到点停段），随后 Kaggle 转换 notebook HTML 花掉剩余 36 分钟撞上 12h 上限。
2. 那一轮所在 session 没有扫到中文主体 notebook 的 manifest（主体 input 未挂上/未被该 session 看到），prep 按既定优先级从 `l-zh-wiki-1` 开始重生成 wiki，完全没有中途拦截。
3. 重生成的 9 段 wiki 是**按行分词**的劣质副本（`docs_seen_total=1,356,110,010` 行、tokens 3,671,210,198、每行一个 EOS），与主体的文章级分词（docs_seen 4,676,244 篇）不一致，**作废，不要用于训练**。
4. 同一轮 working 里恰好保住了尾段 `l-zh-ocsg-16/17`（191,892,803 token），输出总计 7.73GB = 重生成 wiki 约 7.34GB + 尾段约 0.38GB。
5. 代码 0 token：wiki 优先级吃光了全部预算，代码段一次都没轮到。

根因：prep 规划逻辑“wiki 未耗尽就先做 wiki”在主体缺失时静默重做，且没有启动期总量门槛；叠加当时还是 r3（每 2000 条打印一行 + 每 2000 条 fsync 写 progress，跳过 6.7 亿条要花几十分钟）。

已修复/已落实：

- r5（`523ff1f`）：分词日志与 `progress.json` 写入都节流到 60 秒，跳过阶段不再被写盘拖死。
- r6（`4a3456b`）：`EXPECTED_MIN_ZH_TOKENS=9_708_752_526` 硬门槛，启动扫描中文总量不足直接报错退出并提示挂载主体（除非明确改 0 从零重生成）。
- 流程教训（第 6 节）：长任务用交互单 cell + 启动日志验收，不再用 Save & Run All 裸跑；脚本预算留足余量，别让转换阶段吃满 12h。

## 5. 立即执行清单（按顺序做）

### 5.1 抢救尾段成新数据集（若还没保存）

在任意 CPU notebook（Internet 开启）跑：

```python
import kagglehub, shutil
from pathlib import Path

# OWNER/SLUG 换成超时那轮 Version 页面 URL 里的 owner/notebook-slug
out = Path(kagglehub.notebook_output_download("OWNER/SLUG/versions/2"))
for name in ["l-zh-ocsg-16", "l-zh-ocsg-17"]:
    shutil.copytree(out / name, Path("/kaggle/working") / name)
print(sorted(p.name for p in Path("/kaggle/working").iterdir()))
```

确认 working 里**只有**这两个目录（不要拷 wiki1–9），然后 Save Version 创建**新数据集** `l-series-zh-tail`（私有）。若 `kagglehub` 下载取消版失败，改走 Version 页面 Output 标签的下载/Create Dataset。

### 5.2 生成代码 1.8B（下一步）

1. 新建 CPU notebook，Internet=On。Input 挂三样：主体 notebook（`pre-training-meterial-generation`）、新数据集 `l-series-zh-tail`、数据集 `zavadskyy/lots-of-code`。
2. 粘贴仓库最新 `l_series/kaggle_prep_only.py` 全文（横幅必须 `2027-01-01-r6`）。把 `SESSION_BUDGET_MINUTES` 改为 **480**（更稳妥地在段边界停下并留保存时间）。
3. 运行单 cell 后**立刻核对开头日志**：
   - `cumulative: zh=9,900,645,329/...`（挂了尾段）或至少 `9,708,752,526`（只挂主体）；
   - 第一段任务是 `code:Python`（或 ocsg 尾段，若尾段没挂上）；
   - 绝不能出现新的 `l-zh-wiki` 段。若 zh 不达标，r6 门槛会直接报错退出——按提示补挂主体，不要改门槛为 0 硬跑。
4. 跑完看 `final cumulative state`：`code=1,800,000,000` 左右。working 里只应有本轮新生成的 `l-code-*` 段（copy-back 在总量超限时全有全无跳过属正常，日志会有 WARNING说明改存新数据集）。
5. Save Version 创建**新数据集** `l-series-code-v1`。不要存成已有数据集的新版本。

预计耗时：分词本身快，主要成本在每段对本地大文件重扫跳过已消费行（r6 已去掉每 2000 条 fsync）。仍可能需要 1–2 个会话；每会话结束都在段边界保存，下一会话挂上新数据集重跑同一脚本自动续段。

### 5.3 训练（代码数据集就绪后）

1. 新建 **GPU T4×2** notebook，Internet=On。Input 挂：主体 notebook、`l-series-zh-tail`、`l-series-code-v1`、`namanchanana/fineweb`。四样齐全、不要多挂、不要少挂（resume 时挂载集合和顺序必须一致，脚本按组+段号排序所以换挂载路径不会漂，但集合不能变）。
2. 粘贴仓库最新 `l_series/kaggle_train_only.py` 全文。保持默认 `MODE="bench"` 运行 20 分钟，检查前 100 步：`tok/s`、显存峰值、grad_norm 是否平稳、loss 是否下降。若 tok/s 明显偏低，把 `SDPA_BACKEND` 从 `"auto"` 改 `"efficient"` 再 bench 对比（T4 无 FlashAttention）。
3. bench 没问题后，同一会话改 `MODE="formal"` 跑正式腿。`TRAIN_MAX_MINUTES` 默认 600，开始前先扣掉本会话已耗时间（挂载/下载也算在 12h 里），目标是脚本收尾 + 存版本预留至少 30–45 分钟。
4. 一腿结束，Save Version 创建**新数据集**（如 `l02b-v1-ckpt-leg1`，内含 `l02b-v1-run/checkpoint_last.pt` + `train_log.jsonl`），不要存成语料数据集的新版本。同会话若 bench 过，保存正式腿前先删 working 里的 `l02b-v1-bench` 目录免得混入。
5. 后续每腿：新 GPU 会话挂同一批语料 + FineWeb + 上一腿 ckpt 数据集，`MODE="resume"`，其余配置不动。脚本按 checkpoint 保存的 step 选最新候选。batch 几何（micro 4 / accum 4 / seq 2048）、配比、pattern 中途不要改；若改，resume 时会出现 WARNING 且数据窗口会漂移。

30h 预期（待首腿实测）：2×T4 约 10k–30k tok/s，30h 约 1.08B–3.24B token。18B 是语料天花板，不是 30h 能吃完的量；按 Chinchilla 非嵌入参数量级，约 3.3B token 已是合理量级。

## 6. Kaggle 铁律（血的教训，勿重犯）

1. **增量只能 New Dataset，严禁对已有数据集 New Version。** Kaggle 新版本只含当次 `/kaggle/working` 快照，挂载的旧文件不会自动合并；点错一次不可回退、不可删单个版本（最新版尤其删不掉）。被删数据集没有自助恢复路径。
2. **Save & Run All ≠ 交互运行。** Save & Run All 是独立干净 session 从头跑完整本 notebook 并生成新版本：编辑页的单 cell 停止/重跑管不到它，取消会丢掉 working 里未保存的全部进度；日志刷屏不影响后台执行，关标签页也能跑完。长任务优先**交互单 cell**（可看日志、可在段边界停、working 可续），跑稳后要无人值守才考虑 Save & Run All。
3. **启动先验收再放手。** prep 看横幅版本 + cumulative 总量 + 第一段任务；训练看 GPU 数量 + 数据总量 + 前 100 步。数字不对立刻停，不要等几小时后才发现跑错方向（12h 事故的直接教训）。
4. **保留转换余量。** 脚本正常结束 ≠ 版本一定成功；Kaggle 后续还要转换/打包 notebook HTML，输出越大越慢。12h 会话里脚本预算按 480–600 分钟封顶并预留尾巴。
5. **工作区只有 Save Version 后才持久。** 会话结束/超时未保存 = working 全丢（事故轮的尾段是靠页面 Output 抢救的，不要赌第二次）。
6. **凭据不要进代码/日志。** 需要 token 时走 Kaggle Secrets 环境变量；贴日志前删掉 env 字典。

## 7. 数据顺序与续训不变量

- 训练 `data.py` 按命令行 `--zh-dir/--code-dir` 顺序拼接，**目录内**按文件名排序。`kaggle_train_only.py` 的排序规则：zh 先 wiki 段（按段号）、再 ocsg 段（按段号）；code 先语言固定序（Python/Java/JavaScript/C++/Go/Rust/C）、再段号；英文优先已制备 en chunk，否则直读 FineWeb 目录。
- 同名段多挂载并存时按段名去重计一次。**因此千万不要把事故轮 Version 2 的 output（内含劣质 wiki1–9）当训练/生成输入挂载**，同名 wiki 会与主体副本冲突。
- resume 只认 step 推导游标：只要段集合与相对顺序不变、batch 几何不变、seq_len/配比/pattern 不变，换挂载路径不影响。新增段只能段号更大、追加在同组末尾；中间插入、删除、重排都会让历史 token 偏移，脚本会打 WARNING——出现即停，不要硬续。
- prep 的 copy-back 逻辑：上一会话段拷回 working 累积保存；总量放不下时全有全无跳过并打 WARNING，此时本轮输出必须存新数据集，resume 游标仍读挂载 manifest，不丢进度。

## 8. 未验证项与待决策

1. **GPU 路径首腿验证（最优先）**：T4 SDPA 后端实际选择、fp16+GradScaler 长训稳定性、NCCL 双卡、真实 tok/s 与显存、grad_norm 走势。入口就是训练脚本 bench 模式，前 100 步判定。
2. **代码生成端到端首跑**：`l-code-*` 在 Kaggle 上还没有成功生成过一段（事故轮全耗在 wiki 上）。下一轮按 5.2 执行时盯第一段 code 的速率与 manifest。
3. **词表决策（正式长训前必须定）**：现行 corpus 统一 GPT-2（`tok/han` 实测 2.523），中文成本约专用 SPM（1.115）的 2.26 倍。若决定切 48k–64k 中英代码混合 BPE，三路要全部重分词（英文需从 HF FineWeb-Edu 原文重分词），已生成数据作废——必须在第一份正式 checkpoint 成为沉没成本之前决定。先跑通管线验证则用现行 GPT-2 数据。
4. `l_series/kaggle_all_in_one.py` 的旧克隆兜底未与 prep-only 对齐，README 相关段落略滞后；新工作只用 prep-only / train-only 两个脚本，不要回退到 all-in-one。
5. 训练输出当前只有覆盖式 `checkpoint_last.pt`（无 milestone 默认）；如需中间里程碑，用 `--milestone-every-steps`（脚本已支持硬链接保留）。

## 9. 故障速查

| 现象 | 判读与处理 |
| --- | --- |
| prep 启动后第一段是 wiki | 主体没挂上。r6 应已在门槛处退出；若门槛被改 0，立刻停，补挂主体 notebook 后重跑 |
| `zh main body not found ... < expected` | 预期行为：补挂 `pre-training-meterial-generation` output（和 tail 数据集），不要改门槛 |
| 日志每 2000 条一行、页面卡死 | 跑的是旧 r3 文本；在交互会话停 cell 后重跑同一格会全新克隆到节流版分词器（或直接粘贴 r6 全文） |
| copy-back WARNING 整批跳过 | 正常收尾：旧段留在挂载里、游标读 manifest、新段存新数据集 |
| `session budget ... reached` | 到点停在段边界，正常；Save Version 存新数据集，下一会话重跑同脚本续段 |
| 段停滞 10 分钟无输出被杀（rc=124） | HF 下载卡死看门狗触发；Save 保存该段 progress 后重跑同脚本续段 |
| 训练 step 0 卡死、GPU 0% | NCCL P2P 拓扑问题；train-only 已默认带 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`，检查是否被环境改掉 |
| resume 时stream totals WARNING | 挂载集合变了；核对四样挂载是否齐、是否多挂了事故轮 output 或 bench 目录 |

## 附：数字速查

- zh 主体 9,708,752,526（wiki 2,763,467,514 + ocsg 6,945,285,012）；尾段 191,892,803；zh 合计 9,900,645,329。
- code 目标 1,800,000,000（Python 600M / Java 300M / JS 500M / C++ 300M / Go 250M / Rust 150M / C 250M 上限回填）。
- en 目标 6,300,000,000，直读 `namanchanana/fineweb`（总量 9,953,989,344，含 val 100M 自动排除）。
- 模型参数 202,215,936；tokens/step 65,536；checkpoint 约 2.4GB；Kaggle working 上限约 20GB（18B 全量约 36GB，必须分数据集存）。
- 挂载速记：`kagglehub.notebook_output_download("tryoooooofff/pre-training-meterial-generation")`；指定版本加 `/versions/N` 后缀（如 `.../versions/2`）。
