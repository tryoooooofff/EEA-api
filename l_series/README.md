# L 系列 v1 — L0.2B language（Step-1 初始预训练）

> 状态：训练脚本与数据制备脚本已完成并通过本地冒烟测试；数据本身尚未制备，模型尚未开始训练。
> 本目录只做训练，不改动现网服务 `app.py`（其模型目录目前仍是 95M-v2 / 30M-Flash）。L0.2B 训完并导出 ONNX 后，再另行接入 `app.py`。

## 1. 企划目标

- 训练一个 **~200M 参数的纯语言模型**（代号 L0.2B-v1），定位是**对话底座**，不做数学专用模型路线（不做计算器校验、不做工具调用），数学题能力不作为目标。
- 代码数据占 10% 不是为了做编程模型，而是保留通用文本里代码的自然分布，让后续对话 SFT 时谈及代码/技术内容不至于明显失真。
- Step-1 只做预训练。后续阶段（不在本目录范围）：Step-2 对话 SFT → 再评测。
- 语料按 token 计总预算 **18B**：中文 55%（9.9B）、英文 35%（6.3B）、代码 10%（1.8B）。
- 在 Kaggle **2×T4 + 4 CPU** 上累计跑满约 **30 小时**（Kaggle 单会话上限 12h，因此是多个训练“腿”接力，每腿结束保存 `.pt` 检查点，下一会话 `--resume` 续训）。30 小时能吃多少 token 取决于实测吞吐（见第 6 节预估）。

## 2. 模型结构（202.2M）

沿用 `m01_pilot/model.py` 的家族风格（pre-norm、RoPE、RMSNorm、QK-Norm、GQA、SwiGLU、权重绑定），参数与源码见 `model.py`：

| 项 | 配置 |
|---|---|
| 层数 / 隐藏维 | 26 层 / 768 |
| 注意力头 | 12 Q 头 × 64 维，4 KV 头（GQA，组大小 3） |
| FFN | SwiGLU，ff_dim 2048 |
| 词表 | 50257（GPT-2 BPE，input/output 绑定） |
| 训练序列长 | 2048 |
| 参数量 | **202,215,936**（≈0.202B）：embedding 绑定 38.60M + 26 个 block 163.62M + 尾 norm |

### 注意力交错：3:1（滑动窗口 : 全局）

- 每第 4 层（1 起编号 4、8、12、16、20、24，共 6 层）使用**全局因果注意力**；
- 其余 20 层使用**窗口 512 的滑动窗口因果注意力**（查询位置 `t` 只能看 `(t-512, t]`）。
- 实现是按查询分块（每块 ≤512）调用 SDPA，Key 跨度至多 `window + chunk`，避免物化 `[T,T]` 注意力矩阵；`T ≤ window` 时直接走普通因果路径（数学等价）。`l_series/test_smoke.py` 用全滑动窗口的 tiny 模型验证过局部性（改动第 0 个 token 不影响第 15 位 logits，但影响第 2 位）。
- 注意 step-1 只训练到 2048 上下文：全局层把位置粘合到 2048，长上下文扩展留给后续阶段。

### 分词器：为什么 v1 用 GPT-2 BPE

英文语料是 Kaggle 上已制备好的 **FineWeb-Edu 9.95B token shards（GPT-2 分词、uint16）**，直接挂载即可训练（省掉 6.3B 英文 token 的重分词时间）。代价是全模型必须用同一套 GPT-2 词表，中文会走 byte-level BPE（常见汉字多为单 token、生僻字拆字节），中文效率与质量不如专用中文分词器——这是 v1 用“复用现成 shards”换来的明确取舍；v2 若重训分词器（32k–48k 中英代码混合 BPE），三路语料都需重分词，成本另算。

**开训前决策门（GPU 首腿前）**：用 `measure_tokenizer.py` 在真实语料样本上先量后定（本地参照值：仓库现有的 `spm.model` 32k 在中文样本上是 0.70 tok/字、英文 4.79 bytes/tok、代码 1.81 bytes/tok——中文已是专业分词器水平，但代码偏弱，且 `prepare_data.py` 目前只支持 tokenizers 格式、SPM 仅作测量参照）：

```bash
python l_series/measure_tokenizer.py --tokenizer-json gpt2 --spm-model spm.model \
  --sample zh=/tmp/toksamples/zh.txt --sample en=/tmp/toksamples/en.txt --sample code=/tmp/toksamples/code.txt
```

若实测 GPT-2 在中文上 `tok/han` 明显偏高（经验门槛 >1.6）且计划不止 30h 而要长期接力训练，**在第一条 GPU 腿之前**就切到 48k–64k 中英代码混合 BPE（三路统一重分词；英文改从 HF `HuggingFaceFW/fineweb-edu` 的 `sample-10BT` 配置流式重分词，`prepare_data.py --stream en` 已支持任意 tokenizers 词表）——GPU 时间远比 CPU 分词时间贵，词表切换要在还没有任何已训检查点时做。若只是先跑通管线验证 loss，GPT-2 词表照样成立。（注：2027-01 在 Kaggle 用真实维基样本实测，GPT-2 `tok/han=2.523`、`tok/char=1.662`，仓库 SPM 同样本 `tok/han=1.115`、`tok/char=0.735`，GPT-2 多用约 2.26 倍 token——门槛实测触发。确定长期接力训练时应在首条 GPU 腿前切 48k–64k 混合词表；仅先生成 GPT-2 版数据集跑通管线时用 `FORCE_GPT2=True`。）

## 3. 语料配比与来源（18B 预算）

| 流 | 占比 | 目标 token | 来源 | 制备方式 |
|---|---|---|---|---|
| 中文 zh | 55% | 9.9B | ① Plaintext Wikipedia (Chinese)（Kaggle `ffatty/plaintext-wikipedia-full-chinese`，未压缩 `.txt` 分片）② `opencsg/chinese-fineweb-edu`（HF 流式） | ① 先全量，预计只能提供其中一部分（实际数以 `manifest.json` 为准）；② 用流式读取补足到 9.9B |
| 英文 en | 35% | 6.3B | FineWeb-Edu 9.95B GPT-2 shards（Kaggle `namanchanana/fineweb`） | 预分词 `.npy`（uint16）分片直接挂载、不重分词，`data.py` 加载器已透明支持 `.npy`（99 train + 1 val）；训练按顺序只消费前 6.3B（30h 实际只碰前段），`val` 分片自动排除 |
| 代码 code | 10% | 1.8B | **Kaggle `zavadskyy/lots-of-code`**（挂载本地 `.txt`，每语言一文件：python/java/js/cpp/go/rust/c） | 本地按语言文件分词（`--block-chars 8192` 按行累积成块）写出 uint16 shards。原计划的 `HuggingFaceTB/stack-edu` 经实测只有 blob_id 元数据、正文在 Software Heritage S3（需额外协议），无法直接流式取数，已弃用 |

备选与核实说明：

- Dolma3 的准确 HF ID 是 `allenai/dolma3_mix-150B-1025`，代码部分（Stack-Edu rebalanced）混在 150B 总池里，按 source 过滤成本高（要扫大量网页文本行才命中代码行），且该数据集有已知 schema/length 怪问题，故不作为默认源。确需用 Dolma 时，可把它当普通 HF 流源跑 `prepare_data.py` 并另行过滤。`HuggingFaceTB/stack-edu` 本体只有 blob_id 元数据、正文须从 Software Heritage S3 按协议取（需额外协议与 AWS 凭据），Kaggle 流式直连拿不到代码文本，实测已弃用。
- **KapCode-1B** 未能核实到同名公开数据集（检索到的 CapCode 是无关的评测构造框架）。若你手里有 KapCode 的 Kaggle 数据集挂载，把它当 `--source-type local` 喂给 `prepare_data.py` 即可，脚本不关心上游名字。
- OpenCSG 中文版的可选版本：`opencsg/chinese-fineweb-edu`（默认，v1，约 300GB 总量，流式取子集即可）、`opencsg/chinese-fineweb-edu-v2`（v2，约 420B token 宣传量）。用 `--source-repo` 切换即可。
- Lots of code 是 2017 年的 GitHub 语料打包（Kaggle 标 CC BY-SA 4.0，含未声明许可证代码），仅作 v1 管线与配比占位；如需合规商用训练，应替换为 Permissive-only 的 The Stack v1（gated，`bigcode/the-stack`，用 HF token + 接受条款后流式取 `content`）或自建仓库抓取。从 Kaggle 拉 HF 若遇 Xet 卡死，设 `HF_HUB_DISABLE_XET=1` 走普通 HTTP（见 `kaggle_prep_only.py` 的停滞看门狗说明）。

配比在训练端如何实现：训练 loader 按“序列数”以周期 20 的固定交错图案采样（zh 11 / en 7 / code 2），每条序列长度一致，所以 token 占比与序列占比相同。实际制备量填入 `mix.example.json` 的副本。任一流不够目标时，loader 会在耗尽后回绕重读该流（后续 epoch），配比不受影响。

## 4. 数据制备（Kaggle CPU，4 核）

每条命令只处理**一个来源 → 一个流**，输出一个 chunk 目录（含 `shard-*.bin`、`manifest.json`、`progress.json`）。在仓库根目录执行（notebook 里先 `git clone` 本仓库并切到含 `l_series/` 的分支，或直接上传本目录）：

```bash
# 0) 看清挂载了什么、目录结构长什么样（脚本对 .txt/.txt.gz/.jsonl/.parquet 全自动识别）
ls /kaggle/input && find /kaggle/input -maxdepth 3 -type f | head -50

# 1) 中文维基（本地挂载，跑全量，上限即 9.9B，源耗尽自动停）
python l_series/prepare_data.py \
  --out-dir /kaggle/working/l-zh-wiki --stream zh \
  --source-type local --source-path /kaggle/input/<plaintext-wikipedia-chinese 数据集> \
  --max-tokens 9900000000 --tokenizer gpt2

# 2) OpenCSG 中文（流式补足；先跑一个 chunk 量出实际速率再决定单次量级）：
#    分词 11.7B token（zh 余量 + code）在 4 CPU 上必然是跨多个会话的活，
#    每段结束用 Save Version 把工作区输出存成新版数据集，下一会话挂载回来用 --init-from-dir 续写；
#    manifest 里的 docs_seen_total 即同源下一段的 --skip-docs（仅同 --out-dir 原地续跑时才由 progress.json 自动带上）。
#    注意：working 上限约 20GB（18B token≈36GB 装不进一个版本）：每段 ≤500M token（1GB）并盯紧剩余空间；
#    Save 新版只含 working 当时的内容，旧版分片须先拷回 working 或改存新数据集；手工命令注意别把仓库克隆进 working。
python l_series/prepare_data.py \
  --out-dir /kaggle/working/l-zh-opencsg-1 --stream zh \
  --source-type hf --source-repo opencsg/chinese-fineweb-edu \
  --max-tokens 1500000000 --tokenizer gpt2

# 3) 代码（Kaggle lots-of-code 本地 .txt，每语言一文件；每个语言一个输出目录，训练时多次 --code-dir 挂入）
for spec in "Python python.txt" "Java java.txt" "JavaScript js.txt" "C++ cpp.txt" "Go go.txt" "Rust rust.txt" "C c.txt"; do
  set -- $spec; LANG=$1; FILE=$2
  python l_series/prepare_data.py \
    --out-dir /kaggle/working/l-code-$LANG --stream code \
    --source-type local --source-path /kaggle/input/<lots-of-code 数据集>/$FILE \
    --source-config $LANG --block-chars 8192 \
    --max-tokens 1800000000 --tokenizer gpt2
done
```

脚本特性（见 `prepare_data.py` 头注释）：

- 文档间插入 `<|endoftext|>`（id 50256）；过短文档按流过滤（zh/en <100 字符、code <20 字符），超长文档截断到 20 万字符；`encode_batch` 吃满 4 核。
- 每 2000 文档写一次 `progress.json`（原子写）。中断后**同一命令、同 `--out-dir` 重跑**即续：跳过已消费文档、把分片截回进度点再追加，不会重复 token。跨会话续写：`--init-from-dir <上一段输出数据集目录>` 会先把已有 shards + progress 拷进新工作区再续写。
- 分片 2500 万 token/片（50 MB）。实际 token 数、文档数、速率以结尾 `manifest.json` + 日志 `rate=... tok/s` 为准——**先跑一个小 chunk 实测速率，再规划总时长**。

英文流不需要制备：确认挂载目录里是 uint16 的 `.bin`（文件大小为偶数、且不是别的 dtype）即可直接进训练；`val` 分片自动排除（可用 `--include-val-shards` 强制包含）。

## 5. 训练（Kaggle 2×T4）

### 启动

GPU 会话里挂载：英文 shards 数据集 + 已制备的 zh/code chunk 数据集（以新版数据集形式挂回）。然后：

```bash
torchrun --standalone --nproc_per_node=2 l_series/train.py \
  --zh-dir   /kaggle/input/<你的数据集>/l-zh-wiki \
  --zh-dir   /kaggle/input/<你的数据集>/l-zh-opencsg-1 \
  --en-dir   /kaggle/input/<fineweb-edu-shards 数据集> \
  --code-dir /kaggle/input/<你的数据集>/l-code-Python \
  --code-dir /kaggle/input/<你的数据集>/l-code-Java \
  --out-dir /kaggle/working/l02b-v1-run \
  --seq-len 2048 --micro-batch 4 --grad-accum 4 \
  --lr 3e-4 --min-lr 3e-5 --warmup-steps 200 --schedule wsd \
  --save-every-minutes 15 --save-every-steps 500 \
  --max-minutes 660
```

（或用 `l_series/launch_train.sh`，改掉其中 4 个挂载路径即可，所有参数都可追加覆盖。）

关键默认：

- **全局 batch**：2 卡 × micro 4 × accum 4 × seq 2048 = **65,536 token/步**；LR **3e-4**（warmup 200 步 ≈ 1310 万 token），AdamW β(0.9, 0.95)、wd 0.1（只衰减矩阵）、grad clip 1.0。
- **LR 策略 WSD**：warmup 后恒定 3e-4，直到最后一腿再决定衰减（`--decay-steps` 或改 `--schedule cosine --total-steps <总步数>`）。这样 30h 分腿接力期间不用反复改总时长假设；但**进入衰减阶段的最后一腿才能改这类参数**——改 `--total-steps` 会改变当前腿的 LR 位置（按 step 计算，属预期行为，见 `train.py: lr_at_step`）。
- **精度**：T4 走 fp16 autocast + GradScaler（脚本自动判定：支持 bf16 才用 bf16）；RMSNorm 与 QK-Norm 的统计量始终用 fp32 计算，RoPE 旋转用 fp32 算完再 cast 回，交叉熵对 logits 做 `.float()` 后计算——这几处是长训中后段 fp16 溢出/NaN 的常见来源，首腿请盯前 500 步的 grad_norm 是否平稳。gradient checkpointing 默认开（保命优先）。显存富余且想 benchmark 时，用 `--no-grad-checkpointing --micro-batch 2 --grad-accum 8` 组合短跑对比 tok/s 再定（全局 token/步不变；直接关检查点保持 micro=4 大概率 OOM）；若 OOM，同样先降 micro-batch 2 / accum 8。batch 几何**在长跑开始前定好**——中途改会使数据窗口映射漂移（脚本会打 WARNING），重复/跳过一小段数据。
- **每腿时长**：`--max-minutes` 从**脚本启动时刻**起算，不含之前的数据挂载/装包时间。Kaggle GPU 会话硬上限约 12h 且从会话开始算，按剩余时间设定并至少留 30–45 分钟给最终保存与 Save Version 打包（例如会话已耗 1 小时再启动，就用 `--max-minutes 600` 而不是 660）；到时脚本自动停并写最终检查点。
- **首腿基准与排错**：先跑满 100 步看 tok/s、显存峰值、grad_norm 再放量。T4（SM 7.5）没有 FlashAttention，SDPA 只能走 mem-efficient 或 math；分块滑窗的 mask 形状若触发 math 回退，tok/s 会明显偏低——可以用 `--sdpa-backend efficient` / `math` 各短跑对比（flag 已内置，`auto` 为默认分发）。若 2×T4 在 step 0 卡死、GPU 利用率 0%，多半是 NCCL P2P 拓扑问题：`launch_train.sh` 已默认带上 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`，手动 `torchrun` 时在命令前加同样的环境变量。

### 日志与检查点

- 每 20 步或每 60 秒（先到为准）打印一行：`step / tokens / loss(+EMA) / lr / grad_norm / tok/s / 累计训练时长 / 本腿时长 / 显存峰值`，并以 JSON 追加到 `train_log.jsonl`。随手看 `tail -f` 即可。
- 检查点 `checkpoint_last.pt`：模型 fp32 权重（~0.8 GB）+ AdamW 状态（~1.6 GB），单个约 **2.4 GB**。周期性保存是**原地覆盖**这一个文件（不会像每 15 分钟留一份那样累积爆盘）；原子写（先 `.tmp` 再 `os.replace`）瞬间峰值是“旧文件 + 临时文件”约 4.8 GB，脚本启动时会打印输出盘剩余空间，低于 8 GB 会告警。Kaggle `/kaggle/working` 上限 20 GB，单这一份检查点加日志绰绰有余，不要在同一次 GPU 会话的工作区里再堆语料分片。
- 每 15 分钟或 500 步存一次；另有可选 milestone（`--milestone-every-steps`，默认关；开时用硬链接留存，保留最近 N 份，每份实际占一个旧检查点的空间）。
- **数据游标的前提**：step 推导游标依赖分片列表的顺序与总量不变。训练途中**绝不要往已挂载的数据目录里增删 `.bin`、也不要重排目录顺序**；后续制备的新 chunk 只能在下一腿启动时**追加在 `--zh-dir/--code-dir` 参数列表末尾**（loader 现在按命令行顺序拼接各目录，末尾追加不移动已有 token 的偏移）。resume 时若总量变了脚本会打 WARNING 提醒核对。
- **Kaggle 的坑**：工作区文件只有在 **Save Version（提交 notebook 输出）** 后才持久化；“定时保存”只保证会话内/提交时不丢。**每腿结束前务必 Save Version**，下一会话把该输出挂为数据集，用
  `--resume /kaggle/input/<你的输出数据集>/checkpoint_last.pt` 在新工作区续训（`--resume auto` 只找当前 `--out-dir` 里的检查点，跨会话请显式给路径）。
- 续训恢复：模型 + AdamW + GradScaler + LR 时钟（由 step 推导）+ RNG；数据游标由 step 无状态推导（`data.py` 的设计），所以不需要额外数据状态文件。前提是 seq_len / 混合权重 / pattern 不变；变了脚本会警告。

## 6. 30 小时能跑多少（预估）

按 `tokens = tok/s × 3600 × 30`，实际 tok/s 以前几百步日志为准。200M 模型在 2×T4 上的规划区间（fp16、batch 65k token、开梯度检查点）大致在 **10k–30k tok/s**：

| 实测吞吐 | 30h 消耗 token | 约步数（65,536 tok/步） | 相当于 18B 语料的 |
|---|---|---|---|
| 10k tok/s | 1.08B | ~16,500 | 6% |
| 15k tok/s | 1.62B | ~24,700 | 9% |
| 20k tok/s | 2.16B | ~33,000 | 12% |
| 30k tok/s | 3.24B | ~49,500 | 18% |

参照：Chinchilla 口径按非嵌入参数 164M 计，“算力最优”约 3.3B token。也就是说 **30h 大概率训不到 3.3B，18B 是备好的语料天花板（跑满按 20k tok/s 需要约 250 小时），step-1 的 30h 本质是打通管线并得到一个欠训练的底座**，继续训练靠后续腿次接力同一检查点。首个 GPU 腿先跑 100 步量 tok/s 和显存，再据此排后续腿次，别在没量之前把 `--total-steps` 设死。

## 7. 文件清单

| 文件 | 作用 |
|---|---|
| `model.py` | L0.2B 定义：交错滑动/全局注意力、GQA、RoPE、参数量解析统计、短生成（冒烟用） |
| `data.py` | uint16 分片流读取 + 无状态确定性混合采样（step 即游标） |
| `prepare_data.py` | 单源分词制备：wiki/OpenCSG/lots-of-code → uint16 分片，可断点续跑（`--block-chars` 把代码行累积成块分词） |
| `train.py` | DDP 训练：定时日志、定时原子保存 `.pt`、精确续训、信号优雅退出 |
| `launch_train.sh` | Kaggle 双卡启动模板（改 4 个路径即可，默认带 NCCL_P2P_DISABLE 保险） |
| `kaggle_all_in_one.py` | 整段替换 Kaggle 默认 Cell 的一键脚本：自动发现挂载与已有 chunk（读 manifest 续跑）、测词表门槛、按 segment 循环备料（`MODE="prep"`），或一键组装命令启动 bench/formal/resume 训练腿（GPU 会话改 `MODE`） |
| `kaggle_prep_only.py` | 只生成数据集（zh+code，英文默认不转存）的整段 Cell：无训练代码；维基/OpenCSG/Lots of code 分词写 chunk（目标 zh 9.9B + code 1.8B），`INCLUDE_EN_IN_DATASET` 默认关——训练直接读挂载的 FineWeb `.npy`，设 `True` 才把英文转 `.bin` 进数据集（6.3B≈12.6GB）；`FORCE_GPT2` 默认开（打印实测 tok/han）；仓库克隆与词表缓存放 `/tmp`、启动清 `working` 残留、`working` 只剩 `l-*` chunk（Save 出的数据集干净不含仓库）、上一会话分片自动拷回 `working` 累积新版（工作区上限约 20GB，拷不下时停下提示另建数据集）；强制 `HF_HUB_DISABLE_XET=1`（Kaggle 代理下 Xet 易卡死）+ 分词子进程停滞看门狗（默认 10 分钟无输出终止该段）+ 磁盘护栏（每段前按剩余空间缩段、留 1.5GB 边际，写满前停并提示 Save Version）；Save Version 得到 `l-series-data-v1`，下一会话挂上它跑同一段代码自动续段 |
| `measure_tokenizer.py` | 在真实样本上对比 GPT-2 与 SPM 的 tok/字、bytes/tok（词表决策门用） |
| `test_smoke.py` | 冒烟测试：数据配比/分片跨界/多卡不重不漏、模型参数量/反向/检查点重算/滑动窗口局部性/生成 |
| `requirements.txt` | 训练侧依赖（Kaggle 已预装，裸机才需装） |
| `mix.example.json` | 配比与实际 token 数的记录模板 |

## 8. 开跑前清单

- [ ] 确认英文 shards 数据集的挂载路径与格式（uint16、含 val 分片会被排除）
- [ ] 确认中文维基挂载格式（脚本自动识别 `.txt/.txt.gz/.jsonl/.parquet` 三格式）
- [ ] HF 访问可用（OpenCSG / stack-edu 流式）；需要 token 时用 Kaggle Secrets 注入环境变量，别写进 notebook
- [ ] 先跑一个小制备 chunk 量出 tok/s，再估总制备时长；zh 用维基实际 token 数冲减 OpenCSG 剩余量
- [ ] GPU 首腿前用 `measure_tokenizer.py` 在真实样本上量 GPT-2 的 tok/han，决定用 GPT-2 词表跑 v1 还是先切 48k–64k 混合词表（见第 2 节决策门）
- [ ] 先跑 100 步训练量出 GPU tok/s 与显存峰值（留意 SDPA 是否回退 math、grad_norm 是否平稳），再定 micro-batch / 是否关梯度检查点；step 0 卡死先试 NCCL_P2P_DISABLE
- [ ] 每腿结束前 Save Version；检查点 `.pt` 约 2.4 GB，原子保存峰值约两倍，输出盘预留 8 GB 以上，不要往已挂载数据目录增删/重排分片
- [ ] 本地/CI 先过：`python l_series/test_smoke.py`（CI 见 `.github/workflows/l-series-smoke.yml`，含 tiny 训练+续训）

已验证（本地 CPU 合成小样本）：`test_smoke.py` 全过（含目录顺序保持、滑动窗口局部性）；`prepare_data.py` 对合成维基 `.txt.gz` 真实分词写片、跨片读取、同目录续写均正确；`train.py` tiny 单卡训练 6 步 + `--resume` 续到 9 步、2 进程 DDP（gloo）各跑通，日志与检查点文件齐备；`measure_tokenizer.py` 已用仓库 `spm.model` 实测（中文样本 0.70 tok/字，见第 2 节）。CUDA/NCCL 路径未在本机实测（无 GPU），Kaggle 首腿请先看前 100 步日志再放量。
