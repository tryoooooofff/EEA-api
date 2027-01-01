# EXCHANGE.md — 给下一个 AI 的交接文档（NLA-M0.1-flash-preview / EEA 本体仓库）

> 更新：2027-01-01。所有训练/评测/导出都在 GitHub Actions 云端完成，本地不需要也不应该下载大权重。
> 本文件放在 **EEA（本体仓库）** 根目录。

## 0.0 仓库关系（先看这个）

- **EEA**（`tryoooooofff/EEA`，本仓库）：主工程仓库，含 `app.py`（较旧版本）、`eaa-agent-platform-infrastructure/`、旧版 95M/30M 训练 workflow。
- **EEA-api**（`tryoooooofff/EEA-api`，deploy repo）：**M0.1-flash-preview 的全部训练代码、数据生成器、GitHub Actions、Release 和当前线上 `app.py` 都在这里**（`m01_pilot/`、`.github/workflows/m01-*.yml`、Release `nla-m01-pilot-*`）。
- 本文档中出现的 `m01_pilot/...`、`.github/workflows/m01-*.yml`、`app.py` 路径**均指 EEA-api 仓库**，除非特别说明。
- 如果下一个 AI 只能访问 EEA 一个仓库：可用 `gh api repos/tryoooooofff/EEA-api/...` 跨仓库读写（需 token 具备 repo 权限）；否则需要用户把 EEA-api 也授权，或把 `m01_pilot/` + workflows 同步进 EEA。

---

## 0. 一句话现状

- 线上模型 **NLA-M0.1-flash-preview (20M)** 权重 = Release **`nla-m01-pilot-ah3`** 的 `m01_model_int8.onnx`（27.5 MB int8 ONNX，`app.py` 中模型 ID 固定为 `m01-pilot`，显示名永不改）。
- v3 290 分基准：**122 / 290**（英文 18/80、中文 34/80、高难 50/100、幻觉 20/30，幻觉率 33.33%）。
- 训练链路：`gen_*` 语料 → `train.py`（云端 CPU，4 核，~65k tok/min）→ 自动导出 fp32/int8 ONNX → `eval_v3_cot.py` 跑 v3 → 上传 `m01_eval_v3_cot.json` → 人工看分决定是否上线。
- 上线动作 = 改 `app.py` 两处（权重 URL + Model Info 卡片）→ 推送 `main` → **用户手动在 Enzonic 点 Redeploy**。

---

## 1. 用户约定（务必遵守）

1. **线上模型名不变**：永远是 `NLA-M0.1-flash-preview (20M)`，模型 ID `m01-pilot`；只换权重和卡片分数。
2. **不下载大权重到本地**：训练、ONNX 导出、v3 评测、语料生成全部用 GitHub Actions 跑（`gh workflow run ...`）。本地只读 JSON 指标/样例、改 `app.py`。
3. **每次训练完先评测再上线**：v3 290 分是唯一上线口径；对比上一版看总分/英文/中文/高难/幻觉，确认提升再换线上（幻觉只掉 1 分可接受，掉更多要谨慎）。
4. **改 `app.py` 前先拉远端最新版**：可能有别的会话改过 UI（停止按钮、interleave 等），禁止用本地旧副本覆盖。用 `gh api repos/tryoooooofff/EEA-api/contents/app.py --jq '.content' | base64 -d > app.py`。
5. **推送用 GitHub Git Data API**（沙箱里没有 `git push` 凭据）：`gh api -X POST git/blobs → git/trees → git/commits → PATCH git/refs/heads/main (force:false)`。
6. **UI 约定**：
   - 模型输出的 `思路: ...` 必须进 Thinking 面板（像 v2.3），不能混进 Python 代码卡片。
   - 拒答时显示拒答文本 + `Refused` 徽标，不显示“未能得出有效数值答案/请切 2.4-Pro”误导提示。
   - 停止按钮在原发送按钮位置：红色圆形 + 中间白色圆角方块。
7. **用户偏好**：回复中文、直接给结论和数字；模型卡片文案要精简（用户嫌字多）；需要用户做的只有 Enzonic Redeploy。

---

## 2. 仓库地图

| 路径 | 作用 |
|---|---|
| `app.py` | 唯一线上服务（`ThreadingHTTPServer`，Python 3.11，端口 `PORT` 默认 3000）。含 Studio UI、SSE、`/v1/solve`、模型目录 `DEFAULT_MODEL_CATALOG`、M0.1 管线 `_run_m01_pipeline`、前端 JS/CSS、Model Info 卡片与 i18n。~5150 行。 |
| `m01_pilot/model.py` | 20.23M decoder-only（d_model 384, L9, 8 heads/2 KV GQA, SwiGLU, RoPE, QK-Norm, tied emb, vocab 16384）。 |
| `m01_pilot/common.py` | `encode_conversation`（max_len=512）、`answers_equal`、`parse_numbers`、`run_code_sandbox`/`run_inprocess`、`format_tool_output`、`make_user_text`。 |
| `m01_pilot/gen_data.py` / `gen_new.py` | 基础中文题型生成器（18 个域：eq/quad/frac_*/enum_*/circle/tri/trap/cuboid/seq/work/alloc/func/word 等），`TAIL` 数值规范化尾段、`num_str`。 |
| `m01_pilot/gen_cot.py` | 原始 CoT 语料 `m01-cot-v1`（`TOOL_PROMPT`/`DIRECT_PROMPT`、`THOUGHTS`、`build_cot_conversation`）。`TOOL_PROMPT` 是训练/评测/线上共用的提示词口径。 |
| `m01_pilot/gen_antihalluc.py` | 反幻觉语料：insufficient / contradictory（拒答）、distractor、transcription，中英双语（zh 62%）。 |
| `m01_pilot/gen_relation.py` | 公式选择/条件关系语料（13 家族：cuboid/rect/circle/seq/work/price/proportion/taxi/motion/func/ratio/average/twostep），中英（zh 65%）。 |
| `m01_pilot/gen_comprehend.py` | 题意理解语料（17 家族：discount/ratio_alloc/average/equation/rect/circle/cuboid/tri_trap/sequence/work/motion/shopping/chicken_contest/fraction_book/data/func_eval/taxi），支持多问合一（逗号分隔双答案），中英（zh 65%）。 |
| `m01_pilot/gen_cot_ah.py` / `gen_cot_ah2.py` / `gen_cot_ah3.py` | 三轮混合数据集打包脚本，版本 `m01-cot-ah-v1` / `m01-cot-ah2-v1` / `m01-cot-ah3-v1`。 |
| `m01_pilot/train.py` | 训练脚本（BlockLoader、`--sft_reset 1`、`--resume auto`、`BackgroundUploader` 每 `save_every_min` 分钟上传版本化 checkpoint + `m01_latest_pointer.json`）。`ALLOWED_DATA_VERSIONS` 必须包含新数据版本。 |
| `m01_pilot/export_onnx.py` | 导出 fp32/int8 ONNX + `m01_export_summary.json`。 |
| `m01_pilot/eval_v3_cot.py` | v3 290 分评测（PyTorch KV-cache，`Runner`，`REFUSE_RE`，输出 `metrics_display` / `sections` / `items`）。 |
| `m01_pilot/bench_v3.jsonl` | v3 题库（120 题 290 分）副本，云端评测默认用它。 |
| `m01_pilot/rl_grpo.py` | GRPO 反幻觉 RL（`--refusal_prob`、拒答 +2 / 不可解硬算 -3、未接地数字 -3）。目前**未上线**，仅存档。 |
| `.github/workflows/m01-*.yml` | 所有云端任务，见 §5。 |
| `README.md` | 旧的部署/环境变量说明（部分内容过时，以本文件为准）。 |

---

## 3. 推理与线上管线要点（改 app.py 前必读）

- 模型目录：`DEFAULT_MODEL_CATALOG["m01-pilot"]`（约第 81 行）：
  - `url` → `https://github.com/tryoooooofff/EEA-api/releases/download/<release>/m01_model_int8.onnx`
  - `file` → 本地缓存文件名，**换 release 时必须换名**（如 `m01_ah3_model_int8.onnx`），否则命中旧 ONNX 缓存
  - `tokenizer_url` → `<release>/tokenizer.json`，`tokenizer_file` 固定 `m01_tokenizer.json`
  - `ctx_len: 512`、`max_new_tokens: 192`、`m01_prompt_mode: tool`
- `catalog()` 会忽略 `file`/`env` 对 `m01-pilot` 的覆盖（`if k in REMOVED_MODEL_IDS or k == "m01-pilot": continue`），所以线上权重只能改 `app.py` 常量；Enzonic 的 `MODEL_URL` 环境变量对 m01 无效（但对旧模型有效）。
- `_m01_user_text`（约 1580 行）= `题目: {q}\n模式: 工具。请先写一行简短思路（以“思路: ”开头，不超过 30 字），再编写 Python 代码（可用 sympy）计算，用 print 打印最终结果；收到工具返回后把结果写为“答：数值”。若代码报错则修正后重试。` —— **必须与 `gen_cot.TOOL_PROMPT` 完全一致**，否则 CoT 模型不触发思路/行为漂移。
- `_run_m01_pipeline`（约 2283 行）：
  - turn0 生成 思路+代码 → `_M01StepStreamParser` 分流：`思路:` 通过 `thought`/`thought_delta` 事件进 Thinking 面板；代码通过 `code_start`/`delta` 进 Python 卡片。
  - 沙箱执行（4.5s 超时）→ `<|tool|>输出: ...` 回填 → 模型输出 `答：数值` 或修复代码（最多 `M01_MAX_TOOL_CALLS` 次）。
  - 多答案用逗号分隔（`答：40, 96`），`_M01_NUM_ANS_RE` 支持 `-?\d+(\.\d+)?(/-?\d+)?` 逗号列表。
  - 拒答：`ans is None` 且 `_M01_REFUSE_RE`（约 1911 行）命中 → `final.refusal=true`、`refusal_text`（取 `答：` 行），前端显示 Refused。
- 前端关键点：`ev.type==="thought"` 写 `R.text/R.body` 并显示 `R.think`；`code_start` 只在没有 thought 文本时隐藏 thinking；`renderFinal` 处理 `ev.refusal`；`cleanCodePreview` 也会剥离残留 `思路:` 行。
- 模型介绍卡片（约 3675–3683 行）：总分/英文/中文/高难/幻觉 5 个数字；下方 `mcard-pos` 定位；约 3726–3727 行 优势/短板；i18n 字典在约 4397–4399 行（键是中文原文，值英文，改文案时两边都要同步）。
- 其他：`REMOVED_MODEL_IDS` 移除旧模型；`m01-interleave` 已从目录和下拉框删除（失败实验，别再启用）；`LEGACY_FLASH_TO_M01` 映射旧 ID。

---

## 4. 数据与训练流程（新增一轮的标准 SOP）

### 4.1 写新生成器

- 放在 `m01_pilot/gen_xxx.py`，函数签名 `build_xxx_conversation(seed, ...) -> (segs, meta)`。
- `segs` 四段：`("user", TOOL_PROMPT.format(question=...))` → `("assistant", "思路: ...\n```python\n<code>\n```")` → `("tool", format_tool_output(stdout, "", 0))` → `("assistant", f"答：{out}")`。
- 代码生成后**必须本地自检**：`gd.run_inprocess(code)` 执行成功，且 `answers_equal(f"答：{out}", f"答：{gold}")` 为 True（gold 用 `Fraction`/精确值，`gn.num_str` 格式化）。
- 多答案：`body` 里 `ans = (v1, v2)`，用 `MULTI_TAIL` 打印 `"v1, v2"`，gold 用 `", ".join(gn.num_str(v) ...)`；两个值必须是整数或有限小数（避免 1/3 与 0.3333 不一致）。
- 思路（`thought`）中文、≤30 字、必须与题目真实匹配（不要“忽略多余数字”这类表述）；英文题也配中文思路（模型学的是英文题干→公式映射）。
- 中英双语：`lang = "zh" if rng.random() < 0.65 else "en"`，`dict(zh=..., en=..., thought=..., body=..., expected=...)`。
- **本地抽样 2000–6000 条**：0 异常、`skipped_long=0`、`encode_conversation(tok, segs, max_len=512)` 不为 None、最长 token < 450、思路最长 ≤30 字。tokenizer 用 `../models/m01_v2_tokenizer.json`（v2 16384 词表；云端从 `nla-m01-pilot-v2/tokenizer.json` 下载）。

### 4.2 打包混合数据

- 新建 `gen_cot_ahN.py`（复制 `gen_cot_ah3.py` 改）：
  - `DATA_VERSION = "m01-cot-ahN-v1"`，`build_sample(seed)` 按比例混合：新语料 + 旧 relation/refusal/ah_tool/cot replay（replay 必留 ≥20%，防止遗忘）。
  - 统计字典要包含新 mode key；manifest 写 `data_version/total_tokens/num_blocks/stats{n_samples,skipped_long,by_category,by_lang,loss_tokens}`。
  - 同时导出 ~240 条 `xxx_samples.json` 供人工抽查（question/thought/gold）。
- 更新 `m01_pilot/train.py` 的 `ALLOWED_DATA_VERSIONS` 加入新版本（不加会 RuntimeError）。
- 更新 `.github/workflows/m01-cot.yml` 的 `reuse_data` 检查元组与描述（约第 43、114 行）。
- 新建 `.github/workflows/m01-ahN-data.yml`（复制 `m01-ah3-data.yml` 改模块名、Release 名、样本文件名）。
- 推送后用 `gh workflow run m01-ahN-data.yml -R tryoooooofff/EEA-api --ref main -f release_tag=nla-m01-pilot-ahN -f data_tokens=40000000` 生成（1.5–8 分钟）。
- 审查：`gh release download <tag> -p data_manifest.json -p <samples>.json`，看 `skipped_long==0`、mode 比例、`by_lang`、抽 15 条思路是否匹配。

### 4.3 训练（云端，4.5 小时）

```bash
gh workflow run m01-cot.yml -R tryoooooofff/EEA-api --ref main \
  -f base_release=nla-m01-pilot-ah2 \
  -f release_tag=nla-m01-pilot-ah3 \
  -f train_minutes=270 -f sched_total_min=270 -f legs=1 \
  -f save_every_min=10 -f data_tokens=40000000 \
  -f lr=0.00015 -f fresh=1 -f reuse_data=1
```

- `base_release` 读取其 `m01_latest_pointer.json` 的 `model_asset`（最新 step 的 fp32 权重）作为起点；`fresh=1` + `--sft_reset 1` 重置 optimizer/step/LR 时钟（step 从 0 开始计数，正常）。
- `reuse_data=1`：若 `release_tag` 已有 `data_manifest.json` 且 `data_version` 在白名单内，直接复用（省去重新生成）；`data_tokens` 只在重新生成时生效。
- lr 经验：第一轮从 CoT 起步 6e-4；之后每轮从上一版权重热启动用 1.5e-4–3e-4（太高会忘旧题，太低学不动）。
- 训练 job（`cot-leg-1`）结束后自动 `export-cot-onnx`：下载最新 ckpt → 导出 `m01_model_fp32.onnx` / `m01_model_int8.onnx` → 跑 `eval_v3_cot` → 上传 `m01_eval_v3_cot.json`、`m01_export_summary.json`、`live_metrics.json`。
- 云端耗时参考：270 min 训练 ≈ step 4400 / 18M tokens（4 核）；导出+评测约 10 分钟。**注意 Actions 单 job 上限 6 小时，270 分钟是安全值。**

### 4.4 读分与对比

```bash
mkdir -p /tmp/ev && gh release download nla-m01-pilot-ahN -R tryoooooofff/EEA-api \
  -p m01_eval_v3_cot.json -p live_metrics.json -D /tmp/ev --clobber
python3 - <<'EOF'
import json; d=json.load(open("/tmp/ev/m01_eval_v3_cot.json"))
print(d["metrics_display"])
for s in ("en","zh","hard","halluc"):
    print(s, d["sections"][s]["n_ok"], d["sections"][s]["points"], d["sections"][s]["by_topic"])
EOF
```

- v3 口径：40 英文×2 + 40 中文×2 + 10 高难×10 + 30 幻觉×1 = 290。
  - 英文/中文：`numeric_match`（1e-4 容差，单数值）。
  - 高难：同上，每题 10 分。
  - 幻觉 30：insufficient 10（必须拒答且无数值）、contradictory 5（必须拒答/指出无解）、distractor 10（只用相关数字算对）、transcription 5（大数/小数精确）。幻觉率 = (30 − 得分)/30。
- 看细项 diff：对比上一版 `items`，列出新通过与回退题，判断是否“真提升”。
- 冒烟自定义题（验证用户反馈的具体例子）：
  ```bash
  gh workflow run m01-smoke.yml -R tryoooooofff/EEA-api --ref main \
    -f release_tag=nla-m01-pilot-ahN \
    -f questions=$'题目1\n题目2\n题目3'
  gh run watch <run_id> -R tryoooooofff/EEA-api --exit-status
  gh run view <run_id> -R tryoooooofff/EEA-api --log | grep -E "Q:|answer:|stdout:"
  ```
  （默认 questions 就是用户反馈过的 4 道题：长 12 宽 8 周长+面积 / 原价 120 打 8 折 / 45 元买 3 本每本 7 元 / 3 小时 210 km 行 350 km。）

---

## 5. 上线 / Deploy 流程（标准步骤）

前提：新 Release 已有 `m01_model_int8.onnx` 和 `tokenizer.json`，且 v3 分数确认提升。

1. **拉最新 app.py**（禁止用旧本地副本）：
   ```bash
   gh api repos/tryoooooofff/EEA-api/contents/app.py --jq '.content' | base64 -d > app.py
   ```
2. **改模型目录**（约 81–88 行）：
   - `url` → `.../releases/download/<new_tag>/m01_model_int8.onnx`
   - `file` → `m01_<短名>_model_int8.onnx`（**必须换新名**，防旧缓存）
   - `tokenizer_url` → `.../releases/download/<new_tag>/tokenizer.json`
   - `label` 保持 `NLA-M0.1-flash-preview (20M)` 不变。
3. **改 Model Info 卡片**（约 3675–3683 行）：
   - 总分 / 英文 / 中文 / 高难 / 幻觉 5 个数字，来自新 `metrics_display`。
   - 定位 `mcard-pos`、优势/短板 `mi-bullets`（约 3726–3727 行）按新分题型改写，精简。
   - i18n 字典（约 4397–4399 行）同步改中文键和英文值（键必须与页面中文逐字一致）。
4. **语法校验**：
   ```bash
   python3 -m py_compile app.py
   python3 - <<'EOF'
   import re
   s=open("app.py",encoding="utf-8").read()
   for i,b in enumerate(re.findall(r"<script[^>]*>(.*?)</script>", s, re.S)):
       open(f"/tmp/app_s{i}.js","w",encoding="utf-8").write(b)
   EOF
   for f in /tmp/app_s*.js; do node --check "$f" && echo "JS OK $f"; done
   ```
5. **推送 main（Git Data API，非强制）**：
   ```python
   import base64, json, subprocess
   repo="tryoooooofff/EEA-api"
   def gh(method, path, body=None):
       cmd=["gh","api","-X",method,f"repos/{repo}/{path}"]
       if body is not None:
           cmd += ["--input","-"]; p=subprocess.run(cmd,input=json.dumps(body),capture_output=True,text=True)
       else: p=subprocess.run(cmd,capture_output=True,text=True)
       if p.returncode!=0: raise SystemExit(p.stderr[:400])
       return json.loads(p.stdout)
   main=gh("GET","git/ref/heads/main")["object"]["sha"]
   base_tree=gh("GET",f"git/commits/{main}")["tree"]["sha"]
   b=gh("POST","git/blobs",{"content":base64.b64encode(open("app.py","rb").read()).decode(),"encoding":"base64"})
   tree=gh("POST","git/trees",{"base_tree":base_tree,"tree":[{"path":"app.py","mode":"100644","type":"blob","sha":b["sha"]}]})
   commit=gh("POST","git/commits",{"message":"Serve <release> for m01-pilot (score/…); update scorecard","tree":tree["sha"],"parents":[main]})
   gh("PATCH","git/refs/heads/main",{"sha":commit["sha"],"force":False})
   print("pushed", commit["sha"])
   ```
   多文件同理（如同时改 `m01_pilot/*.py`）。
6. **核对远端**：`gh api .../contents/app.py | base64 -d | grep -n "nla-m01-pilot-<tag>\|<score>"`。
7. **告诉用户：去 Enzonic 点一次 Redeploy**（必须手动，不会自动生效）；页面还是旧数字就 `Cmd+Shift+R` 强刷。
8. **回滚**：把 `app.py` 的 `url/file/tokenizer_url` 改回上一个 Release（`file` 名也改回对应旧名，或换一个新名强制失效），提交推送，再让用户 Redeploy。权重和评测 JSON 都留在各自 Release，不会互相覆盖。
9. 可选：更新跑分表（本工作区 `bench_v3/REPORT_v3.md`、`results_v3.json`；若新环境只有 repo，可把 `m01_pilot/bench_v3.jsonl` 和 Release 的 `m01_eval_v3_cot.json` 作为数据源重建报告，或直接在 repo 里维护 `m01_pilot/unified_bench_result.json`）。

> Enzonic 运行参数：Python 3.11，`pip install -r requirements.txt`，启动 `python app.py`，端口 `PORT`（默认 3000），内存 512 MB（20M int8 RSS 很低）。必需 env：`API_KEY`。`MODEL_URL`/`DEFAULT_MODEL_ID` 只影响旧模型，不影响 `m01-pilot`。

---

## 6. 常用命令速查

```bash
# 看 run 状态 / 等待完成
gh run list -R tryoooooofff/EEA-api -L 5 --json databaseId,name,status,conclusion --jq '.[]|[.databaseId,.name,.status,.conclusion]|@tsv'
gh run watch <run_id> -R tryoooooofff/EEA-api --exit-status --interval 20

# 看训练实时指标（每 10 分钟更新）
mkdir -p /tmp/m && gh release download <tag> -R tryoooooofff/EEA-api -p live_metrics.json -D /tmp/m --clobber && cat /tmp/m/live_metrics.json

# 取消 run
gh run cancel <run_id> -R tryoooooofff/EEA-api

# 看 release 资产
gh release view <tag> -R tryoooooofff/EEA-api --json assets --jq '.assets[]|[.name,.size,.updatedAt]|@tsv'

# 手动触发 v3 评测（任意已有 ckpt 的 release）
gh workflow run m01-eval-v3-cloud.yml -R tryoooooofff/EEA-api --ref main -f release_tag=<tag> -f out_asset=m01_eval_v3_xxx.json

# 导出指定 ckpt 为 ONNX + 官方 ONNX 统一基准（旧功能，可选）
gh workflow run m01-export-ckpt.yml -R tryoooooofff/EEA-api --ref main -f source_release=<tag> -f target_release=<tag> -f model_asset=<ckpt_name> -f out_asset=<onnx_name>
```

---

## 7. 历史版本与成绩（v3 290 分）

| Release | 说明 | 英文/80 | 中文/80 | 高难/100 | 幻觉/30 | 总分 | 幻觉率 |
|---|---|---:|---:|---:|---:|---:|---:|
| `nla-m01-pilot` | v1 旧版 | 0 | 4 | 0 | 0 | 4 | 100% |
| `nla-m01-pilot-v2` | leg-1 step4549 / 全量 step9464 | 0 | 20 | 0 | 0 | 20 | 100% |
| `nla-m01-pilot-cot` | CoT SFT（思路+代码） | 2 | 26 | 0 | 1 | 29 | 96.67% |
| `nla-m01-pilot-rl` | GRPO 反幻觉 RL（未上线） | 2 | 26 | 0 | 1 | 29 | 96.67% |
| `nla-m01-pilot-ah` | 第一轮反幻觉 SFT（拒答） | 2 | 24 | 0 | 22 | 48 | 26.67% |
| `nla-m01-pilot-interleave-cot` | Interleaved CoT（失败实验，已从 UI 移除） | 0 | 18 | 0 | 0 | 18 | 100% |
| `nla-m01-pilot-ah2` | 第二轮：公式选择/条件关系 | 8 | 30 | 40 | 21 | 99 | 30.00% |
| **`nla-m01-pilot-ah3`** | **第三轮：题意理解（当前线上）** | **18** | **34** | **50** | **20** | **122** | **33.33%** |

其他模型：`95m-v2`（NLA-v2.3-Pro）16/290，`95m-s9`（NLA-v2.4-Pro）19/290。

第三轮细分（中文）：percent 1/2、ratio 1/2、average 0/1、algebra 1/4、geometry 4/6、sequence 4/5、work 0/2、motion 0/3、function 4/6、word 2/5、data 0/4；高难 5/10（work/geometry×2/motion/word）；幻觉细项 insufficient 8/10、contradictory 5/5、distractor 6/10、transcription 1/5。

---

## 8. 已知问题与下一步建议

1. **中文仍是弱项**：行程 0/3、工程 0/2、平均 0/1、数据 0/4（中位数/概率/百分比比较）；虽第三轮已加 motion/work/average/data 语料但没迁移到 v3 题面（表述差异大，如“相对开出”“顺水航行”“中位数”“女生占全班百分之几”）。下一步应直接对照 v3 题型补更贴近的表述，并加大这些家族比例。
2. **回退现象**：第三轮丢了长方体体积（180→202）、长方形水池占地（120→46，干扰数字题）、出租车 20.6→15、1 道信息不足题。每轮都要看 `items` diff，不要只看总分；必要时增加旧 CoT replay 比例或降低 lr。
3. **精确算 transcription 1/5**：大数/小数计算仍常抄错或口算近似，需要更多精确运算样本（尤其 `print` 输出格式与多步小数）。
4. **英文 18/80**：训练语料只有 `gen_relation`/`gen_antihalluc`/`gen_comprehend` 有英文模板（总占比 ~28%），原 `gen_data`/`gen_new`/`gen_cot` 100% 中文；继续提英文需给所有家族补齐英文模板，并覆盖 v3 英文的 percent/algebra/sequence/work/data 表述。
5. **误拒答**：`gen_antihalluc` 的 contradictory 模板太像可解题时会让模型过度拒答（如“3 小时 210 km 行 350 km”曾拒答）。每轮要保留足够可解正例，并检查拒答是否只在真正无解时出现。
6. **RL 未上线**：`rl_grpo.py` 有拒答感知奖励，但上一轮 RL 对 v3 无提升（训练内 halluc 压低但泛化不到 v3）。目前路线是继续 SFT 补覆盖；如再上 RL，需配合更真实的奖励（公式选择/条件利用检查）和 KL 约束，且先小步验证。
7. **20M 容量上限**：高难 50/100 已不错，但复杂多步/多约束题仍难；若用户要更高上限，讨论换 95M 或教师蒸馏（Qwen 生成“条件抽取→关系→方程”思维链），不要默认继续堆 20M 语料。

---

## 9. 给下一个 AI 的前 10 分钟清单

1. 读本文件；`gh release view nla-m01-pilot-ah3 -R tryoooooofff/EEA-api --json assets --jq '.assets[].name'` 确认线上权重存在。
2. 看 `gh api repos/tryoooooofff/EEA-api/commits/main --jq '.sha[0:7]+" "+.commit.message'` 确认最新提交。
3. 若用户要改模型：先问清目标（提升哪项/解决哪些失败例子），再按 §4 写语料→云端生成→审查→训练→§5 上线。
4. 若用户报线上 badcase：用 `m01-smoke.yml` 先复现，再决定是否补语料；不要直接手改 prompt 掩盖问题。
5. 任何 `app.py` 改动前先拉远端最新版，推送后提醒用户 Enzonic Redeploy。
