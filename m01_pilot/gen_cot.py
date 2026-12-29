"""CoT (short '思路:' + code) SFT data generator for NLA-M0.1-flash-preview.

Reuses the exact same procedural question generators and the v2 BPE tokenizer (so the
embedding table stays aligned with the pretrained checkpoint), and inserts a short
plan line before each assistant code block / direct answer.

Output format (tool mode):
  user: 题目: ... \n 模式: 工具。请先写一行简短思路（以“思路: ”开头，不超过 20 字），再编写 Python 代码...
  assistant: 思路: 圆面积=πr²，π取3.14。
```python
...
```
  tool: 输出: 314
  assistant: 答：314

Data version: m01-cot-v1
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import re
import signal

import numpy as np
from tokenizers import Tokenizer

from . import gen_data as gd
from .common import encode_conversation, answers_equal, format_tool_output, make_user_text

DATA_VERSION_COT = "m01-cot-v1"

TOOL_PROMPT = (
    "题目: {question}\n"
    "模式: 工具。请先写一行简短思路（以“思路: ”开头，不超过 20 字），再编写 Python 代码（可用 sympy）计算，"
    "用 print 打印最终结果；收到工具返回后把结果写为“答：数值”。若代码报错则修正后重试。"
)
DIRECT_PROMPT = (
    "题目: {question}\n"
    "模式: 直答。请先写一行简短思路（以“思路: ”开头，不超过 20 字），再直接心算给出最终数值，格式为“答：数值”。"
)

REPAIR_THOUGHTS = [
    "刚才代码报错，检查变量后重写。",
    "按报错修正代码再算一次。",
    "修正语法或变量名后重新计算。",
    "重新列式，确保输出正确结果。",
    "检查公式和括号，改写代码重试。",
]

# domain -> list of (regex_or_None, [thought variants])
THOUGHTS = {
    "eq": [(None, ["移项合并同类项，解出 x。", "先把常数移到右边再除以系数。", "整理方程后直接求解未知数。", "用 sympy 解这个一元一次方程。"])],
    "quad": [(None, ["整理成一元二次方程再求根。", "用求根公式解二次方程。", "移项后用 sympy 解出 x。", "先化标准形，再取符合题意的根。"])],
    "frac_work": [(None, ["把总工程量设为 1，效率和为 1/a+1/b。", "先算各自效率，再算合作时间。", "工作总量看作 1，用效率列式。", "先求每天完成几分之几，再取倒数。"])],
    "frac_meet": [(None, ["相遇时间=总路程÷速度和。", "先求速度和，再用路程除以速度。", "相对而行，用路程÷(v1+v2)。"])],
    "frac_price": [(None, ["先找单位 1，再按涨跌幅度算价格。", "原价×(1±折扣率)求现价。", "用现价÷折扣率反求原价。"])],
    "enum_legs": [(None, ["设鸡 x 只兔 y 只，按头和腿列方程。", "用头和腿的差求兔子数量。", "枚举鸡兔数量验证头腿数。"])],
    "enum_div": [(None, ["枚举范围内满足整除条件的数计数。", "找出所有符合条件的整数。", "用循环枚举并统计个数。"])],
    "enum_pairs": [(None, ["枚举整数对，检查和与积的条件。", "双循环枚举符合条件的整数对。", "按范围枚举并筛选整数对。"])],
    "circle": [
        (r"圆环|环形|圆环|环", ["圆环面积=π(R²−r²)。", "分别算外圆和内圆面积再相减。", "π取3.14，套圆环面积公式。"]),
        (r"周长|铁丝|围成|至少需要多长", ["圆周长=2πr=πd。", "用 3.14 乘直径求周长。", "先由半径或直径求圆周长。"]),
        (None, ["圆面积=πr²，π取3.14。", "先找半径，再算 π×r²。", "用 3.14 乘半径平方求面积。"]),
    ],
    "tri_area": [
        (r"高是多少|底是多少|求.*高|求.*底|对应的高是多少", ["三角形面积×2÷底=高。", "由面积逆推底或高：2S÷对应边。"]),
        (None, ["三角形面积=底×高÷2。", "找底和对应高，相乘再除以 2。", "用底乘高的一半求面积。"]),
    ],
    "trap_area": [
        (r"高是多少|上底.*是多少|下底.*是多少|求.*高", ["由梯形面积逆推高：2S÷(上底+下底)。", "面积×2÷(上底+下底)求高。"]),
        (None, ["梯形面积=(上底+下底)×高÷2。", "先加上下底，乘高再除以 2。", "套梯形面积公式计算。"]),
    ],
    "cuboid": [
        (r"无盖|没有盖", ["无盖表面积=长×宽+2×(长×高+宽×高)。", "少算一个底面，再求表面积。"]),
        (r"表面积", ["表面积=2×(ab+ac+bc)。", "算三组对面面积再乘 2。"]),
        (r"正方体", ["正方体体积=a³，表面积=6a²。", "棱长乘方求体积或表面积。"]),
        (None, ["长方体体积=长×宽×高。", "三个棱长相乘求体积。"]),
    ],
    "rect_sq_para": [
        (r"正方形", ["正方形周长=4a，面积=a²。", "边长乘方求面积，乘 4 求周长。"]),
        (r"平行四边形", ["平行四边形面积=底×高。", "底乘对应的高。"]),
        (r"长是多少|宽是多少|另一边", ["由面积除以已知边求另一边。", "面积÷已知长或宽。"]),
        (None, ["长方形面积=长×宽。", "长乘宽求面积，忽略无关数字。"]),
    ],
    "seq_nth": [
        (r"第.*项是.*第.*项是", ["公差=(后项−前项)÷项数差。", "先求公差，再求指定项。"]),
        (r"少|减|降", ["通项=首项−(n−1)×公差。", "每次减少 d，算第 n 项。"]),
        (None, ["等差数列通项 aₙ=a₁+(n−1)d。", "先确认首项和公差，再算第 n 项。"]),
    ],
    "seq_sum": [
        (r"末项", ["等差数列和=(首项+末项)×项数÷2。", "用首项末项平均数乘项数。"]),
        (None, ["Sₙ=n×a₁+n(n−1)d÷2。", "先求第 n 项，再用求和公式。"]),
    ],
    "seq_other": [
        (r"等比", ["等比数列通项 aₙ=a₁×qⁿ⁻¹。", "首项乘公比的 (n−1) 次方。"]),
        (r"按规律|一列数|…", ["先找相邻两项的差，再算第 n 项。", "看出是等差数列，用通项公式。"]),
        (None, ["先找规律，确定通项再计算。", "观察相邻项关系，列出公式。"]),
    ],
    "work_eng": [
        (r"几分之几|占全长|比例", ["每天完成的比例=1÷天数。", "用 1 除以完成总天数。"]),
        (r"还剩|剩下|余下", ["先算已做部分，再求剩余量。", "用总量 1 减去已完成的分率。"]),
        (r"合作|合修|同时|两队", ["合作时间=1÷效率和。", "先算各队效率，再求合作时间。"]),
        (r"多修|多完成|多.*米|差", ["差值÷分率差=总量。", "先求两队分率差，再反推总量。"]),
        (None, ["把总工程量设为 1，先算效率。", "工程问题先求效率，再列式求时间。"]),
    ],
    "alloc_ratio": [
        (r"多|差|少", ["差值÷份数差求每份，再算总量。", "按比例差反推总量。"]),
        (None, ["按比例分配：总量×份数÷总份数。", "先算总份数，再求所求份数。"]),
    ],
    "func_symbol": [(None, ["把图形换成 x、y、z，按等式链式代入。", "先由已知等式求中间量，再求目标量。", "按依赖顺序逐个求出符号的值。"])],
    "func_piecewise": [
        (r"起步价|每千米|每吨|每度|超过|阶梯|分段", ["分段计费：起步价+超出部分×单价。", "按阈值分段计算后相加。"]),
        (None, ["先判断落在哪个区间，再代入对应公式。", "分段列式，求和得总费用。"]),
    ],
    "func_eval": [(None, ["把 x 值代入函数式求值。", "先化简解析式，再代入计算。", "用 sympy 代入 x 求 f(x)。"])],
    "func_blank": [(None, ["把方框设为 x，列方程求解。", "设未知数为 x，解方程求值。", "根据等式列方程，用 sympy 解出 x。"])],
    "word_basic": [
        (r"千米|速度|行驶|相遇|小时", ["路程=速度×时间，先找对应量。", "行程问题用路程÷速度求时间。"]),
        (r"元|单价|总价|买|售价|进价", ["总价=单价×数量。", "先找单价和数量再相乘。"]),
        (r"几分之几|分数|剩下|余下", ["先找单位 1，再按分率计算。", "用总量乘对应分率求部分。"]),
        (r"%|百分", ["部分÷整体×100%求百分比。", "先找单位 1，再算百分率。"]),
        (r"答对|答错|得分|鸡|兔|竞赛", ["设答对 x 题，按得分列方程。", "设未知数，列方程求解。"]),
        (None, ["先找数量关系，再列式计算。", "读清条件，忽略无关数字后列式。"]),
    ],
}


def make_thought(question: str, domain: str, rng: random.Random) -> str:
    rules = THOUGHTS.get(domain)
    if not rules:
        return "先找数量关系，再列式计算。"
    for pat, variants in rules:
        if pat is None or re.search(pat, question):
            return rng.choice(variants)
    return rng.choice(rules[-1][1])


def build_cot_conversation(seed: int, force_domain=None, heldout: bool = False):
    rng = random.Random(seed)
    if force_domain is not None:
        gen = gd.GENERATORS[force_domain]
    else:
        gen = rng.choices(gd.GENERATORS, weights=gd.GEN_WEIGHTS, k=1)[0]
    question, code, bugs, gold, domain = gen(rng, heldout)
    stdout, stderr, rc, timed_out = gd.run_inprocess(code)
    assert rc == 0 and not timed_out, f"template code failed: {code}\n{stderr}"
    stdout_clean = stdout.strip()
    assert answers_equal(f"答：{stdout_clean}", gold), f"gold mismatch: {stdout_clean} vs {gold}"

    mode_roll = rng.random()
    use_tool = mode_roll < 0.90
    do_repair = use_tool and bool(bugs) and rng.random() < 0.15
    thought = make_thought(question, domain, rng)
    ans_txt = f"答：{stdout_clean}"

    if not use_tool:
        user_txt = DIRECT_PROMPT.format(question=question)
        segs = [("user", user_txt), ("assistant", f"思路: {thought}\n{ans_txt}")]
        return segs, {"domain": domain, "mode": "direct", "gold": gold, "question": question, "thought": thought}

    user_txt = TOOL_PROMPT.format(question=question)
    code_block = f"```python\n{code}\n```"
    if do_repair and bugs:
        bcode = rng.choice(bugs)
        _, err_b, rc_b, to_b = gd.run_inprocess(bcode)
        if rc_b != 0 or to_b:
            if rng.random() < 0.20:
                fb_err = "运行错误: ValueError: 结果与题意不符"
            else:
                fb_err = format_tool_output("", err_b, 1 if rc_b != 0 else -1, timed_out=to_b)
            fb_ok = format_tool_output(stdout, "", 0)
            rthought = rng.choice(REPAIR_THOUGHTS)
            segs = [
                ("user", user_txt),
                ("assistant", f"思路: {thought}\n```python\n{bcode}\n```"),
                ("tool", fb_err),
                ("assistant", f"思路: {rthought}\n{code_block}"),
                ("tool", fb_ok),
                ("assistant", ans_txt),
            ]
            return segs, {"domain": domain, "mode": "repair", "gold": gold, "question": question, "thought": thought}

    fb_ok = format_tool_output(stdout, "", 0)
    segs = [
        ("user", user_txt),
        ("assistant", f"思路: {thought}\n{code_block}"),
        ("tool", fb_ok),
        ("assistant", ans_txt),
    ]
    return segs, {"domain": domain, "mode": "tool", "gold": gold, "question": question, "thought": thought}


WORKER_TOK = None


def _worker_init(tok_path: str):
    global WORKER_TOK
    WORKER_TOK = Tokenizer.from_file(tok_path)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)


def _worker_pack(task):
    start_idx, n_tasks, base_seed, max_len, seq_len = task
    ids_blocks, mask_blocks = [], []
    buf_ids, buf_mask = [], []
    stats = {"n_samples": 0, "skipped_long": 0, "tool": 0, "repair": 0, "direct": 0, "loss_tokens": 0}
    for i in range(start_idx, start_idx + n_tasks):
        seed = (base_seed + i * 1000003) & 0x7FFFFFFF
        segs, meta = build_cot_conversation(seed)
        enc = encode_conversation(WORKER_TOK, segs, max_len=max_len)
        stats["n_samples"] += 1
        stats[meta["mode"]] = stats.get(meta["mode"], 0) + 1
        if enc is None:
            stats["skipped_long"] += 1
            continue
        ids, mask = enc
        stats["loss_tokens"] += sum(mask)
        buf_ids.extend(ids)
        buf_mask.extend(mask)
        while len(buf_ids) >= seq_len:
            ids_blocks.append(np.asarray(buf_ids[:seq_len], dtype=np.uint16))
            mask_blocks.append(np.asarray(buf_mask[:seq_len], dtype=np.uint8))
            buf_ids = buf_ids[seq_len:]
            buf_mask = buf_mask[seq_len:]
    return ids_blocks, mask_blocks, stats


def generate_cot_dataset(out_dir: str, tokenizer_path: str, target_tokens: int = 40_000_000,
                         seq_len: int = 512, seed: int = 202613, num_workers: int = 4):
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(tokenizer_path)
    actual_vocab = tok.get_vocab_size()
    assert actual_vocab == 16384, f"expected v2 tokenizer vocab 16384, got {actual_vocab}"
    tok_dst = os.path.join(out_dir, "tokenizer.json")
    if os.path.abspath(tokenizer_path) != os.path.abspath(tok_dst):
        import shutil
        shutil.copyfile(tokenizer_path, tok_dst)

    ids_path = os.path.join(out_dir, "train_ids.bin")
    mask_path = os.path.join(out_dir, "train_mask.bin")
    total_written = 0
    agg = {"n_samples": 0, "skipped_long": 0, "tool": 0, "repair": 0, "direct": 0, "loss_tokens": 0}
    batch_tasks = 100
    next_start = 0
    next_log_tokens = 10_000_000
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")

    with open(ids_path, "wb") as f_ids, open(mask_path, "wb") as f_mask:
        with ctx.Pool(processes=num_workers, initializer=_worker_init, initargs=(tok_dst,)) as pool:
            try:
                while total_written < target_tokens:
                    tasks = [(next_start + k * batch_tasks, batch_tasks, seed, 512, seq_len) for k in range(num_workers)]
                    for ids_blocks, mask_blocks, st in pool.imap_unordered(_worker_pack, tasks):
                        next_start += num_workers * batch_tasks
                        for arr_i, arr_m in zip(ids_blocks, mask_blocks):
                            arr_i.tofile(f_ids)
                            arr_m.tofile(f_mask)
                            total_written += int(arr_i.size)
                        for k in agg:
                            agg[k] += st.get(k, 0)
                        if total_written >= next_log_tokens:
                            print(f"[gen-cot] tokens written ~{total_written/1e6:.1f}M / {target_tokens/1e6:.1f}M", flush=True)
                            next_log_tokens += 10_000_000
                        if total_written >= target_tokens:
                            break
            finally:
                pool.terminate()
                pool.join()

    f_size_check = os.path.getsize(ids_path) // 2
    num_blocks = f_size_check // seq_len
    manifest = {
        "data_version": DATA_VERSION_COT,
        "vocab_size": actual_vocab,
        "seq_len": seq_len,
        "num_blocks": num_blocks,
        "total_tokens": int(f_size_check),
        "stats": agg,
        "seed": seed,
        "format": "cot_thought_line",
    }
    with open(os.path.join(out_dir, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # small sample file for local sanity/eval
    samples = []
    for j in range(200):
        segs, meta = build_cot_conversation(900000 + j * 7919)
        samples.append({"id": f"cot-{j}", "domain": meta["domain"], "mode": meta["mode"],
                        "question": meta["question"], "gold": meta["gold"], "thought": meta["thought"]})
    with open(os.path.join(out_dir, "cot_samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    print(f"[gen-cot] Done. stats={json.dumps(agg)}", flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="/tmp/m01cot")
    p.add_argument("--tokenizer_path", required=True)
    p.add_argument("--target_tokens", type=int, default=40_000_000)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--seed", type=int, default=202613)
    p.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 4)))
    args = p.parse_args()
    generate_cot_dataset(args.out_dir, args.tokenizer_path, args.target_tokens, args.seq_len, args.seed, args.workers)


if __name__ == "__main__":
    main()
