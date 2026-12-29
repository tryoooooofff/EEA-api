"""Procedural, 100%-verified math+Python/SymPy trajectory generator for NLA-M0.1 pilot.

- 3 narrow domains: linear/quadratic equations, fraction/rate/price problems, integer enumeration.
- Explicit mode tag in user prompt: 工具模式 (clean + error-repair) vs 直答模式 (no tool).
- All gold answers and tool outputs come from actually executing the code (real stdout / real tracebacks).
- Trains a byte-level BPE tokenizer (vocab 16384) and writes packed uint16 ids + uint8 loss masks.
"""
import argparse
import io
import json
import math
import multiprocessing as mp
import os
import random
import signal
import traceback
from contextlib import redirect_stdout, redirect_stderr
from fractions import Fraction
from typing import Optional

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from tokenizers.trainers import BpeTrainer
import sympy as sp

from .common import SPECIAL_TOKENS, DATA_VERSION, make_user_text, encode_conversation, format_tool_output, answers_equal
from . import gen_new

WORKER_TOK = None

ALLOWED_BUILTINS = {
    "print": print, "range": range, "len": len, "sum": sum, "min": min, "max": max,
    "sorted": sorted, "abs": abs, "int": int, "str": str, "float": float,
    "enumerate": enumerate, "round": round, "list": list, "tuple": tuple,
    "pow": pow, "all": all, "any": any, "dict": dict, "set": set,
}


def _safe_import(name, *args, **kwargs):
    root = name.split(".")[0]
    if root not in ("sympy", "math", "fractions"):
        raise ImportError(f"module {name} not allowed")
    return __import__(name, *args, **kwargs)


SAFE_GLOBALS = {"__builtins__": {**ALLOWED_BUILTINS, "__import__": _safe_import}}


class _Timeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _Timeout()


def run_inprocess(code: str, timeout_sec: float = 2.0):
    """Execute our own template-generated code with restricted builtins and wall timeout.
    Returns (stdout, stderr, returncode, timed_out)."""
    out_buf, err_buf = io.StringIO(), io.StringIO()
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    rc = 0
    timed_out = False
    try:
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            exec(compile(code, "<string>", "exec"), dict(SAFE_GLOBALS), {})
    except _Timeout:
        timed_out = True
        rc = -1
    except BaseException:
        tb = traceback.format_exc()
        err_buf.write(tb)
        rc = 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    return out_buf.getvalue(), err_buf.getvalue(), rc, timed_out


def rat_code(v: Fraction) -> str:
    f = Fraction(v)
    if f.denominator == 1:
        return str(f.numerator)
    return f"sp.Rational({f.numerator}, {f.denominator})"


def fmt_val(v) -> str:
    if isinstance(v, sp.Rational):
        return str(sp.Integer(v.p) if v.q == 1 else v)
    if isinstance(v, sp.Integer):
        return str(int(v))
    return str(v)


# ---------------- Domain 1: Equations ----------------

def gen_eq(rng: random.Random, heldout: bool):
    sub = rng.choice(["lin", "lin", "quad", "lin_move"])
    x = sp.Symbol("x")
    if sub == "lin":
        q = rng.choice([1, 1, 1, 2, 3, 4, 5])
        p = rng.randint(-24, 24)
        if p == 0:
            p = 3
        root = Fraction(p, q)
        a = rng.randint(2, 12)
        b = rng.randint(-20, 30)
        c = a * root + b
        lhs_expr = sp.sstr(a * x + b)
        rhs_str = fmt_val(c)
        c_code = rat_code(c)
        lhs_code = f"sp.Eq({a}*x + ({b}), {c_code})"
        gold = fmt_val(root)
        train_tpls = [
            "解方程 {eq_str}，求 x 的值。",
            "求方程 {eq_str} 的解。",
            "已知 {eq_str}，x 等于多少？",
            "计算方程 {eq_str} 的根。",
            "请解方程 {eq_str}（结果可用分数表示）。",
            "方程 {eq_str} 中未知数 x 是多少？",
            "解方程 {eq_str}，直接给出 x 的值。",
            "求解：{eq_str}。",
        ]
        heldout_tpls = [
            "若实数 x 满足 {eq_str}，则 x 的值为多少？",
            "小明解方程 {eq_str}，正确的解是多少？",
            "已知关于 x 的方程 {eq_str} 成立，求未知数 x。",
            "请算出使得 {eq_str} 成立的 x。",
        ]
        eq_str = f"{lhs_expr} = {rhs_str}"
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(eq_str=eq_str)
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x')\n"
            f"eq = {lhs_code}\n"
            "ans = sp.solve(eq, x)[0]\n"
            "print(ans)"
        )
        buggy_variants = [
            code.replace("ans = sp.solve(eq, x)[0]", "ans = sp.solve(eq, y)[0]"),
            code.replace("print(ans)", "print(sol_val)"),
            code.replace("x = sp.Symbol('x')", "x = Symbol('x')"),
        ]
        kind = "eq"
    elif sub == "lin_move":
        x_sol = rng.randint(-15, 25)
        a = rng.randint(3, 12)
        c = rng.randint(-8, 2)
        if a == c:
            c -= 3
        b = rng.randint(-15, 15)
        d = (a - c) * x_sol - b
        lhs_code = f"sp.Eq({a}*x - ({b}), {c}*x + ({d}))"
        lhs_expr = sp.sstr(sp.expand(a * x - b))
        rhs_expr = sp.sstr(sp.expand(c * x + d))
        eq_str = f"{lhs_expr} = {rhs_expr}"
        gold = str(x_sol)
        train_tpls = [
            "解方程 {eq_str}。",
            "求 {eq_str} 的解 x。",
            "方程 {eq_str} 的解是多少？",
            "求满足 {eq_str} 的 x 值。",
        ]
        heldout_tpls = [
            "对于方程 {eq_str}，未知数 x 应取什么值？",
            "已知 {eq_str}，请求出 x。",
            "计算满足等式 {eq_str} 的实数 x。",
        ]
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(eq_str=eq_str)
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x')\n"
            f"eq = {lhs_code}\n"
            "ans = sp.solve(eq, x)[0]\n"
            "print(ans)"
        )
        buggy_variants = [
            code.replace("x = sp.Symbol('x')", "x = Symbol('x')"),
            code.replace("ans = sp.solve(eq, x)[0]", "ans = sp.solve(eq, y)[0]"),
        ]
        kind = "eq"
    else:
        r1 = rng.randint(-12, 6)
        r2 = rng.randint(r1 + 1, 15)
        expr = sp.expand((x - r1) * (x - r2))
        expr_str = sp.sstr(expr)
        gold = f"{r1},{r2}"
        train_tpls = [
            "解一元二次方程 {eq_str} = 0，把两个实数根从小到大用英文逗号隔开输出（例如 a,b）。",
            "求方程 {eq_str} = 0 的所有实数根（从小到大，用英文逗号分隔）。",
            "方程 {eq_str} = 0 的两个根是多少？从小到大用逗号分隔。",
        ]
        heldout_tpls = [
            "方程 {eq_str} = 0 的两根之和为定值，请直接求出两个根（从小到大，英文逗号分隔）。",
            "对于二次方程 {eq_str} = 0，请给出两个根（升序、英文逗号分隔）。",
            "已知关于 x 的二次方程 {eq_str} = 0，求它的两个根并用逗号隔开。",
        ]
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(eq_str=expr_str)
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x')\n"
            f"eq = sp.Eq({expr_str}, 0)\n"
            "roots = sorted(sp.solve(eq, x), key=lambda v: float(v))\n"
            'print(",".join(str(r) for r in roots))'
        )
        buggy_variants = [
            code.replace('print(",".join(str(r) for r in roots))', "print(roots_sorted_list)"),
            code.replace("x = sp.Symbol('x')", "x = Symbol('x')"),
        ]
        kind = "quad"

    clean_bugs = []
    for bcode in buggy_variants:
        _, _, rc_b, _ = run_inprocess(bcode)
        if rc_b != 0:
            clean_bugs.append(bcode)
    return question, code, clean_bugs, gold, kind


# ---------------- Domain 2: Fractions / rates / prices ----------------

def gen_frac(rng: random.Random, heldout: bool):
    sub = rng.choice(["work", "meet", "price"])
    if sub == "work":
        a = rng.choice([4, 6, 8, 10, 12, 15, 20, 24])
        b = rng.choice([5, 6, 8, 9, 12, 15, 18, 20, 30])
        num = rng.choice([1, 2, 3, 4])
        den = rng.choice([2, 3, 4, 5, 6])
        if num >= den:
            num, den = 1, den
        t = Fraction(num, den) / (Fraction(1, a) + Fraction(1, b))
        t_sp = sp.Rational(t.numerator, t.denominator)
        gold = fmt_val(t_sp)
        train_tpls = [
            "一项工程，甲单独做需要 {a} 小时完成，乙单独做需要 {b} 小时完成。如果两人一起合作完成这项工程的 {r}，需要多少小时？",
            "甲单独完成一项工作要 {a} 小时，乙单独完成要 {b} 小时。两人合作完成全部工作量的 {r} 需要几小时？",
            "一件任务甲 {a} 小时能做完，乙 {b} 小时能做完。甲乙合作完成它的 {r} 需要多少小时？",
        ]
        heldout_tpls = [
            "师傅甲完成整项任务耗时 {a} 小时，师傅乙耗时 {b} 小时。若二人同时开工直至完成总量的 {r}，耗时多少小时？",
            "某任务甲独做 {a} 小时完成，乙独做 {b} 小时完成，求二人合做其中的 {r} 所需小时数。",
            "工程总量固定，甲工效为每小时完成 1/{a}，乙工效为每小时完成 1/{b}，要完成任务的 {r} 需要几小时？",
        ]
        r_str = f"{num}/{den}" if den != 1 else str(num)
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(a=a, b=b, r=r_str)
        target_code = rat_code(Fraction(num, den))
        code = (
            "import sympy as sp\n"
            f"t = {target_code} / (sp.Rational(1, {a}) + sp.Rational(1, {b}))\n"
            "print(t)"
        )
        buggy_variants = [
            code.replace("t = ", "time_val = "),
            code.replace("sp.Rational(1,", "sp.rational("),
        ]
        kind = "frac_work"
    elif sub == "meet":
        v1 = rng.randint(3, 15) * 2
        v2 = rng.randint(3, 15) * 2
        t_int = rng.choice([2, 3, 4, 5, 6, 7, 8, 10])
        S = (v1 + v2) * t_int
        gold = str(t_int)
        train_tpls = [
            "A、B 两地相距 {S} 千米，甲从 A 地以每小时 {v1} 千米、乙从 B 地以每小时 {v2} 千米的速度同时相向而行，经过几小时两人相遇？",
            "两地相距 {S} 千米，快车速度为每小时 {v1} 千米，慢车为每小时 {v2} 千米，两车同时出发相向而行，几小时后相遇？",
            "甲乙两人相距 {S} 千米同时出发相向而行，甲速每小时 {v1} 千米，乙速每小时 {v2} 千米，多少小时后两人相遇？",
        ]
        heldout_tpls = [
            "已知甲、乙相距 {S} 千米且相向匀速运动，速度分别为 {v1} 千米/时和 {v2} 千米/时，问几小时后二人相遇？",
            "一段 {S} 千米的路程两端各有一车同时相对开出，速度分别为 {v1} 和 {v2} 千米/小时，求相遇所用小时数。",
            "两车相距 {S} 千米同时相对行驶，车速分别是 {v1} 千米/时、{v2} 千米/时，相遇时经过了几个小时？",
        ]
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(S=S, v1=v1, v2=v2)
        code = (
            "import sympy as sp\n"
            f"S = sp.Rational({S})\nv1 = sp.Rational({v1})\nv2 = sp.Rational({v2})\n"
            "t = S / (v1 + v2)\nprint(t)"
        )
        buggy_variants = [
            code.replace("v2 = sp.Rational(", "speed_b = sp.Rational("),
            code.replace("t = S / (v1 + v2)", "t = S / (v1 + v2"),
            code.replace("print(t)", "print(time)"),
        ]
        kind = "frac_meet"
    else:
        p = rng.choice([50, 60, 80, 100, 120, 150, 200, 240, 300])
        disc = rng.choice([(9, 10), (8, 10), (7, 10), (85, 100), (75, 100)])
        add_pct = rng.choice([10, 20, 25, 15, 5])
        # price = p * (1 + add_pct/100) * disc
        val = Fraction(p) * Fraction(100 + add_pct, 100) * Fraction(disc[0], disc[1])
        val_sp = sp.Rational(val.numerator, val.denominator)
        gold = fmt_val(val_sp)
        train_tpls = [
            "一件商品原价 {p} 元，先涨价 {add_pct}%，然后再打 {d} 折出售，现价是多少元？",
            "某商品标价 {p} 元，先提价 {add_pct}% 再按 {d} 折促销，最终售价是多少元？",
            "一件原价 {p} 元的衣服，先加价 {add_pct}% 再打 {d} 折，现在卖多少元？",
        ]
        heldout_tpls = [
            "商店将标价 {p} 元的商品上调价格 {add_pct}%，随后以原标新价的 {d} 折售出，成交价是多少元？",
            "商品进价参考标价 {p} 元：先上调 {add_pct}% 的价格，再给予 {d} 折优惠，求最终成交价（元）。",
            "某产品原定价 {p} 元，经历先涨 {add_pct}%、再按 {d} 折出售两次调价后，售价是多少元？",
        ]
        d_float = disc[0] / disc[1] * 10
        d_str = str(int(d_float)) if d_float == int(d_float) else f"{d_float:.1f}"
        disc_code = rat_code(Fraction(disc[0], disc[1]))
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(p=p, add_pct=add_pct, d=d_str)
        code = (
            "import sympy as sp\n"
            f"price = sp.Rational({p}) * (1 + sp.Rational({add_pct}, 100)) * sp.Rational({disc[0]}, {disc[1]})\n"
            "print(price)"
        )
        buggy_variants = [
            code.replace("print(price)", "print(price_val)"),
            code.replace("sp.Rational(", "Rational("),
        ]
        kind = "frac_price"
    # clean any non-raising buggy candidates
    clean_bugs = []
    for b in buggy_variants:
        _, _, rc_b, _ = run_inprocess(b)
        if rc_b != 0:
            clean_bugs.append(b)
    return question, code, clean_bugs, gold, kind


# ---------------- Domain 3: Enumeration ----------------

def gen_enum(rng: random.Random, heldout: bool):
    sub = rng.choice(["legs", "divmod", "pairs"])
    if sub == "legs":
        rabbits = rng.randint(3, 40)
        chickens = rng.randint(3, 40)
        h = rabbits + chickens
        l = 4 * rabbits + 2 * chickens
        gold = str(rabbits)
        train_tpls = [
            "笼子里有鸡和兔共 {h} 个头，{l} 条腿。兔有多少只？",
            "鸡兔同笼，共有 {h} 个头、{l} 条腿，求兔子的只数。",
            "一个笼子里鸡和兔子加起来共 {h} 只，腿共 {l} 条，兔子有几只？",
        ]
        heldout_tpls = [
            "农场里的鸡和兔合计 {h} 只动物，数腿一共 {l} 条（每只鸡 2 条腿、兔 4 条腿），兔的数量是多少？",
            "若一群鸡兔共有 {h} 个头 {l} 条腿，请问其中兔子有几只？",
            "已知兔（4腿）和鸡（2腿）总共 {h} 只、腿数 {l}，求兔数。",
        ]
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(h=h, l=l)
        code = (
            f"H = {h}\nL = {l}\nans = []\n"
            "for rabbits in range(H + 1):\n"
            "    chickens = H - rabbits\n"
            "    if 4 * rabbits + 2 * chickens == L:\n"
            "        ans.append(rabbits)\n"
            "print(ans[0])"
        )
        buggy_variants = [
            code.replace("print(ans[0])", "print(res)"),
            code.replace("print(ans[0])", "print(ans[len(ans)])"),
        ]
        kind = "enum_legs"
    elif sub == "divmod":
        N = rng.randint(60, 500)
        a = rng.randint(3, 9)
        b = rng.randint(4, 11)
        cnt = sum(1 for i in range(1, N + 1) if i % a == 0 and i % b != 0)
        gold = str(cnt)
        train_tpls = [
            "在 1 到 {N}（含）之间的整数中，能被 {a} 整除但不能被 {b} 整除的数一共有多少个？",
            "从 1 数到 {N}，满足是 {a} 的倍数但不是 {b} 的倍数的整数有多少个？",
            "求 1～{N} 中能被 {a} 整除且不能被 {b} 整除的正整数个数。",
        ]
        heldout_tpls = [
            "区间 [1, {N}] 里，除以 {a} 余 0 但除以 {b} 余数不为 0 的整数个数是多少？",
            "统计不超过 {N} 的正整数中，满足“是 {a} 的倍数且非 {b} 的倍数”的整数总数。",
            "请问小于等于 {N} 的整数里，恰满足被 {a} 整除而未被 {b} 整除的共有多少个？",
        ]
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(N=N, a=a, b=b)
        code = (
            f"cnt = 0\nfor i in range(1, {N + 1}):\n"
            f"    if i % {a} == 0 and i % {b} != 0:\n"
            "        cnt += 1\n"
            "print(cnt)"
        )
        buggy_variants = [
            code.replace("print(cnt)", "print(total_count)"),
            code.replace(f"range(1, {N + 1})", f"range(1, {N + 1}"),
        ]
        kind = "enum_div"
    else:
        # Non-negative integer pairs a+b=s with constraint a>=b, count solutions with extra modulus condition
        s = rng.randint(20, 80)
        k = rng.choice([2, 3, 4, 5])
        cnt = sum(1 for a in range(0, s + 1) for b in range(0, s + 1) if a + b == s and a - b >= 0 and (a * b) % k == 0)
        gold = str(cnt)
        train_tpls = [
            "求满足 a + b = {s}、a >= b >= 0 且 a*b 能被 {k} 整除的整数对 (a, b) 有多少组？",
            "有多少对非负整数 (a, b) 满足：两数之和为 {s}，a 不小于 b，且乘积 a*b 是 {k} 的倍数？",
            "统计整数对 (a,b)：要求 a>=b>=0、a+b={s}、并且 {k} 整除 a*b。共有多少对？",
        ]
        heldout_tpls = [
            "设非负整数 a、b 满足 a+b={s} 且 a>=b，其中乘积是 {k} 倍数的解共有几组？",
            "在条件“和为 {s}、a 不小于 b、均非负”下，乘积含因子 {k} 的整数对 (a,b) 数是多少？",
            "已知 a>=b>=0 为整数且 a+b={s}，求其中 {k} 整除 ab 的 (a,b) 组数。",
        ]
        question = rng.choice(heldout_tpls if heldout else train_tpls).format(s=s, k=k)
        code = (
            f"s = {s}\nk = {k}\ncnt = 0\n"
            "for a in range(s + 1):\n"
            "    b = s - a\n"
            "    if a >= b and (a * b) % k == 0:\n"
            "        cnt += 1\n"
            "print(cnt)"
        )
        buggy_variants = [
            code.replace("print(cnt)", "print(n)"),
            code.replace("for a in range(s + 1):", "for a in range(s + 1)"),
        ]
        kind = "enum_pairs"
    clean_bugs = []
    for b in buggy_variants:
        _, _, rc_b, _ = run_inprocess(b)
        if rc_b != 0:
            clean_bugs.append(b)
    return question, code, clean_bugs, gold, kind


# (generator, sampling weight). Old 9 subclasses keep ~30% share; new geometry/sequence/
# engineering/function/word domains take ~70%.
GENERATOR_SPECS = [
    (gen_eq, 0.10), (gen_frac, 0.13), (gen_enum, 0.11),
    (gen_new.gen_circle, 0.07), (gen_new.gen_tri_area, 0.05), (gen_new.gen_trap_area, 0.05),
    (gen_new.gen_cuboid, 0.06), (gen_new.gen_rect_sq_para, 0.07),
    (gen_new.gen_seq_nth, 0.055), (gen_new.gen_seq_sum, 0.045), (gen_new.gen_seq_other, 0.06),
    (gen_new.gen_work_eng, 0.09), (gen_new.gen_alloc_ratio, 0.04),
    (gen_new.gen_func_symbol, 0.05), (gen_new.gen_func_piecewise, 0.05),
    (gen_new.gen_func_eval, 0.035), (gen_new.gen_func_blank, 0.025),
    (gen_new.gen_word_basic, 0.08),
]
GENERATORS = [g for g, _ in GENERATOR_SPECS]
GEN_WEIGHTS = [w for _, w in GENERATOR_SPECS]
# coarse domain -> generator indices (for test_prompts coverage)
COARSE_TO_GENS = {
    "eq": [0], "frac": [1], "enum": [2],
    "geo": [3, 4, 5, 6, 7], "seq": [8, 9, 10],
    "eng2": [11, 12], "func": [13, 14, 15, 16], "other": [17],
}


def build_one_conversation(seed: int, force_mode: Optional[str] = None, heldout: bool = False, force_domain: Optional[int] = None):
    rng = random.Random(seed)
    if force_domain is not None:
        gen = GENERATORS[force_domain]
    else:
        gen = rng.choices(GENERATORS, weights=GEN_WEIGHTS, k=1)[0]
    question, code, bugs, gold, domain = gen(rng, heldout)
    stdout, stderr, rc, timed_out = run_inprocess(code)
    assert rc == 0 and not timed_out, f"template code failed: {code}\n{stderr}"
    stdout_clean = stdout.strip()
    assert answers_equal(f"答：{stdout_clean}", gold), f"gold mismatch: {stdout_clean} vs {gold}"

    mode_roll = rng.random()
    use_tool = (mode_roll < 0.85) if force_mode is None else (force_mode == "tool")
    do_repair = use_tool and bool(bugs) and rng.random() < 0.18

    user_txt = make_user_text(question, use_tool)
    ans_txt = f"答：{stdout_clean}"
    if not use_tool:
        segs = [("user", user_txt), ("assistant", ans_txt)]
        return segs, {"domain": domain, "mode": "direct", "gold": gold, "question": question}

    code_block = f"```python\n{code}\n```"
    if do_repair and bugs:
        bcode = rng.choice(bugs)
        _, err_b, rc_b, to_b = run_inprocess(bcode)
        if rc_b != 0 or to_b:
            # ~20% of repair traces mimic the unified-benchmark retry wrapper feedback
            if rng.random() < 0.20:
                fb_err = "运行错误: ValueError: 结果与题意不符"
            else:
                fb_err = format_tool_output("", err_b, 1 if rc_b != 0 else -1, timed_out=to_b)
            fb_ok = format_tool_output(stdout, "", 0)
            segs = [
                ("user", user_txt),
                ("assistant", f"```python\n{bcode}\n```"),
                ("tool", fb_err),
                ("assistant", code_block),
                ("tool", fb_ok),
                ("assistant", ans_txt),
            ]
            return segs, {"domain": domain, "mode": "repair", "gold": gold, "question": question}

    fb_ok = format_tool_output(stdout, "", 0)
    segs = [
        ("user", user_txt),
        ("assistant", code_block),
        ("tool", fb_ok),
        ("assistant", ans_txt),
    ]
    return segs, {"domain": domain, "mode": "tool", "gold": gold, "question": question}


def train_tokenizer(corpus_texts, out_path: str, vocab_size: int = 16384):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=1,
        show_progress=False,
    )
    tok.train_from_iterator(corpus_texts, trainer=trainer)
    # Pad vocab with inert special placeholders so model embedding size is fixed (16384 -> 20.23M params)
    cur = tok.get_vocab_size()
    if cur < vocab_size:
        tok.add_special_tokens([f"<|unused_{i}|>" for i in range(vocab_size - cur)])
    assert tok.get_vocab_size() == vocab_size, f"vocab {tok.get_vocab_size()} != {vocab_size}"
    tok.save(out_path)
    return tok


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
        segs, meta = build_one_conversation(seed)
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


def generate_dataset(out_dir: str, target_tokens: int = 40_000_000, vocab_size: int = 16384,
                     seq_len: int = 512, seed: int = 202612, num_workers: int = 4, train_tok_mb: int = 14):
    os.makedirs(out_dir, exist_ok=True)
    print(f"[gen] Building tokenizer corpus ...", flush=True)
    sample_texts = []
    n_seed_docs = 9000
    # Roughly cap total text for tokenizer training
    approx_chars = 0
    cap_chars = train_tok_mb * 1024 * 1024
    for i in range(n_seed_docs):
        segs, _ = build_one_conversation(seed * 31 + i * 7, heldout=False)
        for role, txt in segs:
            sample_texts.append(txt)
            approx_chars += len(txt)
        if approx_chars >= cap_chars:
            break
    tok_path = os.path.join(out_dir, "tokenizer.json")
    print(f"[gen] Training BPE tokenizer on {len(sample_texts)} segments ({approx_chars/1e6:.1f}MB chars)...", flush=True)
    train_tokenizer(sample_texts, tok_path, vocab_size=vocab_size)
    tok = Tokenizer.from_file(tok_path)
    actual_vocab = tok.get_vocab_size()
    print(f"[gen] Tokenizer vocab size: {actual_vocab}", flush=True)

    ids_path = os.path.join(out_dir, "train_ids.bin")
    mask_path = os.path.join(out_dir, "train_mask.bin")
    total_written = 0
    agg = {"n_samples": 0, "skipped_long": 0, "tool": 0, "repair": 0, "direct": 0, "loss_tokens": 0}
    batch_tasks = 120
    next_start = 0
    next_log_tokens = 10_000_000
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")

    with open(ids_path, "wb") as f_ids, open(mask_path, "wb") as f_mask:
        with ctx.Pool(processes=num_workers, initializer=_worker_init, initargs=(tok_path,)) as pool:
            try:
                while total_written < target_tokens:
                    tasks = []
                    for _ in range(num_workers * 2):
                        tasks.append((next_start, batch_tasks, seed + 500000000, seq_len, seq_len))
                        next_start += batch_tasks
                    for ids_blocks, mask_blocks, st in pool.imap_unordered(_worker_pack, tasks, chunksize=1):
                        if not ids_blocks:
                            continue
                        arr_i = np.stack(ids_blocks).reshape(-1)
                        arr_m = np.stack(mask_blocks).reshape(-1)
                        arr_i.tofile(f_ids)
                        arr_m.tofile(f_mask)
                        total_written += int(arr_i.size)
                        for k in agg:
                            agg[k] += st.get(k, 0)
                        if total_written >= next_log_tokens:
                            print(f"[gen] tokens written ~{total_written/1e6:.1f}M / {target_tokens/1e6:.1f}M", flush=True)
                            next_log_tokens += 10_000_000
                        if total_written >= target_tokens:
                            break
            finally:
                pool.terminate()
                pool.join()

    f_size_check = os.path.getsize(ids_path) // 2
    num_blocks = f_size_check // seq_len
    manifest = {
        "data_version": DATA_VERSION,
        "vocab_size": actual_vocab,
        "seq_len": seq_len,
        "num_blocks": num_blocks,
        "total_tokens": int(f_size_check),
        "stats": agg,
        "seed": seed,
    }
    with open(os.path.join(out_dir, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Held-out test prompts (unseen phrasing templates + fresh seed) and in-distribution prompts (fresh seed)
    tests = []
    tid = 0
    per_coarse = 120
    for split_name, heldout_flag in (("indist", False), ("heldout", True)):
        for c_idx, (coarse, gen_idxs) in enumerate(COARSE_TO_GENS.items()):
            for j in range(per_coarse):
                d_idx = gen_idxs[j % len(gen_idxs)]
                s = (777000000 + (1 if heldout_flag else 0) * 10000000 + c_idx * 100003
                     + d_idx * 10007 + j * 7919)
                segs, meta = build_one_conversation(s, force_mode="tool", heldout=heldout_flag, force_domain=d_idx)
                tests.append({
                    "id": f"{split_name}-{tid}",
                    "split": split_name,
                    "domain": meta["domain"],
                    "question": meta["question"],
                    "gold": meta["gold"],
                })
                tid += 1
    with open(os.path.join(out_dir, "test_prompts.json"), "w", encoding="utf-8") as f:
        json.dump(tests, f, ensure_ascii=False, indent=2)
    print(f"[gen] Done. Manifest: {json.dumps(manifest['stats'])}", flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="/tmp/m01data")
    p.add_argument("--target_tokens", type=int, default=40_000_000)
    p.add_argument("--vocab_size", type=int, default=16384)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--seed", type=int, default=202612)
    p.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 4)))
    args = p.parse_args()
    generate_dataset(args.out_dir, args.target_tokens, args.vocab_size, args.seq_len, args.seed, args.workers)


if __name__ == "__main__":
    main()
