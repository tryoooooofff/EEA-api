"""Interleaved CoT + tool SFT data generator for NLA-M0.1-flash-preview.

Teaches the model to interleave short, number-grounded thoughts with small Python/SymPy
computations over MULTIPLE tool turns, instead of always answering immediately after the
first successful tool result.

Conversation format (identical token layout to m01_pilot.common.encode_conversation):
  user:      题目: ... \n 模式: 分步工具。...
  assistant: 思路: <one-line thought about THIS step, citing question numbers or previous tool output>
             ```python
             ...
             ```
  tool:      输出: <clean number or comma-separated numbers>
  assistant: 思路: <next-step thought citing the previous stdout number>
             ```python ... ```
  tool:      输出: <clean final answer string>
  assistant: 答：<exact same string as final tool stdout>

Key invariants enforced on EVERY emitted sample:
  1. Every planned step's code is executed in the real sandbox (gen_data.run_inprocess);
     stdout must be clean numeric text (single number or comma-separated numbers) and match
     the exact target value computed independently with fractions.Fraction.
  2. Final `gold` equals the LAST tool stdout string. So the final `答：` is a copy of the
     last tool result (reusing the model's ~100% stdout-copy prior), and the existing
     `last_ok_out` fallback in app.py also works.
  3. Numeric grounding (anti `P=84` hallucination):
     - every numeric literal in step k's Python code must come from the question text,
       earlier tool outputs, or a tiny structural constant whitelist ({0,1,2,4,10,100,1000});
     - every number mentioned in a `思路:` line must likewise come from the question or
       earlier tool outputs (no uncomputed mental-math numbers hallucinated into thought).
  4. Mix includes single-step samples (~40% by default) using the ORIGINAL CoT generator
     (half with original prompt, half with the new interleaved prompt) so simple problems
     still finish in one step under either prompt.

Data version: m01-cot-interleave-v1
"""
import argparse
import ast
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import signal
from fractions import Fraction

import numpy as np
from tokenizers import Tokenizer

from . import gen_data as gd
from . import gen_cot as gc
from .common import encode_conversation, answers_equal, format_tool_output

DATA_VERSION_INTERLEAVE = "m01-cot-interleave-v1"

# New prompt mode marker "分步工具": at deployment the backend can select interleaved mode
# explicitly, while keeping single-step data on both prompts prevents forced over-stepping.
INTERLEAVE_TOOL_PROMPT = (
    "题目: {question}\n"
    "模式: 分步工具。请按需分步计算：每一步先写一行以“思路: ”开头的简短说明（结合本题或上一步结果的数字，不超过 40 字），"
    "再写 Python 代码（可用 sympy）计算当前这一步并用 print 打印结果；收到工具返回后，若还需计算就继续写下一段思路和代码，"
    "全部算完后再写“答：数值”（多个小问的答案用英文逗号分隔，与最后一次 print 一致）。若代码报错则修正后重试。"
)

STRUCTURAL_INTS = {0, 1, 2, 4, 10, 100, 1000}

REPAIR_THOUGHTS_INTER = [
    "这一步的代码报错了，修正变量或语法后重新计算这一步。",
    "刚才的计算代码运行失败，检查报错原因后重算当前这一步。",
    "代码报错中断了这一步，修好后再算当前这一步，结果不变。",
]

CLOSING_THOUGHTS_INTER = [
    "各步结果都已由工具算出并核对，汇总写出最终结果。",
    "最后一次工具输出就是题目要求的答案，直接写出结果。",
    "所有需要计算的小问都已完成，按顺序给出答案。",
]

_TUPLE_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/-?\d+)?")
_NUM_LIST_LINE_RE = re.compile(
    r"^\s*-?\d+(?:\.\d+)?(?:/-?\d+)?(?:\s*[,，]\s*-?\d+(?:\.\d+)?(?:/-?\d+)?)*\s*$"
)

WORKER_TOK = None


# ---------------------------------------------------------------------------
# Formatting / code helpers
# ---------------------------------------------------------------------------

def _frac(x) -> Fraction:
    return Fraction(x)


def lit(x) -> str:
    """Python literal expression for an exact number (int or sp.Rational)."""
    f = Fraction(x)
    if f.denominator == 1:
        return str(f.numerator)
    return f"sp.Rational({f.numerator}, {f.denominator})"


def fmt_num(x) -> str:
    """Short exact human string for thought text (int, short terminating decimal, or p/q)."""
    f = Fraction(x)
    if f.denominator == 1:
        return str(f.numerator)
    q = f.denominator
    for p in (2, 5):
        while q % p == 0:
            q //= p
    if q == 1:
        for nd in range(1, 5):
            s = f"{float(f):.{nd}f}".rstrip("0").rstrip(".")
            if Fraction(s) == f:
                return s
    return f"{f.numerator}/{f.denominator}"


def from_stdout_lit(s: str) -> str:
    """Turn a previous tool stdout number string (e.g. '20', '0.2', '5/6') into exact Python code."""
    s = s.strip()
    if "/" in s:
        a, b = s.split("/", 1)
        return f"sp.Rational({int(a)}, {int(b)})"
    if "." in s:
        return f"sp.Rational('{s}')"
    return str(int(s))


def num_code(expr: str) -> str:
    """Single numeric ans code using the exact TAIL convention from gen_new.py."""
    return "import sympy as sp\nans = " + expr + "\n" + gc.gn.TAIL.rstrip()


def multi_code(var_exprs, var_names=None) -> str:
    """Compute intermediate vars and print comma-separated clean values via SymPy str()."""
    names = var_names or ["p", "q", "r"][: len(var_exprs)]
    lines = ["import sympy as sp"]
    for name, expr in zip(names, var_exprs):
        lines.append(f"{name} = {expr}")
    printed = [f"str(sp.Rational({n}))" for n in names]
    # sp.Rational(x) normalizes decimals/exact Rationals into clean int or p/q strings
    lines.append("print(" + ' + ", " + '.join(printed) + ")")
    return "\n".join(lines)


def code_block(code: str) -> str:
    return f"```python\n{code.rstrip()}\n```"


PI_CODE = "sp.Rational('3.14')"


def _text_fracs(text: str):
    out = set()
    for m in _TUPLE_NUM_RE.findall(text or ""):
        try:
            f = Fraction(m)
            out.add(f)
            # If text contains p/q, code may write sp.Rational(p, q) with separate p and q literals
            if "/" in m:
                a, b = m.split("/", 1)
                out.add(abs(Fraction(a)))
                out.add(abs(Fraction(b)))
        except Exception:
            pass
    return out


def _code_numeric_constants(code: str):
    """Return numeric literals from AST, folding unary minus/plus (e.g. (-5) -> -5)."""
    tree = ast.parse(code)
    vals = []
    for node in ast.walk(tree):
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) \
                and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) \
                and not isinstance(node.operand.value, bool):
            v = node.operand.value
            vals.append(Fraction(str(-v if isinstance(node.op, ast.USub) else v)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            vals.append(Fraction(str(node.value)))
    return vals


def assert_grounded(question: str, thought: str, code: str, prev_tool_bodies):
    if "\n" in thought or not thought.strip():
        raise ValueError(f"thought must be a single non-empty line: {thought!r}")
    allowed = _text_fracs(question) | {Fraction(x) for x in STRUCTURAL_INTS}
    for body in prev_tool_bodies:
        if body.startswith("输出: "):
            allowed |= _text_fracs(body[len("输出: "):])
    allowed_abs = {abs(x) for x in allowed}
    for num in _text_fracs(thought):
        if num not in allowed and abs(num) not in allowed_abs:
            raise ValueError(f"ungrounded number {num} in thought {thought!r}")
    code_allowed = allowed | {Fraction(1, 10 ** 9)}  # 1e-9 tolerance in standard TAIL
    code_allowed_abs = {abs(x) for x in code_allowed}
    for num in _code_numeric_constants(code):
        if num not in code_allowed and abs(num) not in code_allowed_abs:
            raise ValueError(f"ungrounded numeric literal {num} in code {code!r}")


def _vals_close(out_s: str, expected) -> bool:
    exp_list = expected if isinstance(expected, (list, tuple)) else [expected]
    exp_f = [Fraction(e) for e in exp_list]
    out_parts = [p.strip() for p in out_s.replace("，", ",").split(",") if p.strip()]
    if len(out_parts) != len(exp_f):
        return False
    for p, e in zip(out_parts, exp_f):
        try:
            pv = Fraction(p)
        except Exception:
            return False
        # TAIL rounds finite decimals to <=4 places; relative tolerance 1e-4 matches answers_equal
        if abs(pv - e) > Fraction(1, 10000) * max(Fraction(1), abs(e)):
            return False
    return True


def _run_clean_step(question: str, thought: str, code: str, prev_bodies, expected=None):
    assert_grounded(question, thought, code, prev_bodies)
    stdout, stderr, rc, timed_out = gd.run_inprocess(code)
    if rc != 0 or timed_out:
        raise ValueError(f"planned step failed rc={rc} to={timed_out}: {code}\n{stderr}")
    out_s = stdout.strip()
    if not _NUM_LIST_LINE_RE.match(out_s):
        raise ValueError(f"non-clean numeric stdout {out_s!r} for code:\n{code}")
    if expected is not None and not _vals_close(out_s, expected):
        raise ValueError(f"step oracle mismatch: stdout={out_s!r}, expected={expected!r}, code:\n{code}")
    fb = format_tool_output(stdout, stderr, rc, timed_out)
    return out_s, fb


def _buggy_code(code: str, kind: int) -> str:
    lines = code.splitlines()
    if kind % 3 == 0:
        # undefined helper variable reference before print
        for i, ln in enumerate(lines):
            if ln.startswith("print("):
                lines.insert(i, "_tmp_check = undefined_step_val + 1")
                return "\n".join(lines)
        return code + "\n_x_bug = undefined_step_val + 1"
    elif kind % 3 == 1:
        # corrupt a numeric literal reference into an undefined symbol name
        for i in range(len(lines) - 1, -1, -1):
            m = re.search(r"\b\d+\b", lines[i]) if not lines[i].startswith("import") else None
            if m and lines[i].lstrip().startswith("ans"):
                # leave literal, reference extra undefined name cleanly
                lines.insert(i + 1 if lines[i].startswith("ans") else i, "bad_ref_name = missing_operand_zz")
                return "\n".join(lines)
        return "import sympy as sp\nbad_ref_name = missing_operand_zz\nans = 1\n" + gc.gn.TAIL.rstrip()
    else:
        # ZeroDivisionError (grounding irrelevant for buggy lines, runtime error guaranteed)
        if lines and lines[0].startswith("import"):
            return lines[0] + "\nans = 10 / 0\n" + gc.gn.TAIL.rstrip()
        return "import sympy as sp\nans = 10 / 0\n" + gc.gn.TAIL.rstrip()


# ---------------------------------------------------------------------------
# Multi-step family builders.
# Each returns (question, family_id, make_steps) where make_steps() returns a list of
# planned steps; each step is a callable(prev_outs: list[str]) -> (thought, code).
# `prev_outs` holds the ACTUAL clean stdout strings of all previous successful tool calls.
# Every family's LAST step stdout is the exact final answer string (single or comma list).
# ---------------------------------------------------------------------------

def _mk_rect_perim_area(rng: random.Random, heldout: bool):
    l = rng.randint(7, 45)
    w = rng.randint(3, l - 2)
    unit_q = rng.choice(["米", "厘米"]) if not heldout else "米"
    unit_a = "平方米" if unit_q == "米" else "平方厘米"
    pa = rng.random() < 0.5  # perimeter first or area first

    if heldout:
        if pa:
            question = rng.choice([
                f"一块长方形菜地长{l}{unit_q}、宽{w}{unit_q}，分别求出它的周长（{unit_q}）和面积（{unit_a}），按周长、面积的顺序回答。",
                f"长方形的长是 {l}{unit_q}，宽是 {w}{unit_q}。请算出它的周长和面积各是多少（先答周长，再答面积，用逗号隔开）。",
            ])
        else:
            question = rng.choice([
                f"一块长方形菜地长{l}{unit_q}、宽{w}{unit_q}，分别求出它的面积（{unit_a}）和周长（{unit_q}），按面积、周长的顺序回答。",
                f"长方形的长是 {l}{unit_q}，宽是 {w}{unit_q}。请算出它的面积和周长各是多少（先答面积，再答周长，用逗号隔开）。",
            ])
    else:
        if pa:
            question = rng.choice([
                f"一个长方形长 {l} 米，宽 {w} 米，它的周长是多少米？面积是多少平方米？",
                f"一个长方形的长为 {l} 米，宽为 {w} 米，求它的周长和面积。（周长和面积用逗号分隔）",
                f"长方形长 {l} 厘米，宽 {w} 厘米，先求周长再求面积。",
                f"已知长方形长 {l} 米、宽 {w} 米，请分别计算周长（米）和面积（平方米）。",
                f"一块长方形操场长 {l} 米、宽 {w} 米，这个操场的周长和面积分别是多少？",
            ])
        else:
            question = rng.choice([
                f"一个长方形长 {l} 米，宽 {w} 米，它的面积是多少平方米？周长是多少米？",
                f"一个长方形的长为 {l} 米，宽为 {w} 米，求它的面积和周长。（面积和周长用逗号分隔）",
                f"长方形长 {l} 厘米，宽 {w} 厘米，先求面积再求周长。",
                f"已知长方形长 {l} 米、宽 {w} 米，请分别计算面积（平方米）和周长（米）。",
            ])

    p_expr = f"2*({l}+{w})"
    a_expr = f"{l}*{w}"
    e1_name, e1_expr, e2_name, e2_expr = ("周长", p_expr, "面积", a_expr) if pa else ("面积", a_expr, "周长", p_expr)
    e1_val = Fraction(2 * (l + w) if pa else l * w)
    e2_val = Fraction(l * w if pa else 2 * (l + w))

    s1_thoughts = [
        f"要求{e1_name}，题目给了长 {l} 和宽 {w}，先用公式算出{e1_name}。",
        f"长是 {l}、宽是 {w}，第一小问求{e1_name}，直接代入{e1_name}公式计算。",
        f"先算第一小问的{e1_name}，把长 {l} 和宽 {w} 代入对应算式。",
    ]
    if heldout:
        s1_thoughts += [f"题目要求先算{e1_name}，长 {l}、宽 {w} 已知，代入公式求值。"]

    s2_thoughts_from_prev = [
        f"上一步算出{e1_name}是 {{prev}}，接着用长 {l} 和宽 {w} 计算{e2_name}。",
        f"{e1_name}已经算好（{{prev}}），现在计算第二小问的{e2_name}。",
        f"第一步结果是 {{prev}}，下一小问求{e2_name}，代入长 {l}、宽 {w}。",
    ]
    s2_pair_thoughts = [
        f"上一步算出{e1_name}是 {{prev}}，再算{e2_name}并按题目所问顺序一起输出。",
        f"已有结果 {{prev}}，把{e1_name}和刚算的{e2_name}按题目顺序一起打印。",
    ]

    use_3step = rng.random() < 0.55

    def s1(prev_outs):
        th = rng.choice(s1_thoughts)
        return th, num_code(e1_expr)

    def s2(prev_outs):
        p0 = prev_outs[0]
        if use_3step:
            th = rng.choice(s2_thoughts_from_prev).format(prev=p0)
            return th, num_code(e2_expr)
        th = rng.choice(s2_pair_thoughts).format(prev=p0)
        return th, multi_code([from_stdout_lit(p0), e2_expr])

    def s3(prev_outs):
        v1 = from_stdout_lit(prev_outs[0])
        v2 = from_stdout_lit(prev_outs[1])
        th = rng.choice([
            f"两次工具分别得到 {prev_outs[0]} 和 {prev_outs[1]}，把这两个结果按顺序打印汇总。",
            f"{e1_name}是 {prev_outs[0]}，{e2_name}是 {prev_outs[1]}，两个结果都已算出，合并输出。",
        ])
        return th, multi_code([v1, v2])

    steps = [s1, s2, s3] if use_3step else [s1, s2]
    expected = [e1_val, e2_val, [e1_val, e2_val]] if use_3step else [e1_val, [e1_val, e2_val]]
    return question, "inter_rect_2q", steps, expected


def _mk_rect_perim_to_area(rng: random.Random, heldout: bool):
    w = rng.randint(3, 15)
    l = rng.randint(w + 2, w + 25)
    P = 2 * (l + w)
    if heldout:
        question = rng.choice([
            f"一个长方形的周长是 {P} 分米，宽是 {w} 分米，它的面积是多少平方分米？",
            f"已知长方形周长 {P} 米、宽 {w} 米，求长方形的面积。",
        ])
    else:
        question = rng.choice([
            f"一个长方形的周长是 {P} 米，宽是 {w} 米，求这个长方形的面积。",
            f"已知长方形周长为 {P} 厘米，宽为 {w} 厘米，它的面积是多少平方厘米？",
            f"长方形周长 {P} 米，宽 {w} 米，面积是多少平方米？",
            f"一块长方形菜地的周长是 {P} 米，量得宽是 {w} 米，这块菜地面积有多大？",
        ])

    def s1(prev_outs):
        th = rng.choice([
            f"周长 {P} 里包含两条长和两条宽，先除以 2 再减去宽 {w} 求长。",
            f"已知周长 {P} 和宽 {w}，第一步先用半周长减去宽求出长。",
            f"长未知，先用周长 {P} 除以 2 得到一长一宽的和，再减 {w}。",
        ])
        return th, num_code(f"sp.Rational({P}, 2) - {w}")

    def s2(prev_outs):
        p = prev_outs[-1]
        th = rng.choice([
            f"上一步算出长是 {p}，再乘宽 {w} 就是长方形的面积。",
            f"长已经求出来是 {p}，代入面积公式：{p} 乘 {w}。",
            f"工具返回长为 {p}，现在用长 {p} 乘宽 {w} 计算面积。",
        ])
        return th, num_code(f"({from_stdout_lit(p)})*{w}")

    return question, "inter_rect_p2a", [s1, s2], [Fraction(l), Fraction(l * w)]


def _mk_rect_area_to_perim(rng: random.Random, heldout: bool):
    l = rng.randint(6, 25)
    w = rng.randint(2, l - 1)
    S = l * w
    if heldout:
        question = rng.choice([
            f"一个长方形的面积是 {S} 平方米，长是 {l} 米，它的周长是多少米？",
            f"长方形面积 {S} 平方厘米，长 {l} 厘米，求它的周长。",
        ])
    else:
        question = rng.choice([
            f"一个长方形的面积是 {S} 平方米，长是 {l} 米，求它的周长。",
            f"已知长方形面积为 {S} 平方厘米，长为 {l} 厘米，它的周长是多少厘米？",
            f"长方形面积 {S} 平方米、长 {l} 米，周长是多少米？",
            f"一块长方形花圃面积是 {S} 平方米，长是 {l} 米，围一圈篱笆需要多少米？",
        ])

    def s1(prev_outs):
        th = rng.choice([
            f"面积 {S} 等于长乘宽，已知长 {l}，先用面积除以长 {l} 求宽。",
            f"先求未知的宽：用面积 {S} 除以已知的长 {l}。",
            f"长是 {l}、面积是 {S}，宽等于面积除以长，先算出宽。",
        ])
        return th, num_code(f"sp.Rational({S}, {l})")

    def s2(prev_outs):
        p = prev_outs[-1]
        th = rng.choice([
            f"上一步求出宽是 {p}，用长 {l} 加宽 {p} 的和再乘 2 求周长。",
            f"宽已经算出为 {p}，现在把长和宽 {p} 相加乘 2 得到周长。",
            f"工具返回宽 {p}，下一步计算周长乘以 2。",
        ])
        return th, num_code(f"2*({l}+({from_stdout_lit(p)}))")

    return question, "inter_rect_a2p", [s1, s2], [Fraction(w), Fraction(2 * (l + w))]


def _mk_circle_ring_area(rng: random.Random, heldout: bool):
    r = rng.randint(2, 14)
    R = rng.randint(r + 2, r + 14)
    if heldout:
        question = rng.choice([
            f"一个圆环的外圆半径是 {R} 厘米，内圆半径是 {r} 厘米，圆周率取 3.14，圆环的面积是多少平方厘米？",
            f"环形跑道的外半径为 {R} 米，内半径为 {r} 米（π=3.14），求这个圆环的面积。",
        ])
    else:
        question = rng.choice([
            f"一个圆环的外半径是 {R} 厘米，内半径是 {r} 厘米，圆周率取 3.14，这个圆环的面积是多少平方厘米？",
            f"圆环外圆半径 {R} 米，内圆半径 {r} 米（π 取 3.14），求圆环面积。",
            f"一个环形花坛外半径 {R} 米、内半径 {r} 米，圆周率取 3.14，它的面积是多少平方米？",
            f"用大圆减去小圆求圆环面积：大圆半径 {R} 厘米，小圆半径 {r} 厘米，π=3.14。",
        ])
    use_diff_first = rng.random() < 0.5

    if use_diff_first:
        def s1(prev_outs):
            th = rng.choice([
                f"圆环面积等于 π 乘半径平方差，先算外半径 {R} 的平方减内半径 {r} 的平方。",
                f"先求 {R}² 与 {r}² 的差，下一步再乘圆周率 3.14 更简单。",
            ])
            # Note: squared values are expressions of given R, r (no standalone numeric constant besides 2)
            return th, num_code(f"{R}**2 - {r}**2")

        def s2(prev_outs):
            p = prev_outs[0]
            th = rng.choice([
                f"上一步算出半径平方差是 {p}，再乘圆周率 3.14 就是圆环面积。",
                f"平方差为 {p}，用 3.14 乘 {p} 即得圆环面积。",
            ])
            return th, num_code(f"sp.Rational('3.14')*({from_stdout_lit(p)})")
        diff = Fraction(R * R - r * r)
        return question, "inter_circle_ring", [s1, s2], [diff, Fraction(314, 100) * diff]

    def s1_outer(prev_outs):
        th = rng.choice([
            f"先用圆面积公式算出半径 {R} 的外圆面积，π 取 3.14。",
            f"圆环要减去内圆，第一步先算外圆面积，半径是 {R}。",
        ])
        return th, num_code(f"sp.Rational('3.14')*{R}**2")

    def s2_sub_inner(prev_outs):
        p = prev_outs[0]
        th = rng.choice([
            f"上一步算出大圆面积是 {p}，再减去半径 {r} 的小圆面积（乘 3.14）。",
            f"大圆面积是 {p}，用 {p} 减去 3.14 乘 {r} 的平方得到圆环面积。",
        ])
        return th, num_code(f"({from_stdout_lit(p)}) - sp.Rational('3.14')*{r}**2")
    outer_area = Fraction(314, 100) * R * R
    ring_area = Fraction(314, 100) * (R * R - r * r)
    return question, "inter_circle_ring", [s1_outer, s2_sub_inner], [outer_area, ring_area]


def _mk_circle_circ_area(rng: random.Random, heldout: bool):
    d_given = rng.random() < 0.4
    r = rng.randint(2, 20)
    d = 2 * r
    src = f"直径 {d}" if d_given else f"半径 {r}"
    if heldout:
        question = f"一个圆的{src}米，圆周率取 3.14，请分别求出它的周长和面积（先周长后面积，用逗号分隔）。"
    else:
        question = rng.choice([
            f"一个圆的{src}米，圆周率取 3.14，它的周长和面积分别是多少？",
            f"已知圆的{src}米，π 取 3.14，求圆的周长和面积（周长在前，面积在后）。",
            f"有一个圆，{src}，圆周率取 3.14，请计算它的周长和面积。",
        ])
    use_3step = (not d_given) or rng.random() < 0.5

    steps = []
    if d_given:
        def s_r(prev_outs):
            th = f"已知直径是 {d} 米，半径等于直径除以 2，先求半径。"
            return th, num_code(f"sp.Rational({d}, 2)")
        steps.append(s_r)

    def make_c_step(prev_outs):
        if d_given:
            p = prev_outs[0]
            th = rng.choice([
                f"上一步求出半径是 {p}，代入周长公式 2 乘 3.14 乘半径。",
                f"半径为 {p}，用 2πr（π取 3.14）计算圆的周长。",
            ])
            return th, num_code(f"2*sp.Rational('3.14')*({from_stdout_lit(p)})")
        th = rng.choice([
            f"半径是 {r} 米，π 取 3.14，第一步先算圆的周长。",
            f"求周长和面积都要先算周长：2 乘 3.14 再乘半径 {r}。",
        ])
        return th, num_code(f"2*sp.Rational('3.14')*{r}")
    steps.append(make_c_step)

    # Build cleanly depending on d_given / use_3step:
    steps = []
    if d_given:
        steps.append(s_r)

    if d_given or use_3step:
        steps.append(make_c_step)

        def s_a(prev_outs):
            p = prev_outs[-1]
            th = rng.choice([
                f"周长算好了（{p}），再算面积：3.14 乘半径的平方。",
                f"上一步周长是 {p}，这一步用 3.14 和半径计算圆的面积。",
            ])
            rexpr = from_stdout_lit(prev_outs[0]) if d_given else str(r)
            return th, num_code(f"sp.Rational('3.14')*({rexpr})**2")
        steps.append(s_a)

        def s_sum(prev_outs):
            # C is 2 steps back when d_given (r, C, A), or 2 steps back when 3-step (C, A)
            c_s = prev_outs[-2]
            a_s = prev_outs[-1]
            th = rng.choice([
                f"周长 {c_s} 和面积 {a_s} 都已经算出，按先周长后面积输出这两个数。",
                f"工具已给出周长 {c_s}、面积 {a_s}，合并打印最终结果。",
            ])
            return th, multi_code([from_stdout_lit(c_s), from_stdout_lit(a_s)])
        steps.append(s_sum)
    else:
        # 2-step: S1 C, S2 compute A from r while printing C(prev) and A
        steps.append(make_c_step)

        def s_pair(prev_outs):
            p = prev_outs[0]
            th = rng.choice([
                f"上一步算出周长是 {p}，再算半径 {r} 对应的面积并一起输出。",
                f"周长为 {p}，用面积公式算面积，然后按周长、面积顺序打印。",
            ])
            return th, multi_code([from_stdout_lit(p), f"sp.Rational('3.14')*{r}**2"])
        steps.append(s_pair)

    pi_f = Fraction(314, 100)
    c_val = pi_f * (2 * r)
    a_val = pi_f * r * r
    expected = []
    if d_given:
        expected.append(Fraction(r))
    expected.append(c_val)
    if d_given or use_3step:
        expected.extend([a_val, [c_val, a_val]])
    else:
        expected.append([c_val, a_val])
    return question, "inter_circle_ca", steps, expected


def _mk_tri_area_cost(rng: random.Random, heldout: bool):
    b = rng.randint(4, 24)
    h = rng.choice([x for x in range(2, 20) if (b * x) % 2 == 0])
    u = rng.choice([3, 5, 8, 12, 15, 20])
    if heldout:
        question = f"一块三角形广告牌底 {b} 米，高 {h} 米，制作每平方米收费 {u} 元，制作这块广告牌一共要多少元？"
    else:
        question = rng.choice([
            f"一块三角形菜地底 {b} 米，高 {h} 米，每平方米施肥需要 {u} 元，这块地施肥一共需要多少元？",
            f"三角形钢板底边长 {b} 厘米，高 {h} 厘米，每平方厘米加工费 {u} 元，加工这块钢板要多少元？",
            f"一块三角形草地底 {b} 米、高 {h} 米，种草每平方米 {u} 元，铺满这块草地要多少元？",
        ])

    def s1(prev_outs):
        th = rng.choice([
            f"要先算这块三角形地的面积，底是 {b}，高是 {h}，面积等于底乘高除以 2。",
            f"每平方米费用知道，先求总面积：底 {b} 乘高 {h} 再除以 2。",
        ])
        return th, num_code(f"sp.Rational({b}*{h}, 2)")

    def s2(prev_outs):
        p = prev_outs[-1]
        th = rng.choice([
            f"上一步算出面积是 {p}，再乘每份单价 {u} 元就得到总价。",
            f"面积为 {p}，用面积 {p} 乘 {u} 计算一共需要的钱数。",
        ])
        return th, num_code(f"({from_stdout_lit(p)})*{u}")
    area_val = Fraction(b * h, 2)
    return question, "inter_tri_cost", [s1, s2], [area_val, area_val * u]


def _mk_cuboid_chain(rng: random.Random, heldout: bool):
    mode_water = rng.random() < 0.45
    l = rng.randint(3, 15)
    w = rng.randint(2, 12)
    h = rng.randint(2, 12)
    if mode_water:
        V = l * w * h
        if heldout:
            question = f"一个长方体水箱从里面量长 {l} 分米、宽 {w} 分米、高 {h} 分米，装满水时水的体积是多少？若每立方分米水重 1000 克，水的质量是多少克？"
        else:
            question = rng.choice([
                f"一个长方体容器长 {l} 分米、宽 {w} 分米、高 {h} 分米，先算容积（立方分米），再算装满水时的质量（每立方分米水重 1000 克，单位克，结果用逗号分隔）。",
            ])
        def s1(prev_outs):
            th = rng.choice([
                f"先算长方体容积，长 {l}、宽 {w}、高 {h} 连乘。",
                f"容积等于长乘宽乘高，先计算 {l}×{w}×{h}。",
            ])
            return th, num_code(f"{l}*{w}*{h}")

        def s2(prev_outs):
            p = prev_outs[0]
            th = f"上一步算出容积是 {p} 立方分米，每立方分米水重 1000 克，乘 1000 得水的克数。"
            return th, num_code(f"({from_stdout_lit(p)})*1000")

        def s3(prev_outs):
            # prev_outs = [V, mass]; output V first then mass
            th = f"容积是 {prev_outs[0]}，质量是 {prev_outs[1]}，按题目要求先容积后质量输出。"
            return th, multi_code([from_stdout_lit(prev_outs[0]), from_stdout_lit(prev_outs[1])])
        return question, "inter_cuboid_water", [s1, s2, s3], [Fraction(V), Fraction(1000 * V), [Fraction(V), Fraction(1000 * V)]]

    if heldout:
        question = f"长方体的长是 {l} 米，宽是 {w} 米，高是 {h} 米，它的底面积和体积分别是多少？（先底面积后体积）"
    else:
        question = rng.choice([
            f"一个长方体的长是 {l} 米，宽是 {w} 米，高是 {h} 米，求它的底面积和体积。（用逗号分隔）",
            f"长方体长 {l} 厘米、宽 {w} 厘米、高 {h} 厘米，先算底面积再算体积。",
        ])
    def s1b(prev_outs):
        th = f"底面是长 {l}、宽 {w} 的长方形，先算底面积等于长乘宽。"
        return th, num_code(f"{l}*{w}")

    def s2v(prev_outs):
        p = prev_outs[0]
        th = rng.choice([
            f"上一步算出底面积是 {p}，体积等于底面积乘高 {h}。",
            f"底面积为 {p}，再乘高 {h} 就得到长方体的体积。",
        ])
        return th, num_code(f"({from_stdout_lit(p)})*{h}")

    def s3sum(prev_outs):
        th = f"底面积 {prev_outs[0]} 和体积 {prev_outs[1]} 都算出来了，按顺序输出两个结果。"
        return th, multi_code([from_stdout_lit(prev_outs[0]), from_stdout_lit(prev_outs[1])])
    base_val = Fraction(l * w)
    vol_val = Fraction(l * w * h)
    return question, "inter_cuboid_bv", [s1b, s2v, s3sum], [base_val, vol_val, [base_val, vol_val]]


def _mk_work_two_stage(rng: random.Random, heldout: bool):
    a = rng.choice([20, 30, 40, 50, 60, 80])
    b = rng.choice([15, 20, 25, 30, 40, 50])
    t = rng.randint(2, 6)
    # choose remaining days for 甲 so remaining length is exact multiple of a
    rem_days = rng.randint(2, 12)
    rem_len = rem_days * a
    L = (a + b) * t + rem_len
    ask_total = rng.random() < 0.45

    if heldout:
        if ask_total:
            question = f"工程队要修一条 {L} 米长的公路，甲队每天修 {a} 米，乙队每天修 {b} 米。两队先合作修 {t} 天，之后剩下的由甲队单独修完。修完这条公路一共用了多少天？"
        else:
            question = f"修一条长 {L} 米的水渠，甲每天修 {a} 米，乙每天修 {b} 米，两队先合修 {t} 天，剩下的甲单独修，甲还要单独修多少天？"
    else:
        if ask_total:
            question = rng.choice([
                f"修一条 {L} 米长的路，甲队每天修 {a} 米，乙队每天修 {b} 米。两队先一起修 {t} 天，剩下的由甲队单独修完，一共需要多少天？",
                f"一项 {L} 米的工程，甲每天完成 {a} 米、乙每天完成 {b} 米，两队合作 {t} 天后剩余部分交给甲独做，完成整个工程共用几天？",
            ])
        else:
            question = rng.choice([
                f"一条水渠长 {L} 米，甲队每天修 {a} 米，乙队每天修 {b} 米，两队先合作修 {t} 天，剩下的由甲队单独修，甲队还要修几天？",
                f"修一条长 {L} 米的隧道，甲每天修 {a} 米，乙每天修 {b} 米，先由两队合修 {t} 天，余下的甲单独修还需要多少天？",
            ])

    def s1_done(prev_outs):
        th = rng.choice([
            f"先算两队合作 {t} 天一共修了多少米，效率和是 {a}+{b}，再乘 {t} 天。",
            f"甲每天 {a} 米、乙每天 {b} 米，合作 {t} 天的工作量先算出来。",
        ])
        return th, num_code(f"({a}+{b})*{t}")

    def s2_rem(prev_outs):
        p = prev_outs[0]
        th = rng.choice([
            f"上一步算出已经修了 {p} 米，用总长度 {L} 减去 {p} 得到剩下的长度。",
            f"已修长度是 {p}，还剩多少米？用总长 {L} 减去已修的 {p}。",
        ])
        return th, num_code(f"{L}-({from_stdout_lit(p)})")

    def s3_days(prev_outs):
        p = prev_outs[-1]  # remaining length (most recent stdout)
        if ask_total:
            th = rng.choice([
                f"上一步算出剩下 {p} 米由甲单独修，先算剩余天数，再加上已合作的 {t} 天。",
                f"剩余 {p} 米由甲每天修 {a} 米完成，别忘了加上前面已经修过的 {t} 天。",
            ])
            return th, num_code(f"sp.Rational(1, {a})*({from_stdout_lit(p)}) + {t}")
        th = rng.choice([
            f"上一步算出还剩 {p} 米，由每天修 {a} 米的甲单独修，用 {p} 除以 {a} 得天数。",
            f"剩余工作量是 {p} 米，甲每天做 {a} 米，还需要 {p} 除以 {a} 天。",
        ])
        return th, num_code(f"sp.Rational(1, {a})*({from_stdout_lit(p)})")

    done_val = Fraction((a + b) * t)
    rem_val = Fraction(rem_len)
    final_days = Fraction(rem_days + t) if ask_total else Fraction(rem_days)
    return question, "inter_work_stage", [s1_done, s2_rem, s3_days], [done_val, rem_val, final_days]


def _mk_ratio_alloc_chain(rng: random.Random, heldout: bool):
    m = rng.randint(2, 6)
    n = rng.randint(1, 6)
    while n == m:
        n = rng.randint(1, 6)
    unit_val = rng.randint(15, 60)
    M = (m + n) * unit_val
    if heldout:
        question = f"把 {M} 本图书按 {m}:{n} 的比分给甲、乙两个班，甲班和乙班各分到多少本？"
    else:
        question = rng.choice([
            f"把 {M} 元奖金按 {m}:{n} 的比分配给甲、乙两人，甲、乙各分得多少元？",
            f"学校把 {M} 个练习本按 {m}:{n} 分给五、六两个年级，五年级和六年级各分到多少个？",
            f"一项 {M} 件的包装任务按 {m}:{n} 交给甲乙两组，甲乙两组各完成多少件？（结果用逗号分隔）",
        ])

    def s1_parts(prev_outs):
        th = rng.choice([
            f"按比例分配先求总份数，{m} 份加 {n} 份一共是多少份。",
            f"甲占 {m} 份、乙占 {n} 份，第一步先算一共有几份。",
        ])
        return th, num_code(f"{m}+{n}")

    def s2_unit(prev_outs):
        p = prev_outs[0]
        th = rng.choice([
            f"上一步算出总共是 {p} 份，把 {M} 平均分成 {p} 份求每份是多少。",
            f"一共 {p} 份对应总量 {M}，每份的量等于 {M} 除以 {p}。",
        ])
        return th, num_code(f"sp.Rational(1, {int(p)})*{M}")

    def s3_jia(prev_outs):
        p = prev_outs[-1]
        th = rng.choice([
            f"每份是 {p}，甲占 {m} 份，甲应得的量就是 {p} 乘 {m}。",
            f"上一步求出每份值 {p}，甲有 {m} 份，计算甲分到的数量。",
        ])
        return th, num_code(f"({from_stdout_lit(p)})*{m}")

    def s4_yi_or_sum(prev_outs):
        p = prev_outs[-1]  # 甲 amount (most recent stdout)
        if rng.random() < 0.5:
            th = f"甲分到 {p}，用总量 {M} 减去甲的 {p} 就是乙分到的，最后按甲乙顺序一起打印。"
            return th, multi_code([from_stdout_lit(p), f"{M}-({from_stdout_lit(p)})"])
        unit_p = prev_outs[1]  # 每份值是第 2 步工具输出
        th = f"甲是 {p}，每份是 {unit_p}，用每份乘 {n} 份算出乙的量后一起输出。"
        return th, multi_code([from_stdout_lit(p), f"({from_stdout_lit(unit_p)})*{n}"])

    parts_val = Fraction(m + n)
    jia_val = Fraction(M * m, m + n)
    yi_val = Fraction(M * n, m + n)
    return question, "inter_ratio_alloc", [s1_parts, s2_unit, s3_jia, s4_yi_or_sum], \
        [parts_val, Fraction(unit_val), jia_val, [jia_val, yi_val]]


def _mk_seq_last_then_sum(rng: random.Random, heldout: bool):
    a1 = rng.randint(3, 25)
    d = rng.randint(2, 9)
    n = rng.randint(8, 28)
    if heldout:
        question = f"一个等差数列的首项是 {a1}，公差是 {d}，一共取前 {n} 项。先求第 {n} 项，再求这 {n} 项的总和是多少？（只求总和）"
    else:
        question = rng.choice([
            f"等差数列首项为 {a1}，公差为 {d}，求它的前 {n} 项和。",
            f"已知等差数列第 1 项是 {a1}，每次增加 {d}，前 {n} 个数的和是多少？",
            f"一列数从 {a1} 开始，每次多 {d}，连续取 {n} 个数相加，和是多少？",
        ])

    def s1_last(prev_outs):
        th = rng.choice([
            f"求和需要末项，先算第 {n} 项：首项 {a1} 加上 {n} 减 1 个公差 {d}。",
            f"等差数列前 {n} 项求和，第一步先用通项公式求出末项（第 {n} 项）。",
        ])
        return th, num_code(f"{a1}+({n}-1)*{d}")

    def s2_sum(prev_outs):
        p = prev_outs[0]
        th = rng.choice([
            f"上一步求出末项是 {p}，用首项 {a1} 加末项 {p} 乘项数 {n} 再除以 2 求和。",
            f"末项已算出为 {p}，代入求和公式（首项加末项）乘 {n} 除以 2。",
        ])
        return th, num_code(f"sp.Rational(1, 2)*({a1}+{from_stdout_lit(p)})*{n}")
    an_val = Fraction(a1 + (n - 1) * d)
    sum_val = Fraction(n * (a1 + an_val), 2)
    return question, "inter_seq_last_sum", [s1_last, s2_sum], [an_val, sum_val]


def _mk_seq_segment_sum(rng: random.Random, heldout: bool):
    a1 = rng.randint(2, 20)
    d = rng.randint(2, 7)
    m = rng.randint(3, 8)
    n = rng.randint(m + 4, m + 15)
    if heldout:
        question = f"一个等差数列首项是 {a1}，公差是 {d}，求第 {m} 项到第 {n} 项之间所有项的和。"
    else:
        question = rng.choice([
            f"已知等差数列的首项是 {a1}，公差是 {d}，第 {m} 项到第 {n} 项的和是多少？",
            f"一个等差数列从 {a1} 开始、公差 {d}，求第 {m} 项到第 {n} 项这一段数的总和。",
        ])

    def s1_am(prev_outs):
        th = f"要求第 {m} 项到第 {n} 项的和，先根据首项 {a1} 和公差 {d} 求出第 {m} 项。"
        return th, num_code(f"{a1}+({m}-1)*{d}")

    def s2_an_from_am(prev_outs):
        p = prev_outs[0]
        th = rng.choice([
            f"第 {m} 项是 {p}，从它往后按公差 {d} 递增到第 {n} 项，求第 {n} 项。",
            f"上一步得第 {m} 项为 {p}，在它基础上继续加公差推到第 {n} 项。",
        ])
        return th, num_code(f"({from_stdout_lit(p)})+({n}-{m})*{d}")

    def s3_sum(prev_outs):
        am_s = prev_outs[0]
        an_s = prev_outs[1]
        cnt = n - m + 1
        th = rng.choice([
            f"第 {m} 项 {am_s} 和第 {n} 项 {an_s} 都有了，首末相加乘这一段项数再除以 2。",
            f"第 {m} 项 {am_s} 到第 {n} 项 {an_s}，用首末项和乘项数除以 2 求这一段的总和。",
        ])
        code = f"sp.Rational(1, 2)*(({from_stdout_lit(am_s)})+({from_stdout_lit(an_s)}))*({n}-{m}+1)"
        return th, num_code(code)
    am_val = Fraction(a1 + (m - 1) * d)
    an_val = Fraction(a1 + (n - 1) * d)
    seg_sum = Fraction((an_val - am_val) * (n - m + 1), 2) + am_val * (n - m + 1)
    return question, "inter_seq_seg_sum", [s1_am, s2_an_from_am, s3_sum], [am_val, an_val, seg_sum]


def _mk_price_discount_chain(rng: random.Random, heldout: bool):
    p = rng.choice([40, 50, 60, 80, 100, 120, 150, 200, 240])
    d = rng.choice([6, 7, 8, 9])
    n = rng.randint(2, 8)
    ask_save = rng.random() < 0.4
    if heldout:
        if ask_save:
            question = f"一双运动鞋原价 {p} 元，现在打 {d} 折出售。买 {n} 双比按原价买一共能便宜多少元？"
        else:
            question = f"一件外套原价 {p} 元，商场打 {d} 折促销，买 {n} 件应付多少元？"
    else:
        if ask_save:
            question = rng.choice([
                f"商品原价 {p} 元，现在打 {d} 折，买 {n} 件比不打折便宜多少钱？",
                f"原价 {p} 元的书包打 {d} 折销售，一次买 {n} 个能少花多少元？",
            ])
        else:
            question = rng.choice([
            f"一件衣服原价 {p} 元，打 {d} 折后出售，买 {n} 件一共要付多少元？",
            f"每盒彩笔原价 {p} 元，店庆打 {d} 折，买 {n} 盒一共需要多少元？",
        ])

    def s1_disc(prev_outs):
        th = rng.choice([
            f"先算打 {d} 折后的单价，原价 {p} 乘折扣 {d} 除以 10。",
            f"原价是 {p} 元，折扣 {d} 折，第一步求折后每件的价钱。",
        ])
        return th, num_code(f"{p}*sp.Rational({d}, 10)")

    def s2_total_or_save(prev_outs):
        p1 = prev_outs[0]
        if ask_save:
            th = rng.choice([
                f"折后单价是 {p1}，买 {n} 件的原价总额减去折后总额就是便宜的钱。",
                f"上一步得折后单价 {p1}，用原价 {p} 乘 {n} 再减去折后总价。",
            ])
            return th, num_code(f"{p}*{n} - ({from_stdout_lit(p1)})*{n}")
        th = rng.choice([
            f"上一步算出折后单价为 {p1}，买 {n} 件就乘 {n} 得到应付总额。",
            f"每件折后 {p1} 元，共买 {n} 件，用 {p1} 乘 {n} 求总价。",
        ])
        return th, num_code(f"({from_stdout_lit(p1)})*{n}")
    u_val = Fraction(p * d, 10)
    final_val = (Fraction(p * n) - u_val * n) if ask_save else (u_val * n)
    return question, "inter_price_disc", [s1_disc, s2_total_or_save], [u_val, final_val]


def _mk_fn_compose_chain(rng: random.Random, heldout: bool):
    kind = rng.random() < 0.5
    if kind:
        a = rng.randint(2, 5)
        b = rng.randint(-9, 9)
        x0 = rng.randint(2, 9)
        ftxt = f"f(x) = {a}x + ({b})" if b < 0 else f"f(x) = {a}x + {b}"
        if heldout:
            question = f"已知函数 {ftxt}，求 f(f({x0})) 的值。"
        else:
            question = rng.choice([
                f"已知 {ftxt}，先算 f({x0})，再求 f(f({x0})) 的值。",
                f"函数 {ftxt}，求复合函数值 f(f({x0}))。",
            ])

        b_phrase = f"加 {b}" if b >= 0 else f"减 {abs(b)}"

        def s1(prev_outs):
            th = f"先算内层的 f({x0})，把 {x0} 代入 {a}x {b_phrase}。"
            return th, num_code(f"{a}*({x0})+({b})")

        def s2(prev_outs):
            p = prev_outs[-1]
            th = rng.choice([
                f"内层结果是 {p}，把 {p} 当作新的自变量再代入一次函数式求外层。",
                f"上一步算出中间值为 {p}，接着计算 {a} 乘 {p} 后{b_phrase}。",
            ])
            return th, num_code(f"{a}*({from_stdout_lit(p)})+({b})")
        y1_val = Fraction(a * x0 + b)
        y2_val = Fraction(a * y1_val + b)
        return question, "inter_fn_compose", [s1, s2], [y1_val, y2_val]

    # Custom binary operator chain: x △ y = x + k*y
    k = rng.randint(2, 5)
    x0 = rng.randint(3, 15)
    y0 = rng.randint(2, 9)
    y1 = rng.randint(2, 9)
    if heldout:
        question = f"定义新运算 x△y = x + {k}y，求 ( {x0}△{y0} )△{y1} 的结果。"
    else:
        question = rng.choice([
            f"规定 x△y = x+{k}y，先算 {x0}△{y0}，再算它与 {y1} 的 △ 运算结果。",
            f"规定运算 x△y = x+{k}y，计算 ({x0}△{y0})△{y1} 的值。",
        ])

    def o1(prev_outs):
        th = f"先算括号里的 {x0}△{y0}，等于 {x0} 加 {k} 乘 {y0}。"
        return th, num_code(f"{x0}+{k}*{y0}")

    def o2(prev_outs):
        p = prev_outs[0]
        th = f"括号里算出结果是 {p}，再算 {p}△{y1}，即 {p} 加 {k} 乘 {y1}。"
        return th, num_code(f"({from_stdout_lit(p)})+{k}*{y1}")
    o1_val = Fraction(x0 + k * y0)
    o2_val = Fraction(o1_val + k * y1)
    return question, "inter_op_chain", [o1, o2], [o1_val, o2_val]


def _mk_eq_then_expr(rng: random.Random, heldout: bool):
    x0 = rng.randint(-12, 15)
    a = rng.randint(2, 7)
    b = rng.randint(-10, 10)
    c = a * x0 + b
    k = rng.randint(2, 5)
    m = rng.randint(1, 12)
    b_word = f"加 {b}" if b >= 0 else f"减 {abs(b)}"
    eq_str = f"{a}x {b_word} = {c}"
    if heldout:
        question = f"已知 {eq_str}，先求 x 的值，再求代数式 {k}x+{m} 的值。"
    else:
        question = rng.choice([
            f"解方程 {eq_str}，再把解出的 x 代入 {k}x+{m} 求值。",
            f"方程 {eq_str} 的解是多少？用这个 x 计算式子 {k}x+{m} 的结果。",
            f"已知 {a}x+{b}={c}，求代数式 {k}x+{m} 的值。",
        ])
    use_solve = rng.random() < 0.5

    def s1(prev_outs):
        th = rng.choice([
            f"先用工具解方程 {eq_str}，求出未知数 x 是多少。",
            f"要算代数式先要求 x，第一步解方程 {a}x {b_word} 等于 {c}。",
        ])
        if use_solve:
            code = f"import sympy as sp\nx = sp.Symbol('x')\nans = sp.solve(sp.Eq({a}*x+({b}), {c}), x)[0]\n" + gc.gn.TAIL.rstrip()
        else:
            code = num_code(f"sp.Rational({c}-({b}), {a})")
        return th, code

    def s2(prev_outs):
        p = prev_outs[-1]
        th = rng.choice([
            f"方程解出 x 等于 {p}，把 {p} 代入式子 {k}x+{m} 中算出结果。",
            f"上一步得到 x={p}，下一步计算 {k} 乘 {p} 加 {m}。",
        ])
        return th, num_code(f"{k}*({from_stdout_lit(p)})+{m}")
    return question, "inter_eq_expr", [s1, s2], [Fraction(x0), Fraction(k * x0 + m)]


def _mk_work_frac_alloc(rng: random.Random, heldout: bool):
    # Batch of N parts:甲完成 p1/q1，乙完成剩余中的一部分或全部剩余，求乙/剩余量（两步链）
    q1 = rng.choice([2, 3, 4, 5, 6])
    p1 = rng.randint(1, q1 - 1)
    unit = rng.randint(12, 45)
    N = q1 * unit * 2  # keep multiples rich
    if heldout:
        question = f"仓库里有 {N} 箱货物，第一次运走了总数的 {p1}/{q1}，第二次运走的是剩下的，第二次运走了多少箱？"
    else:
        question = rng.choice([
            f"一堆货物共 {N} 吨，上午运走总数的 {p1}/{q1}，剩下的下午运完，下午运了多少吨？",
            f"有一批 {N} 个零件，甲先加工了总数的 {p1}/{q1}，剩下的由乙加工，乙要加工多少个？",
            f"一桶油重 {N} 千克，第一次倒出整桶的 {p1}/{q1}，桶里还剩多少千克油？",
        ])

    def s1_done(prev_outs):
        th = rng.choice([
            f"第一次运走的是总数的 {p1}/{q1}，先用总量 {N} 乘这个分数求第一次运的量。",
            f"总量是 {N}，先求第一次运走的量（占 {p1}/{q1}），再算剩下多少。",
        ])
        return th, num_code(f"sp.Rational({p1}, {q1})*{N}")

    def s2_left(prev_outs):
        p = prev_outs[0]
        th = rng.choice([
            f"上一步算出第一次运走了 {p}，用总量 {N} 减去 {p} 就是剩下的量。",
            f"已经算得第一次运了 {p}，还剩多少？总数 {N} 减去 {p}。",
        ])
        return th, num_code(f"{N}-({from_stdout_lit(p)})")
    first_val = Fraction(N * p1, q1)
    left_val = Fraction(N) - first_val
    return question, "inter_work_frac", [s1_done, s2_left], [first_val, left_val]


INTERLEAVE_FAMILIES = [
    (_mk_rect_perim_area, 1.4),
    (_mk_rect_perim_to_area, 1.2),
    (_mk_rect_area_to_perim, 1.0),
    (_mk_circle_ring_area, 1.1),
    (_mk_circle_circ_area, 1.2),
    (_mk_tri_area_cost, 1.0),
    (_mk_cuboid_chain, 1.1),
    (_mk_work_two_stage, 1.4),
    (_mk_ratio_alloc_chain, 1.3),
    (_mk_seq_last_then_sum, 1.1),
    (_mk_seq_segment_sum, 1.0),
    (_mk_price_discount_chain, 1.2),
    (_mk_fn_compose_chain, 1.2),
    (_mk_eq_then_expr, 1.0),
    (_mk_work_frac_alloc, 1.1),
]
_FAMILY_FUNCS = [x[0] for x in INTERLEAVE_FAMILIES]
_FAMILY_WEIGHTS = [x[1] for x in INTERLEAVE_FAMILIES]


def _assemble_interleaved(seed: int, rng: random.Random, heldout: bool = False, force_family_idx=None):
    if force_family_idx is not None:
        fam_fn = _FAMILY_FUNCS[force_family_idx]
    else:
        fam_fn = rng.choices(_FAMILY_FUNCS, weights=_FAMILY_WEIGHTS, k=1)[0]
    question, domain, step_fns, expected_steps = fam_fn(rng, heldout)
    assert len(step_fns) == len(expected_steps)
    user_txt = INTERLEAVE_TOOL_PROMPT.format(question=question)
    segs = [("user", user_txt)]
    prev_outs = []
    prev_bodies = []  # tool message bodies (with "输出: " or "运行错误: " prefix)
    trace = []

    do_repair = (not heldout) and rng.random() < 0.20
    repair_step_idx = rng.randrange(len(step_fns)) if do_repair else -1

    for idx, fn in enumerate(step_fns):
        thought, code = fn(prev_outs)
        thought = thought.strip()
        exp_val = expected_steps[idx]
        if prev_outs:
            # Chain linkage: current step must reference the IMMEDIATELY preceding tool result
            # in its thought or code (prevents accidentally reusing step-1 value in step-3 closures).
            last_val = Fraction(prev_outs[-1])
            code_vals = _code_numeric_constants(code)
            code_uses_last = any(abs(v - last_val) < Fraction(1, 10**6) for v in code_vals) or (prev_outs[-1] in code)
            if (prev_outs[-1] not in thought) and not code_uses_last:
                raise ValueError(f"step {idx} does not reference previous stdout {prev_outs[-1]!r}: {thought} | {code}")
        if do_repair and idx == repair_step_idx:
            kind = rng.randint(0, 2)
            bcode = _buggy_code(code, kind)
            bstdout, bstderr, brc, bto = gd.run_inprocess(bcode)
            if brc != 0 or bto:
                bfb = format_tool_output(bstdout, bstderr, brc, bto)
                segs.append(("assistant", f"思路: {thought}\n{code_block(bcode)}"))
                segs.append(("tool", bfb))
                prev_bodies.append(bfb)
                trace.append({"thought": thought, "code": bcode, "feedback": bfb, "ok": False})
            rthought = rng.choice(REPAIR_THOUGHTS_INTER)
            out_s, ok_fb = _run_clean_step(question, rthought, code, prev_bodies, expected=exp_val)
            segs.append(("assistant", f"思路: {rthought}\n{code_block(code)}"))
            segs.append(("tool", ok_fb))
            prev_bodies.append(ok_fb)
            prev_outs.append(out_s)
            trace.append({"thought": rthought, "code": code, "feedback": ok_fb, "ok": True})
        else:
            out_s, ok_fb = _run_clean_step(question, thought, code, prev_bodies, expected=exp_val)
            segs.append(("assistant", f"思路: {thought}\n{code_block(code)}"))
            segs.append(("tool", ok_fb))
            prev_bodies.append(ok_fb)
            prev_outs.append(out_s)
            trace.append({"thought": thought, "code": code, "feedback": ok_fb, "ok": True})

    # Invariant: gold == last tool stdout (clean numeric or comma-separated numbers)
    gold = prev_outs[-1]
    assert answers_equal(f"答：{gold}", gold), f"final answer mismatch {gold}"
    closing = ""
    if rng.random() < 0.15:
        closing = "思路: " + rng.choice(CLOSING_THOUGHTS_INTER) + "\n"
    segs.append(("assistant", f"{closing}答：{gold}"))

    # Grounding check on closing thought (if present)
    if closing:
        assert_grounded(question, closing.strip(), "ans = 0", prev_bodies)

    mode = "interleave_repair" if (do_repair and repair_step_idx >= 0 and any(not t["ok"] for t in trace)) else "interleave"
    n_success_steps = len(step_fns)
    meta = {
        "domain": domain,
        "mode": mode,
        "question": question,
        "gold": gold,
        "thought": trace[0]["thought"],
        "n_steps": n_success_steps,
        "n_tool_msgs": sum(1 for r, _ in segs if r == "tool"),
        "heldout": bool(heldout),
        "trace": trace,
        "final_text": segs[-1][1],
    }
    return segs, meta


def _build_single_preservation(seed: int, rng: random.Random):
    segs, meta0 = gc.build_cot_conversation(seed, heldout=False)
    question = meta0["question"]
    # Half keep original prompt (TOOL_PROMPT / DIRECT_PROMPT), half use INTERLEAVE prompt
    # with identical single-step assistant trajectory so model learns not to over-step simple tasks.
    is_tool = meta0["mode"] in ("tool", "repair")
    if is_tool and rng.random() < 0.5:
        segs = [("user", INTERLEAVE_TOOL_PROMPT.format(question=question))] + list(segs[1:])
        prompt_kind = "inter_prompt_single"
    else:
        prompt_kind = "orig_prompt_single"
    # Re-verify gold consistency (inherited from gen_cot)
    gold = meta0["gold"]
    meta = {
        "domain": "single_" + str(meta0.get("domain", "")),
        "mode": "single",
        "question": question,
        "gold": gold,
        "thought": meta0.get("thought", ""),
        "n_steps": 1,
        "n_tool_msgs": sum(1 for r, _ in segs if r == "tool"),
        "heldout": False,
        "prompt_kind": prompt_kind,
        "final_text": segs[-1][1],
    }
    return segs, meta


def build_interleaved_conversation(seed: int, single_ratio: float = 0.40,
                                   force_mode=None, force_family_idx=None):
    """Build one verified training conversation; retries internally with derived seeds on template failure.

    Heldout phrasings are NEVER emitted here (keeps heldout generalization evaluation leakage-free).
    """
    last_err = None
    for attempt in range(25):
        sub_seed = (seed * 1000003 + attempt * 7919) & 0x7FFFFFFF
        rng = random.Random(sub_seed)
        try:
            if force_mode == "single":
                return _build_single_preservation(sub_seed, rng)
            if force_mode == "interleave":
                return _assemble_interleaved(sub_seed, rng, heldout=False,
                                             force_family_idx=force_family_idx)
            if rng.random() < single_ratio:
                return _build_single_preservation(sub_seed, rng)
            return _assemble_interleaved(sub_seed, rng, heldout=False,
                                         force_family_idx=force_family_idx)
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"failed to build verified sample after retries (seed={seed}): {last_err}")


# ---------------------------------------------------------------------------
# Multiprocessing dataset packing (mirrors gen_cot.py layout, parameterized max_len)
# ---------------------------------------------------------------------------

def _worker_init(tok_path: str):
    global WORKER_TOK
    WORKER_TOK = Tokenizer.from_file(tok_path)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)


def _worker_pack(task):
    start_idx, n_tasks, base_seed, max_len, seq_len, single_ratio = task
    ids_blocks, mask_blocks = [], []
    buf_ids, buf_mask = [], []
    stats = {
        "n_samples": 0, "skipped_long": 0, "loss_tokens": 0,
        "single": 0, "interleave": 0, "interleave_repair": 0,
        "heldout": 0, "prompt_tokens_total": 0,
    }
    by_domain = {}
    rounds_hist = {}

    for i in range(start_idx, start_idx + n_tasks):
        seed = (base_seed + i * 1000003) & 0x7FFFFFFF
        segs, meta = build_interleaved_conversation(seed, single_ratio=single_ratio)
        ids, mask = None, None
        enc = encode_conversation(WORKER_TOK, segs, max_len=max_len)
        stats["n_samples"] += 1
        stats[meta["mode"]] = stats.get(meta["mode"], 0) + 1
        stats["heldout"] += int(bool(meta.get("heldout")))
        by_domain[meta["domain"]] = by_domain.get(meta["domain"], 0) + 1
        rk = str(min(meta["n_steps"], 5))
        rounds_hist[rk] = rounds_hist.get(rk, 0) + 1
        if enc is None:
            stats["skipped_long"] += 1
            continue
        ids, mask = enc
        stats["loss_tokens"] += sum(mask)
        stats["prompt_tokens_total"] += len(ids)
        buf_ids.extend(ids)
        buf_mask.extend(mask)
        while len(buf_ids) >= seq_len:
            ids_blocks.append(np.asarray(buf_ids[:seq_len], dtype=np.uint16))
            mask_blocks.append(np.asarray(buf_mask[:seq_len], dtype=np.uint8))
            buf_ids = buf_ids[seq_len:]
            buf_mask = buf_mask[seq_len:]

    stats["by_domain"] = by_domain
    stats["n_steps_hist"] = rounds_hist
    return ids_blocks, mask_blocks, stats


def _merge_dict_counts(dst, src):
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + v


def generate_interleaved_dataset(out_dir: str, tokenizer_path: str, target_tokens: int = 40_000_000,
                                 seq_len: int = 1024, max_len: int = None, seed: int = 202631,
                                 num_workers: int = 4, single_ratio: float = 0.40):
    os.makedirs(out_dir, exist_ok=True)
    if max_len is None:
        max_len = seq_len
    tok = Tokenizer.from_file(tokenizer_path)
    actual_vocab = tok.get_vocab_size()
    assert actual_vocab == 16384, f"expected v2 tokenizer vocab 16384, got {actual_vocab}"
    tok_dst = os.path.join(out_dir, "tokenizer.json")
    if os.path.abspath(tokenizer_path) != os.path.abspath(tok_dst):
        shutil.copyfile(tokenizer_path, tok_dst)

    ids_path = os.path.join(out_dir, "train_ids.bin")
    mask_path = os.path.join(out_dir, "train_mask.bin")
    total_written = 0
    agg = {
        "n_samples": 0, "skipped_long": 0, "loss_tokens": 0,
        "single": 0, "interleave": 0, "interleave_repair": 0,
        "heldout": 0, "prompt_tokens_total": 0,
        "by_domain": {}, "n_steps_hist": {},
    }
    batch_tasks = 50
    next_start = 0
    next_log_tokens = 5_000_000
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")

    with open(ids_path, "wb") as f_ids, open(mask_path, "wb") as f_mask:
        with ctx.Pool(processes=num_workers, initializer=_worker_init, initargs=(tok_dst,)) as pool:
            try:
                while total_written < target_tokens:
                    tasks = []
                    for _ in range(num_workers):
                        tasks.append((next_start, batch_tasks, seed, max_len, seq_len, single_ratio))
                        next_start += batch_tasks
                    for ids_blocks, mask_blocks, st in pool.imap_unordered(_worker_pack, tasks):
                        for arr_i, arr_m in zip(ids_blocks, mask_blocks):
                            arr_i.tofile(f_ids)
                            arr_m.tofile(f_mask)
                            total_written += int(arr_i.size)
                        for k in ("n_samples", "skipped_long", "loss_tokens", "single", "interleave",
                                  "interleave_repair", "heldout", "prompt_tokens_total"):
                            agg[k] += st.get(k, 0)
                        _merge_dict_counts(agg["by_domain"], st.get("by_domain", {}))
                        _merge_dict_counts(agg["n_steps_hist"], st.get("n_steps_hist", {}))
                        if total_written >= next_log_tokens:
                            print(f"[gen-cot-interleave] tokens written ~{total_written/1e6:.1f}M / "
                                  f"{target_tokens/1e6:.1f}M (samples={agg['n_samples']}, skipped={agg['skipped_long']})", flush=True)
                            next_log_tokens += 5_000_000
                        if total_written >= target_tokens:
                            break
            finally:
                pool.terminate()
                pool.join()

    f_size_check = os.path.getsize(ids_path) // 2
    num_blocks = f_size_check // seq_len
    kept = max(1, agg["n_samples"] - agg["skipped_long"])
    manifest = {
        "data_version": DATA_VERSION_INTERLEAVE,
        "vocab_size": actual_vocab,
        "seq_len": seq_len,
        "max_sample_len": max_len,
        "num_blocks": num_blocks,
        "total_tokens": int(f_size_check),
        "stats": agg,
        "avg_tokens_per_kept_sample": round(agg["prompt_tokens_total"] / kept, 2),
        "skip_rate": round(agg["skipped_long"] / max(1, agg["n_samples"]), 5),
        "single_ratio_target": single_ratio,
        "seed": seed,
        "format": "cot_interleaved",
        "prompt": INTERLEAVE_TOOL_PROMPT,
        "gold_invariant": "final '答：' equals last tool stdout (clean numeric or comma-separated list)",
    }
    with open(os.path.join(out_dir, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Rich review/eval sample file with full conversation segments and step traces.
    samples = []
    for j in range(240):
        held = j >= 190  # last 50 are heldout-phrasing samples for heldout evaluation
        if held:
            fam_idx = (j - 190) % len(_FAMILY_FUNCS)
            segs, meta = _assemble_interleaved(7000000 + j * 7919, random.Random(7000000 + j * 7919),
                                               heldout=True, force_family_idx=fam_idx)
        else:
            segs, meta = build_interleaved_conversation(7000000 + j * 7919, single_ratio=0.25)
        samples.append({
            "id": f"inter-{j}",
            "domain": meta["domain"],
            "mode": meta["mode"],
            "question": meta["question"],
            "gold": meta["gold"],
            "n_steps": meta["n_steps"],
            "heldout": meta.get("heldout", False),
            "trace": meta.get("trace", []),
            "segments": segs,
        })
    with open(os.path.join(out_dir, "cot_interleaved_samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

    print(f"[gen-cot-interleave] Done. stats={json.dumps({k: v for k, v in agg.items() if isinstance(v, (int, float))})}", flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description="Interleaved think+tool CoT SFT dataset generator for NLA-M0.1")
    p.add_argument("--out_dir", default="/tmp/m01cot_inter")
    p.add_argument("--tokenizer_path", required=True)
    p.add_argument("--target_tokens", type=int, default=40_000_000)
    p.add_argument("--seq_len", type=int, default=1024)
    p.add_argument("--max_len", type=int, default=None)
    p.add_argument("--single_ratio", type=float, default=0.40)
    p.add_argument("--seed", type=int, default=202631)
    p.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 4)))
    args = p.parse_args()
    generate_interleaved_dataset(args.out_dir, args.tokenizer_path, args.target_tokens,
                                 args.seq_len, args.max_len, args.seed, args.workers, args.single_ratio)


if __name__ == "__main__":
    main()
