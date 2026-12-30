"""Question-comprehension / reading-conditions CoT data for NLA-M0.1-flash-preview.

Targets the failure mode seen online after round 2:
  * wrong family picked from surface numbers (perimeter question solved as inverse-perimeter,
    plain discount solved as raise-then-discount, shopping-change solved with a rectangle formula)
  * multi-part questions (周长和面积各是多少) answered with a single wrong number
  * solvable speed / word problems falsely refused as "条件矛盾"

Every family emits a short 思路 that names what is asked and which relation applies, then
Python/SymPy code and a numeric answer (comma-separated for two-part questions).
Bilingual (zh/en) templates, same TOOL_PROMPT as production.
"""
import random
from fractions import Fraction

import sympy as sp

from . import gen_data as gd
from . import gen_new as gn
from .common import answers_equal, format_tool_output
from .gen_cot import TOOL_PROMPT

MULTI_TAIL = 'print(", ".join(str(x) if x == int(x) else str(round(float(x), 4)) for x in ans))\n'

FAMILIES = [
    "discount", "ratio_alloc", "average", "equation", "rect", "circle", "cuboid",
    "tri_trap", "sequence", "work", "motion", "shopping", "chicken_contest",
    "fraction_book", "data", "func_eval", "taxi",
]
FAMILY_WEIGHTS = [
    0.09, 0.06, 0.05, 0.08, 0.08, 0.05, 0.05, 0.04, 0.07, 0.07,
    0.09, 0.09, 0.05, 0.03, 0.04, 0.04, 0.03,
]


def _discount(rng, lang):
    sub = rng.choice(["plain", "plain", "save", "raise_discount", "discount_raise",
                      "inverse", "multi", "percent_of", "more_than"])
    P = rng.choice([80, 100, 120, 150, 200, 240, 300, 400, 500])
    x = rng.choice([6, 7, 8, 9])
    p = rng.choice([10, 20, 25, 30, 50])
    sale = Fraction(P * x, 10)
    if sub == "plain":
        return dict(
            zh=f"一件商品原价 {P} 元，打 {x} 折出售，现价是多少元？",
            en=f"An item originally costs ${P}. It is sold at {100 - x * 10}% off. What is the sale price in dollars?",
            thought=f"打{x}折=原价×{x / 10:.1f}，直接相乘。",
            body=f"ans = sp.Rational({P}) * sp.Rational({x}, 10)\n", expected=sale)
    if sub == "save":
        return dict(
            zh=f"一件商品原价 {P} 元，打 {x} 折出售，便宜了多少元？",
            en=f"An item originally costs ${P}. It is sold at {100 - x * 10}% off. How many dollars is the discount?",
            thought="便宜的钱=原价×(1−折扣)，不是现价。",
            body=f"ans = sp.Rational({P}) * (1 - sp.Rational({x}, 10))\n", expected=Fraction(P * (10 - x), 10))
    if sub == "raise_discount":
        return dict(
            zh=f"一件商品原价 {P} 元，先涨价 {p}%，再打 {x} 折出售，现价是多少元？",
            en=f"An item originally costs ${P}. Its price is first raised by {p}% and then sold at {100 - x * 10}% off. What is the sale price in dollars?",
            thought="先乘(1+涨幅)，再乘折扣，两步都要算。",
            body=f"ans = sp.Rational({P}) * (1 + sp.Rational({p}, 100)) * sp.Rational({x}, 10)\n",
            expected=Fraction(P * (100 + p) * x, 1000))
    if sub == "discount_raise":
        return dict(
            zh=f"一件商品原价 {P} 元，先打 {x} 折出售，再涨价 {p}%，现价是多少元？",
            en=f"An item originally costs ${P}. It is first sold at {100 - x * 10}% off, then the price is raised by {p}%. What is the final price in dollars?",
            thought="先乘折扣，再乘(1+涨幅)，顺序别反。",
            body=f"ans = sp.Rational({P}) * sp.Rational({x}, 10) * (1 + sp.Rational({p}, 100))\n",
            expected=Fraction(P * x * (100 + p), 1000))
    if sub == "inverse":
        S = int(sale) if sale.denominator == 1 else P * x // 10
        return dict(
            zh=f"一件商品打 {x} 折后卖 {S} 元，它的原价是多少元？",
            en=f"An item is sold at {100 - x * 10}% off for ${S}. What was its original price in dollars?",
            thought="原价=现价÷折扣，不能再用现价乘折扣。",
            body=f"ans = sp.Rational({S}) * 10 / {x}\n", expected=Fraction(S * 10, x))
    if sub == "multi":
        return dict(
            zh=f"一件商品原价 {P} 元，打 {x} 折出售，现价和便宜了多少元各是多少？",
            en=f"An item originally costs ${P}. It is sold at {100 - x * 10}% off. What are the sale price and the discount, in dollars?",
            thought="先算现价=原价×折扣，再原价−现价。",
            body=f"ans = (sp.Rational({P}) * sp.Rational({x}, 10), sp.Rational({P}) * (1 - sp.Rational({x}, 10)))\n",
            expected=(sale, Fraction(P * (10 - x), 10)), multi=True)
    if sub == "percent_of":
        return dict(
            zh=f"{P} 的 {p}% 是多少？",
            en=f"What is {p}% of {P}?",
            thought="求一个数的百分之几，用乘法。",
            body=f"ans = sp.Rational({P}) * sp.Rational({p}, 100)\n", expected=Fraction(P * p, 100))
    return dict(
        zh=f"比 {P} 多 {p}% 的数是多少？",
        en=f"What number is {p}% more than {P}?",
        thought="比原数多p%，就是原数×(1+p%)。",
        body=f"ans = sp.Rational({P}) * (1 + sp.Rational({p}, 100))\n", expected=Fraction(P * (100 + p), 100))


def _ratio_alloc(rng, lang):
    sub = rng.choice(["part", "part", "diff", "total_given", "multi"])
    a, b = rng.sample(range(2, 9), 2)
    if a > b:
        a, b = b, a
    k = rng.randint(3, 12)
    T = (a + b) * k
    if sub == "part":
        ask_a = rng.random() < 0.5
        val = a * k if ask_a else b * k
        who = "甲班" if ask_a else "乙班"
        wen = "A" if ask_a else "B"
        return dict(
            zh=f"把 {T} 本图书按 {a}:{b} 分给甲、乙两班，{who}分得多少本？",
            en=f"{T} books are shared between classes A and B in the ratio {a}:{b}. How many books does class {wen} get?",
            thought=f"总份数{a}+{b}，每份=总量÷总份数，再乘份数。",
            body=f"ans = sp.Rational({T}, {a + b}) * {a if ask_a else b}\n", expected=val)
    if sub == "diff":
        d = (b - a) * k
        ask_total = rng.random() < 0.5
        if ask_total:
            return dict(
                zh=f"甲、乙两数的比是 {a}:{b}，甲比乙少 {d}，两数的和是多少？",
                en=f"The ratio of A to B is {a}:{b}. A is {d} less than B. What is A + B?",
                thought="差÷份数差=每份，再乘总份数。",
                body=f"ans = sp.Rational({d}, {b - a}) * ({a} + {b})\n", expected=T)
        return dict(
            zh=f"甲、乙两数的比是 {a}:{b}，甲比乙少 {d}，乙是多少？",
            en=f"The ratio of A to B is {a}:{b}. A is {d} less than B. What is B?",
            thought="差÷份数差=每份，乙=每份×b。",
            body=f"ans = sp.Rational({d}, {b - a}) * {b}\n", expected=b * k)
    if sub == "total_given":
        A = a * k
        return dict(
            zh=f"甲、乙两数的比是 {a}:{b}，甲是 {A}，乙是多少？",
            en=f"The ratio of A to B is {a}:{b}. A is {A}. What is B?",
            thought="甲÷a=每份，再乘b得乙。",
            body=f"ans = sp.Rational({A}, {a}) * {b}\n", expected=b * k)
    return dict(
        zh=f"把 {T} 本图书按 {a}:{b} 分给甲、乙两班，甲、乙两班各分得多少本？",
        en=f"{T} books are shared between classes A and B in the ratio {a}:{b}. How many books do A and B each get?",
        thought="每份=总量÷总份数，再分别乘a和b。",
        body=f"ans = (sp.Rational({T}, {a + b}) * {a}, sp.Rational({T}, {a + b}) * {b})\n",
        expected=(a * k, b * k), multi=True)


def _average(rng, lang):
    sub = rng.choice(["new", "new", "need", "missing", "sum"])
    n = rng.randint(3, 6)
    a = rng.randint(70, 92)
    if sub == "new":
        b = rng.randint(60, 100)
        return dict(
            zh=f"小明前 {n} 次测验的平均分是 {a} 分，第 {n + 1} 次得 {b} 分，全部 {n + 1} 次的平均分是多少？",
            en=f"Xiaoming averaged {a} on his first {n} tests and scored {b} on test {n + 1}. What is his average over all {n + 1} tests?",
            thought="新平均=(前n次总分+新分数)÷(n+1)。",
            body=f"ans = sp.Rational({n * a + b}, {n + 1})\n", expected=Fraction(n * a + b, n + 1))
    if sub == "need":
        target = a + rng.randint(1, 4)
        return dict(
            zh=f"小红前 {n} 次测验的平均分是 {a} 分，她想让 {n + 1} 次的平均分达到 {target} 分，第 {n + 1} 次至少得多少分？",
            en=f"Xiaohong averaged {a} on her first {n} tests. To reach an average of {target} over {n + 1} tests, what score does she need on test {n + 1}?",
            thought="总分=(n+1)×目标平均，再减前n次总分。",
            body=f"ans = {n + 1}*{target} - {n}*{a}\n",
            expected=(n + 1) * target - n * a)
    if sub == "missing":
        m = 5
        avg = rng.randint(140, 160)
        four = 4 * avg - rng.randint(2, 15)
        return dict(
            zh=f"{m} 名同学的平均身高是 {avg} 厘米，其中 4 人的总身高是 {four} 厘米，第 5 名同学的身高是多少厘米？",
            en=f"The average height of {m} students is {avg} cm. The total height of 4 of them is {four} cm. What is the height of the 5th student in cm?",
            thought="总身高=平均×人数，再减去4人的总身高。",
            body=f"ans = sp.Rational({m * avg}) - sp.Rational({four})\n", expected=m * avg - four)
    return dict(
        zh=f"{n} 个数的平均数是 {a}，这 {n} 个数的总和是多少？",
        en=f"The average of {n} numbers is {a}. What is their total sum?",
        thought="总和=平均数×个数，别用除法。",
        body=f"ans = sp.Rational({n}) * {a}\n", expected=n * a)


def _equation(rng, lang):
    sub = rng.choice(["ax+b", "ax+b", "ax-b", "a(x+b)", "x/a+b", "word_mul", "percent_x"])
    a = rng.randint(2, 9)
    x = rng.randint(2, 18)
    b = rng.randint(1, 25)
    if sub == "ax+b":
        c = a * x + b
        return dict(
            zh=f"解方程：{a}x + {b} = {c}，x 等于多少？",
            en=f"Solve for x: {a}x + {b} = {c}.",
            thought="移项：ax=c−b，再两边除以a。",
            body=f"ans = sp.Rational({c} - {b}, {a})\n", expected=x)
    if sub == "ax-b":
        c = a * x - b
        return dict(
            zh=f"解方程：{a}x − {b} = {c}，x 等于多少？",
            en=f"Solve for x: {a}x - {b} = {c}.",
            thought="移项把−b变+b，再两边除以a。",
            body=f"ans = sp.Rational({c} + {b}, {a})\n", expected=x)
    if sub == "a(x+b)":
        c = a * (x + b)
        return dict(
            zh=f"解方程：{a}(x + {b}) = {c}，x 等于多少？",
            en=f"Solve for x: {a}(x + {b}) = {c}.",
            thought="先两边除以a，再减去b。",
            body=f"ans = sp.Rational({c}, {a}) - {b}\n", expected=x)
    if sub == "x/a+b":
        c = Fraction(x, a) + b
        if c.denominator != 1:
            x = a * rng.randint(2, 12)
            c = Fraction(x, a) + b
        c = int(c)
        return dict(
            zh=f"解方程：x/{a} + {b} = {c}，x 等于多少？",
            en=f"Solve for x: x/{a} + {b} = {c}.",
            thought="先两边减b，再两边乘a。",
            body=f"ans = sp.Rational({c} - {b}) * {a}\n", expected=x)
    if sub == "word_mul":
        c = a * x + b
        return dict(
            zh=f"一个数的 {a} 倍加上 {b} 等于 {c}，这个数是多少？",
            en=f"{a} times a number plus {b} equals {c}. What is the number?",
            thought="设这个数为x，列方程ax+b=c再解。",
            body=f"ans = sp.Rational({c} - {b}, {a})\n", expected=x)
    p = rng.choice([20, 25, 40, 50, 60, 75, 80])
    P = rng.choice([20, 40, 60, 80, 100, 120, 200])
    v = Fraction(P * p, 100)
    if v.denominator != 1:
        P = 200
        v = Fraction(P * p, 100)
    v = int(v)
    return dict(
        zh=f"某数的 {p}% 是 {v}，这个数是多少？",
        en=f"{p}% of a number is {v}. What is the number?",
        thought="已知部分和百分比，用部分÷百分比求整体。",
        body=f"ans = sp.Rational({v}) * 100 / {p}\n", expected=Fraction(v * 100, p))


def _rect(rng, lang):
    sub = rng.choice(["pa", "p_only", "a_only", "from_p", "from_a", "diff"])
    L = rng.randint(5, 20)
    W = rng.randint(3, 15)
    if L == W:
        W += 2
    if sub == "pa":
        return dict(
            zh=f"一个长方形长 {L} 米、宽 {W} 米，它的周长和面积各是多少？",
            en=f"A rectangle is {L} m long and {W} m wide. What are its perimeter (m) and area (m^2)?",
            thought="周长用2×(长+宽)，面积用长×宽，两个都算。",
            body=f"ans = (2*({L}+{W}), {L}*{W})\n",
            expected=(2 * (L + W), L * W), multi=True)
    if sub == "p_only":
        return dict(
            zh=f"一个长方形长 {L} 米、宽 {W} 米，它的周长是多少米？",
            en=f"A rectangle is {L} m long and {W} m wide. What is its perimeter in meters?",
            thought="求周长用2×(长+宽)，不是长×宽。",
            body=f"ans = 2*({L}+{W})\n", expected=2 * (L + W))
    if sub == "a_only":
        return dict(
            zh=f"一个长方形长 {L} 米、宽 {W} 米，它的面积是多少平方米？",
            en=f"A rectangle is {L} m long and {W} m wide. What is its area in square meters?",
            thought="求面积用长×宽，不是2×(长+宽)。",
            body=f"ans = {L}*{W}\n", expected=L * W)
    if sub == "from_p":
        P = 2 * (L + W)
        return dict(
            zh=f"一个长方形的周长是 {P} 米，长是 {L} 米，它的面积是多少平方米？",
            en=f"A rectangle has a perimeter of {P} m and a length of {L} m. What is its area in square meters?",
            thought="先由周长÷2−长求宽，再长×宽。",
            body=f"ans = (sp.Rational({P}, 2) - {L}) * {L}\n", expected=(P // 2 - L) * L)
    if sub == "from_a":
        A = L * W
        return dict(
            zh=f"一个长方形的面积是 {A} 平方米，长是 {L} 米，它的周长是多少米？",
            en=f"A rectangle has an area of {A} square meters and a length of {L} m. What is its perimeter in meters?",
            thought="先由面积÷长求宽，再算2×(长+宽)。",
            body=f"ans = 2 * ({L} + sp.Rational({A}, {L}))\n", expected=2 * (L + W))
    k = rng.randint(1, 5)
    W = rng.randint(3, 12)
    L = W + k
    A = L * W
    return dict(
        zh=f"一个长方形的长比宽多 {k} 米，面积是 {A} 平方米，它的周长是多少米？",
        en=f"A rectangle is {k} meters longer than it is wide. Its area is {A} square meters. What is its perimeter in meters?",
        thought="设宽为x，由x(x+k)=面积解出宽，再求周长。",
        body=f"x = (sp.sqrt({k}*{k} + 4*{A}) - {k}) / 2\nans = 2 * (x + (x + {k}))\n",
        expected=2 * (W + L))


def _circle(rng, lang):
    sub = rng.choice(["ca", "c_only", "a_only", "from_c_r", "from_c_a", "diam_a"])
    r = rng.randint(2, 12)
    pi = Fraction(314, 100)
    C = 2 * pi * r
    A = pi * r * r
    if sub == "ca":
        return dict(
            zh=f"一个圆的半径是 {r} 厘米，圆周率取 3.14，它的周长和面积各是多少？",
            en=f"A circle has a radius of {r} cm. Using pi = 3.14, what are its circumference (cm) and area (cm^2)?",
            thought="周长=2πr，面积=πr²，π取3.14。",
            body=f"ans = (2*sp.Rational(314,100)*{r}, sp.Rational(314,100)*{r}**2)\n",
            expected=(C, A), multi=True)
    if sub == "c_only":
        return dict(
            zh=f"一个圆的半径是 {r} 厘米，圆周率取 3.14，它的周长是多少厘米？",
            en=f"A circle has a radius of {r} cm. Using pi = 3.14, what is its circumference in cm?",
            thought="周长=2πr，不是πr²。",
            body=f"ans = 2*sp.Rational(314,100)*{r}\n", expected=C)
    if sub == "a_only":
        return dict(
            zh=f"一个圆的半径是 {r} 厘米，圆周率取 3.14，它的面积是多少平方厘米？",
            en=f"A circle has a radius of {r} cm. Using pi = 3.14, what is its area in cm^2?",
            thought="面积=πr²，不是2πr。",
            body=f"ans = sp.Rational(314,100)*{r}**2\n", expected=A)
    if sub == "from_c_r":
        return dict(
            zh=f"一个圆的周长是 {gn.num_str(C)} 厘米，圆周率取 3.14，它的半径是多少厘米？",
            en=f"A circle has a circumference of {gn.num_str(C)} cm. Using pi = 3.14, what is its radius in cm?",
            thought="半径=周长÷π÷2，别直接乘。",
            body=f"ans = sp.Rational('{gn.num_str(C)}') / sp.Rational(314,100) / 2\n", expected=r)
    if sub == "from_c_a":
        return dict(
            zh=f"一个圆的周长是 {gn.num_str(C)} 厘米，圆周率取 3.14，它的面积是多少平方厘米？",
            en=f"A circle has a circumference of {gn.num_str(C)} cm. Using pi = 3.14, what is its area in cm^2?",
            thought="先由周长÷π÷2求半径，再算πr²。",
            body=f"rr = sp.Rational('{gn.num_str(C)}') / sp.Rational(314,100) / 2\nans = sp.Rational(314,100)*rr**2\n",
            expected=A)
    d = 2 * r
    return dict(
        zh=f"一个圆的直径是 {d} 厘米，圆周率取 3.14，它的面积是多少平方厘米？",
        en=f"A circle has a diameter of {d} cm. Using pi = 3.14, what is its area in cm^2?",
        thought="先用直径÷2求半径，再算πr²。",
        body=f"ans = sp.Rational(314,100)*sp.Rational({d}, 2)**2\n", expected=A)


def _cuboid(rng, lang):
    sub = rng.choice(["vs", "vol", "surf", "open", "cut", "edge", "cost"])
    L = rng.randint(4, 15)
    W = rng.randint(3, 12)
    H = rng.randint(3, 10)
    V = L * W * H
    S = 2 * (L * W + L * H + W * H)
    if sub == "vs":
        return dict(
            zh=f"一个长方体长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米，它的体积和表面积各是多少？",
            en=f"A cuboid is {L} cm long, {W} cm wide and {H} cm high. What are its volume (cm^3) and surface area (cm^2)?",
            thought="体积=长×宽×高，表面积=2×(长×宽+长×高+宽×高)。",
            body=f"ans = ({L}*{W}*{H}, 2*({L}*{W}+{L}*{H}+{W}*{H}))\n",
            expected=(V, S), multi=True)
    if sub == "vol":
        return dict(
            zh=f"一个长方体长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米，它的体积是多少立方厘米？",
            en=f"A cuboid is {L} cm long, {W} cm wide and {H} cm high. What is its volume in cubic centimeters?",
            thought="求体积用长×宽×高，不能把三条棱相加。",
            body=f"ans = {L}*{W}*{H}\n", expected=V)
    if sub == "surf":
        return dict(
            zh=f"一个长方体长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米，它的表面积是多少平方厘米？",
            en=f"A cuboid is {L} cm long, {W} cm wide and {H} cm high. What is its surface area in square centimeters?",
            thought="表面积=2×(长×宽+长×高+宽×高)，别只算体积。",
            body=f"ans = 2*({L}*{W}+{L}*{H}+{W}*{H})\n", expected=S)
    if sub == "open":
        S_open = S - L * W
        return dict(
            zh=f"做一个无盖长方体鱼缸，长 {L} 分米、宽 {W} 分米、高 {H} 分米，需要多少平方分米玻璃？",
            en=f"An open-top rectangular fish tank is {L} dm long, {W} dm wide and {H} dm high. How many square decimeters of glass are needed?",
            thought="无盖只算一个底面：长×宽+2×(长×高+宽×高)。",
            body=f"ans = {L}*{W} + 2*({L}*{H}+{W}*{H})\n", expected=S_open)
    if sub == "cut":
        a = rng.choice([2, 3])
        cnt = (L // a) * (W // a) * (H // a)
        return dict(
            zh=f"一个长方体木块长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米，锯成棱长 {a} 厘米的小正方体，最多可以锯成多少个？",
            en=f"A wooden block is {L} cm long, {W} cm wide and {H} cm high. It is cut into cubes of edge {a} cm. At most how many cubes can be cut?",
            thought="小正方体个数=大长方体体积÷小正方体体积。",
            body=f"ans = ({L}//{a})*({W}//{a})*({H}//{a})\n", expected=cnt)
    if sub == "edge":
        return dict(
            zh=f"用铁丝做一个长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米的长方体框架，至少需要多少厘米铁丝？",
            en=f"A wire frame is made in the shape of a cuboid {L} cm long, {W} cm wide and {H} cm high. How many centimeters of wire are needed?",
            thought="棱长总和=4×(长+宽+高)，不是表面积。",
            body=f"ans = 4*({L}+{W}+{H})\n", expected=4 * (L + W + H))
    p = rng.randint(2, 9)
    return dict(
        zh=f"一个长方体纸箱长 {L} 分米、宽 {W} 分米、高 {H} 分米，在表面贴每平方分米 {p} 元的贴纸，需要多少元？",
        en=f"A cardboard box is {L} dm long, {W} dm wide and {H} dm high. Stickers cost ${p} per square decimeter of surface. How much does it cost to cover the surface?",
        thought="先算表面积2×(长×宽+长×高+宽×高)，再乘单价。",
        body=f"ans = 2*({L}*{W}+{L}*{H}+{W}*{H})*{p}\n", expected=S * p)


def _tri_trap(rng, lang):
    sub = rng.choice(["tri", "tri_h", "trap", "trap_h", "para", "square"])
    if sub == "tri":
        b = rng.choice([4, 6, 8, 10, 12, 14])
        h = rng.randint(3, 15)
        return dict(
            zh=f"一个三角形的底是 {b} 厘米，高是 {h} 厘米，面积是多少平方厘米？",
            en=f"A triangle has a base of {b} cm and a height of {h} cm. What is its area in cm^2?",
            thought="三角形面积=底×高÷2，别忘除以2。",
            body=f"ans = sp.Rational({b}*{h}, 2)\n", expected=Fraction(b * h, 2))
    if sub == "tri_h":
        h = rng.randint(3, 12)
        b = rng.choice([4, 6, 8, 10, 12])
        S = Fraction(b * h, 2)
        return dict(
            zh=f"一个三角形的面积是 {gn.num_str(S)} 平方厘米，底是 {b} 厘米，高是多少厘米？",
            en=f"A triangle has an area of {gn.num_str(S)} cm^2 and a base of {b} cm. What is its height in cm?",
            thought="高=面积×2÷底，不是面积÷底。",
            body=f"ans = sp.Rational('{gn.num_str(S)}') * 2 / {b}\n", expected=h)
    if sub == "trap":
        a = rng.randint(3, 12)
        b = rng.randint(a + 2, a + 10)
        h = rng.choice([4, 6, 8, 10])
        return dict(
            zh=f"一个梯形的上底是 {a} 厘米，下底是 {b} 厘米，高是 {h} 厘米，面积是多少平方厘米？",
            en=f"A trapezoid has top base {a} cm, bottom base {b} cm and height {h} cm. What is its area in cm^2?",
            thought="梯形面积=(上底+下底)×高÷2。",
            body=f"ans = sp.Rational(({a}+{b})*{h}, 2)\n", expected=Fraction((a + b) * h, 2))
    if sub == "trap_h":
        a = rng.choice([3, 5, 7, 9])
        b = rng.choice([7, 9, 11, 13])
        if (a + b) % 2:
            b += 1
        h = rng.choice([4, 6, 8])
        S = Fraction((a + b) * h, 2)
        return dict(
            zh=f"一个梯形的面积是 {gn.num_str(S)} 平方厘米，上底 {a} 厘米，下底 {b} 厘米，高是多少厘米？",
            en=f"A trapezoid has area {gn.num_str(S)} cm^2, top base {a} cm and bottom base {b} cm. What is its height in cm?",
            thought="高=面积×2÷(上底+下底)。",
            body=f"ans = sp.Rational('{gn.num_str(S)}') * 2 / ({a}+{b})\n", expected=h)
    if sub == "para":
        b = rng.randint(4, 15)
        h = rng.randint(3, 12)
        return dict(
            zh=f"一个平行四边形的底是 {b} 厘米，高是 {h} 厘米，面积是多少平方厘米？",
            en=f"A parallelogram has base {b} cm and height {h} cm. What is its area in cm^2?",
            thought="平行四边形面积=底×高，不除以2。",
            body=f"ans = {b}*{h}\n", expected=b * h)
    s = rng.randint(3, 15)
    return dict(
        zh=f"一个正方形的边长是 {s} 厘米，它的周长和面积各是多少？",
        en=f"A square has a side of {s} cm. What are its perimeter (cm) and area (cm^2)?",
        thought="正方形周长=4×边长，面积=边长×边长。",
        body=f"ans = (4*{s}, {s}*{s})\n", expected=(4 * s, s * s), multi=True)


def _sequence(rng, lang):
    sub = rng.choice(["nth", "sum", "index", "multi", "given_d"])
    a1 = rng.randint(1, 12)
    d = rng.randint(2, 9)
    n = rng.randint(6, 25)
    nth = a1 + (n - 1) * d
    S = n * a1 + n * (n - 1) // 2 * d
    if sub == "nth":
        return dict(
            zh=f"一个等差数列的首项是 {a1}，公差是 {d}，它的第 {n} 项是多少？",
            en=f"An arithmetic sequence has first term {a1} and common difference {d}. What is the {n}th term?",
            thought="第n项=首项+(n−1)×公差。",
            body=f"ans = {a1} + ({n}-1)*{d}\n", expected=nth)
    if sub == "sum":
        return dict(
            zh=f"一个等差数列的首项是 {a1}，公差是 {d}，它的前 {n} 项和是多少？",
            en=f"An arithmetic sequence has first term {a1} and common difference {d}. What is the sum of the first {n} terms?",
            thought="前n项和=n×首项+n(n−1)÷2×公差。",
            body=f"ans = {n}*{a1} + sp.Rational({n}*({n}-1), 2)*{d}\n", expected=S)
    if sub == "index":
        return dict(
            zh=f"一个等差数列的首项是 {a1}，公差是 {d}，第几项的值是 {nth}？",
            en=f"An arithmetic sequence has first term {a1} and common difference {d}. Which term equals {nth}?",
            thought="项数=(这一项−首项)÷公差+1。",
            body=f"ans = sp.Rational({nth} - {a1}, {d}) + 1\n", expected=n)
    if sub == "multi":
        return dict(
            zh=f"一个等差数列的首项是 {a1}，公差是 {d}，它的第 {n} 项和前 {n} 项和各是多少？",
            en=f"An arithmetic sequence has first term {a1} and common difference {d}. What are the {n}th term and the sum of the first {n} terms?",
            thought="先算第n项，再用前n项和公式。",
            body=f"ans = ({a1}+({n}-1)*{d}, {n}*{a1} + sp.Rational({n}*({n}-1), 2)*{d})\n",
            expected=(nth, S), multi=True)
    return dict(
        zh=f"一个等差数列的首项是 {a1}，前 {n} 项的和是 {S}，它的公差是多少？",
        en=f"An arithmetic sequence has first term {a1} and the sum of its first {n} terms is {S}. What is the common difference?",
        thought="由Sn=na1+n(n−1)d÷2反解d。",
        body=f"ans = sp.Rational({S} - {n}*{a1}) * 2 / ({n}*({n}-1))\n", expected=d)


def _work(rng, lang):
    sub = rng.choice(["coop", "coop", "a_first", "remaining", "find_b"])
    if sub == "coop":
        a, b = rng.sample(range(4, 25), 2)
        return dict(
            zh=f"一项工程甲单独做要 {a} 天，乙单独做要 {b} 天，两人合作需要多少天？",
            en=f"Worker A can finish a job in {a} days and worker B in {b} days. How many days do they need working together?",
            thought="合作时间=1÷(1/a+1/b)，不是a+b或平均。",
            body=f"ans = sp.Rational(1) / (sp.Rational(1, {a}) + sp.Rational(1, {b}))\n",
            expected=Fraction(a * b, a + b))
    if sub == "a_first":
        a, b = rng.sample(range(6, 25), 2)
        t = rng.randint(1, max(1, a - 2))
        return dict(
            zh=f"一项工程甲单独做要 {a} 天，乙单独做要 {b} 天。甲先做 {t} 天后，两人合作，还需要多少天完成？",
            en=f"Worker A can finish a job in {a} days and worker B in {b} days. After A works alone for {t} days, they work together. How many more days are needed?",
            thought="先算剩余1−t/a，再除以合作效率。",
            body=f"ans = (1 - sp.Rational({t}, {a})) / (sp.Rational(1, {a}) + sp.Rational(1, {b}))\n",
            expected=Fraction(b * (a - t), a + b))
    if sub == "remaining":
        a, b = rng.sample(range(6, 25), 2)
        t = rng.randint(1, 2)
        rem = 1 - t * (Fraction(1, a) + Fraction(1, b))
        if rem <= 0:
            t = 1
            rem = 1 - (Fraction(1, a) + Fraction(1, b))
        return dict(
            zh=f"一项工程甲单独做要 {a} 天，乙单独做要 {b} 天，两人合作 {t} 天后，还剩这项工程的几分之几？",
            en=f"Worker A can finish a job in {a} days and worker B in {b} days. After working together for {t} days, what fraction of the job is left?",
            thought="合作t天完成t×(1/a+1/b)，再用1减。",
            body=f"ans = 1 - {t}*(sp.Rational(1, {a}) + sp.Rational(1, {b}))\n", expected=rem)
    a, t, b = rng.choice([(12, 4, 6), (6, 2, 3), (15, 10, 30), (20, 4, 5), (18, 6, 9), (10, 5, 10), (24, 8, 12), (30, 10, 15)])
    return dict(
        zh=f"一项工程甲单独做要 {a} 天，两人合作 {t} 天完成，乙单独做需要多少天？",
        en=f"Worker A alone can finish a job in {a} days. Working together with B, the job takes {t} days. How many days does B need alone?",
        thought="乙效率=1/t−1/a，再取倒数求天数。",
        body=f"ans = sp.Rational(1) / (sp.Rational(1, {t}) - sp.Rational(1, {a}))\n", expected=b)


def _motion(rng, lang):
    sub = rng.choice(["dist", "speed", "time", "time", "meet", "catch", "avg"])
    v = rng.randint(30, 90)
    t = rng.randint(2, 9)
    s = v * t
    if sub == "dist":
        return dict(
            zh=f"一辆汽车以每小时 {v} 千米的速度行驶了 {t} 小时，行驶了多少千米？",
            en=f"A car travels at {v} km/h for {t} hours. How far does it travel in kilometers?",
            thought="路程=速度×时间，直接相乘。",
            body=f"ans = {v}*{t}\n", expected=s)
    if sub == "speed":
        return dict(
            zh=f"一辆汽车 {t} 小时行驶了 {s} 千米，它的速度是每小时多少千米？",
            en=f"A car covers {s} km in {t} hours. What is its speed in km/h?",
            thought="速度=路程÷时间，不是路程×时间。",
            body=f"ans = sp.Rational({s}, {t})\n", expected=v)
    if sub == "time":
        s2 = v * rng.randint(2, 12)
        t2 = s2 // v
        return dict(
            zh=f"一辆汽车 {t} 小时行驶 {s} 千米，照这样的速度，行驶 {s2} 千米需要几小时？",
            en=f"A car covers {s} km in {t} hours. At the same speed, how many hours does it need to cover {s2} km?",
            thought="先求速度=路程÷时间，再用路程÷速度。",
            body=f"ans = sp.Rational({s2}) / sp.Rational({s}, {t})\n", expected=t2)
    if sub == "meet":
        v1, v2 = rng.randint(30, 70), rng.randint(30, 70)
        t2 = rng.randint(2, 6)
        D = (v1 + v2) * t2
        return dict(
            zh=f"两地相距 {D} 千米，两车同时从两地相向而行，速度分别是每小时 {v1} 千米和 {v2} 千米，几小时后相遇？",
            en=f"Two cities are {D} km apart. Two cars leave at the same time toward each other at {v1} km/h and {v2} km/h. In how many hours do they meet?",
            thought="相遇时间=总路程÷速度和，不是速度差。",
            body=f"ans = sp.Rational({D}) / ({v1}+{v2})\n", expected=t2)
    if sub == "catch":
        v1 = rng.randint(50, 80)
        v2 = rng.randint(20, 45)
        t2 = rng.randint(2, 8)
        D = (v1 - v2) * t2
        return dict(
            zh=f"甲在乙后面 {D} 米，甲每秒行 {v1} 米，乙每秒行 {v2} 米，两人同向而行，甲几秒追上乙？",
            en=f"A is {D} meters behind B. A moves at {v1} m/s and B at {v2} m/s in the same direction. How many seconds does A need to catch B?",
            thought="追及时间=路程差÷速度差，不是速度和。",
            body=f"ans = sp.Rational({D}) / ({v1}-{v2})\n", expected=t2)
    v1, v2 = rng.randint(3, 12), rng.randint(3, 12)
    if v1 == v2:
        v2 += 2
    return dict(
        zh=f"小明上山每小时走 {v1} 千米，沿原路下山每小时走 {v2} 千米，他往返的平均速度是每小时多少千米？",
        en=f"A hiker goes uphill at {v1} km/h and returns along the same route at {v2} km/h. What is the average speed for the round trip in km/h?",
        thought="往返平均速度=总路程÷总时间，不是两速度平均。",
        body=f"ans = sp.Rational(2)*{v1}*{v2} / ({v1}+{v2})\n", expected=Fraction(2 * v1 * v2, v1 + v2))


def _shopping(rng, lang):
    sub = rng.choice(["change", "change", "total", "unit", "two_items", "multi"])
    p = rng.randint(3, 20)
    n = rng.randint(2, 9)
    M = p * n + rng.randint(5, 60)
    if sub == "change":
        return dict(
            zh=f"小明有 {M} 元钱，买了 {n} 本笔记本，每本 {p} 元，还剩多少钱？",
            en=f"Xiaoming has ${M}. He buys {n} notebooks at ${p} each. How much money is left in dollars?",
            thought="先算总价=单价×数量，再用总钱数减总价。",
            body=f"ans = {M} - {n}*{p}\n", expected=M - n * p)
    if sub == "total":
        return dict(
            zh=f"每本笔记本 {p} 元，买 {n} 本一共需要多少元？",
            en=f"A notebook costs ${p}. How much do {n} notebooks cost in dollars?",
            thought="总价=单价×数量，直接相乘。",
            body=f"ans = {n}*{p}\n", expected=n * p)
    if sub == "unit":
        return dict(
            zh=f"买 {n} 本同样的笔记本一共花了 {n * p} 元，每本多少元？",
            en=f"{n} identical notebooks cost ${n * p} in total. What is the price of one notebook in dollars?",
            thought="单价=总价÷数量，不是总价×数量。",
            body=f"ans = sp.Rational({n * p}, {n})\n", expected=p)
    if sub == "two_items":
        p1, p2 = rng.randint(2, 12), rng.randint(3, 15)
        n1, n2 = rng.randint(2, 8), rng.randint(2, 6)
        return dict(
            zh=f"买了 {n1} 支铅笔，每支 {p1} 元；又买了 {n2} 本练习本，每本 {p2} 元。一共花了多少元？",
            en=f"Someone buys {n1} pencils at ${p1} each and {n2} exercise books at ${p2} each. What is the total cost in dollars?",
            thought="分别算两种商品的总价，再相加。",
            body=f"ans = {n1}*{p1} + {n2}*{p2}\n", expected=n1 * p1 + n2 * p2)
    return dict(
        zh=f"小明有 {M} 元钱，买了 {n} 本笔记本，每本 {p} 元，总价和剩下的钱各是多少元？",
        en=f"Xiaoming has ${M}. He buys {n} notebooks at ${p} each. What are the total cost and the money left, in dollars?",
        thought="总价=单价×数量，剩余=总钱数−总价。",
        body=f"ans = ({n}*{p}, {M} - {n}*{p})\n", expected=(n * p, M - n * p), multi=True)


def _chicken_contest(rng, lang):
    sub = rng.choice(["chicken", "contest_all", "contest_answered"])
    if sub == "chicken":
        H = rng.randint(8, 30)
        R = rng.randint(2, H - 2)
        L = 2 * H + 2 * R
        ask_r = rng.random() < 0.5
        if ask_r:
            return dict(
                zh=f"鸡兔同笼，共有 {H} 个头、{L} 只脚，兔有多少只？",
                en=f"A cage has chickens and rabbits: {H} heads and {L} legs in total. How many rabbits are there?",
                thought="兔=(脚数−2×头数)÷2，鸡=头数−兔。",
                body=f"ans = (sp.Rational({L}) - 2*{H}) / 2\n", expected=R)
        return dict(
            zh=f"鸡兔同笼，共有 {H} 个头、{L} 只脚，鸡有多少只？",
            en=f"A cage has chickens and rabbits: {H} heads and {L} legs in total. How many chickens are there?",
            thought="先求兔=(脚数−2×头数)÷2，再用头数减兔。",
            body=f"ans = {H} - (sp.Rational({L}) - 2*{H}) / 2\n", expected=H - R)
    if sub == "contest_all":
        Q = rng.randint(10, 30)
        c = rng.randint(5, Q - 3)
        p, q = rng.choice([(4, 1), (5, 2), (3, 1), (10, 5)])
        S = p * c - q * (Q - c)
        return dict(
            zh=f"一次竞赛共 {Q} 道题，答对一题得 {p} 分，答错一题扣 {q} 分，小明全部作答得了 {S} 分，他答对了多少道题？",
            en=f"A contest has {Q} questions. Each correct answer earns {p} points and each wrong answer loses {q} points. Xiaoming answered all questions and scored {S}. How many did he answer correctly?",
            thought="设答对x题，列方程px−q(Q−x)=得分。",
            body=f"ans = (sp.Rational({S}) + {q}*{Q}) / ({p}+{q})\n", expected=c)
    k = rng.randint(12, 25)
    c = rng.randint(5, k - 3)
    p, q = rng.choice([(4, 1), (5, 2), (3, 1)])
    S = p * c - q * (k - c)
    return dict(
        zh=f"一次竞赛共 25 道题，答对一题得 {p} 分，答错一题扣 {q} 分，不答不得分。小明答了 {k} 道题，共得 {S} 分，他答对了多少道题？",
        en=f"A contest has 25 questions. A correct answer earns {p} points, a wrong answer loses {q} points, and unanswered questions earn 0. Xiaoming answered {k} questions and scored {S}. How many did he answer correctly?",
        thought="设答对x题，列方程px−q(k−x)=得分。",
        body=f"ans = (sp.Rational({S}) + {q}*{k}) / ({p}+{q})\n", expected=c)


def _fraction_book(rng, lang):
    sub = rng.choice(["rem", "read_frac"])
    a = rng.choice([2, 3, 4])
    b = rng.choice([3, 4, 5])
    if sub == "rem":
        k = rng.randint(10, 40)
        T = a * b * k
        R = (a - 1) * (b - 1) * k
        return dict(
            zh=f"一本书，第一天看了全书的 1/{a}，第二天看了余下的 1/{b}，还剩 {R} 页没看，这本书共有多少页？",
            en=f"Someone reads 1/{a} of a book on day 1 and 1/{b} of the remaining pages on day 2. {R} pages are still unread. How many pages does the book have?",
            thought="先求剩下的分率，再用剩页数除。",
            body=f"ans = sp.Rational({R}) / ((1 - sp.Rational(1, {a})) * (1 - sp.Rational(1, {b})))\n", expected=T)
    frac = Fraction(1, a) + Fraction(a - 1, a) * Fraction(1, b)
    return dict(
        zh=f"一本书，第一天看了全书的 1/{a}，第二天看了余下的 1/{b}，两天共看了全书的几分之几？",
        en=f"Someone reads 1/{a} of a book on day 1 and 1/{b} of the remaining pages on day 2. What fraction of the whole book has been read?",
        thought="第二天看的是余下的1/b，不是全书的1/b。",
        body=f"ans = sp.Rational(1, {a}) + (1 - sp.Rational(1, {a})) * sp.Rational(1, {b})\n", expected=frac)


def _data(rng, lang):
    sub = rng.choice(["avg_list", "class_pct", "compare_pct"])
    if sub == "avg_list":
        n = rng.randint(4, 6)
        vals = [rng.randint(10, 99) for _ in range(n)]
        S = sum(vals)
        lst = "、".join(str(x) for x in vals)
        return dict(
            zh=f"一组数据：{lst}。这组数据的平均数是多少？",
            en=f"A data set is: {', '.join(str(x) for x in vals)}. What is the mean?",
            thought="平均数=数据总和÷数据个数。",
            body=f"ans = sp.Rational({S}, {n})\n", expected=Fraction(S, n))
    if sub == "class_pct":
        N = rng.choice([40, 50, 60, 80, 100])
        p = rng.choice([20, 25, 30, 40, 45, 55, 60, 75, 80])
        return dict(
            zh=f"某班有 {N} 名学生，男生占 {p}%，男生有多少人？",
            en=f"A class has {N} students and {p}% of them are boys. How many boys are there?",
            thought="男生人数=总人数×百分比，用乘法。",
            body=f"ans = sp.Rational({N}) * sp.Rational({p}, 100)\n", expected=Fraction(N * p, 100))
    a = rng.randint(20, 80)
    b = rng.randint(10, a - 2)
    return dict(
        zh=f"甲有 {a} 元，乙有 {b} 元，甲比乙多百分之几？",
        en=f"A has ${a} and B has ${b}. By what percent is A's amount greater than B's?",
        thought="多百分之几=(甲−乙)÷乙×100%。",
        body=f"ans = sp.Rational({a} - {b}) * 100 / {b}\n", expected=Fraction((a - b) * 100, b))


def _func_eval(rng, lang):
    sub = rng.choice(["lin", "quad", "solve"])
    a = rng.randint(2, 9)
    b = rng.randint(-12, 12)
    if sub == "lin":
        v = rng.randint(-6, 10)
        bstr = f"+ {b}" if b >= 0 else f"- {abs(b)}"
        return dict(
            zh=f"已知 f(x) = {a}x {bstr}，求 f({v}) 的值。",
            en=f"Given f(x) = {a}x {'+' if b >= 0 else '-'} {abs(b)}, find f({v}).",
            thought="把 x 的值代入式子，先乘再加。",
            body=f"ans = {a}*({v}) + ({b})\n", expected=a * v + b)
    if sub == "quad":
        v = rng.choice([-3, -2, -1, 2, 3])
        c = rng.randint(-10, 10)
        return dict(
            zh=f"已知 f(x) = {a}x² {'+' if b >= 0 else '-'} {abs(b)}x {'+' if c >= 0 else '-'} {abs(c)}，求 f({v}) 的值。",
            en=f"Given f(x) = {a}x^2 {'+' if b >= 0 else '-'} {abs(b)}x {'+' if c >= 0 else '-'} {abs(c)}, find f({v}).",
            thought="把 x 的值代入，注意负数平方再乘系数。",
            body=f"ans = {a}*({v})**2 + ({b})*({v}) + ({c})\n", expected=a * v * v + b * v + c)
    x = rng.randint(2, 15)
    y = a * x + b
    bstr = f"+ {b}" if b >= 0 else f"- {abs(b)}"
    return dict(
        zh=f"已知 f(x) = {a}x {bstr}，若 f(x) = {y}，则 x 等于多少？",
        en=f"Given f(x) = {a}x {'+' if b >= 0 else '-'} {abs(b)}, if f(x) = {y}, what is x?",
        thought="令f(x)=y列方程，移项再除以a。",
        body=f"ans = sp.Rational({y} - {b}, {a})\n", expected=x)


def _taxi(rng, lang):
    sub = rng.choice(["cost", "distance"])
    base = rng.choice([6, 8, 10, 12])
    k = rng.choice([2, 3])
    r = rng.choice([1, 2, 3, 4])
    d = rng.randint(k + 2, k + 20)
    C = base + (d - k) * r
    if sub == "cost":
        return dict(
            zh=f"某市出租车起步价是 {base} 元（{k} 千米以内），超过 {k} 千米的部分每千米 {r} 元。乘坐 {d} 千米应付多少元？",
            en=f"A taxi charges ${base} for the first {k} km and ${r} per km beyond {k} km. How much does a {d} km ride cost in dollars?",
            thought="先算超出里程(d−k)，乘单价再加起步价。",
            body=f"ans = {base} + ({d}-{k})*{r}\n", expected=C)
    return dict(
        zh=f"某市出租车起步价是 {base} 元（{k} 千米以内），超过 {k} 千米的部分每千米 {r} 元。乘车付了 {C} 元，行驶了多少千米？",
        en=f"A taxi charges ${base} for the first {k} km and ${r} per km beyond {k} km. A ride costs ${C}. How many kilometers was the ride?",
        thought="先减起步价，再除以超出单价，加起步里程。",
        body=f"ans = {k} + sp.Rational({C} - {base}, {r})\n", expected=d)


_FAMILY_FUNCS = {
    "discount": _discount, "ratio_alloc": _ratio_alloc, "average": _average, "equation": _equation,
    "rect": _rect, "circle": _circle, "cuboid": _cuboid, "tri_trap": _tri_trap, "sequence": _sequence,
    "work": _work, "motion": _motion, "shopping": _shopping, "chicken_contest": _chicken_contest,
    "fraction_book": _fraction_book, "data": _data, "func_eval": _func_eval, "taxi": _taxi,
}


def build_comprehend_conversation(seed: int, force_family=None, force_lang=None):
    rng = random.Random(seed)
    fam = force_family or rng.choices(FAMILIES, weights=FAMILY_WEIGHTS, k=1)[0]
    lang = force_lang or ("zh" if rng.random() < 0.65 else "en")
    it = _FAMILY_FUNCS[fam](rng, lang)
    multi = bool(it.get("multi"))
    if multi:
        code = "import sympy as sp\n" + it["body"] + MULTI_TAIL
        gold = ", ".join(gn.num_str(v) for v in it["expected"])
    else:
        code = "import sympy as sp\n" + it["body"] + gn.TAIL
        gold = gn.num_str(it["expected"])
    stdout, stderr, rc, timed_out = gd.run_inprocess(code)
    assert rc == 0 and not timed_out, f"comprehend code failed: {it['zh']}\n{code}\n{stderr}"
    out = stdout.strip()
    assert answers_equal(f"答：{out}", f"答：{gold}"), f"comprehend gold mismatch: {out} vs {gold} | {it['zh']} | {code}"
    segs = [
        ("user", TOOL_PROMPT.format(question=it[lang])),
        ("assistant", f"思路: {it['thought']}\n```python\n{code}\n```"),
        ("tool", format_tool_output(stdout, "", 0)),
        ("assistant", f"答：{out}"),
    ]
    meta = {"domain": f"cmp_{fam}", "sub": fam, "mode": "cmp_tool", "category": "comprehend",
            "lang": lang, "gold": out, "question": it[lang], "thought": it["thought"]}
    return segs, meta


if __name__ == "__main__":
    import collections
    cnt = collections.Counter()
    for i in range(600):
        segs, meta = build_comprehend_conversation(500000 + i * 7919)
        cnt[(meta["domain"], meta["lang"])] += 1
    for k, v in sorted(cnt.items()):
        print(k, v)
