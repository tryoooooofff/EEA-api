"""Formula-selection / condition-relation CoT data for NLA-M0.1-flash-preview.

Targets the "grab numbers and force a familiar formula" failure mode:
  * same numbers, different asked quantity -> different formula (cuboid volume/surface/cut/edge-sum,
    circle circumference/area, sequence nth/sum/index, work cooperation/staged, discount forward/inverse,
    direct/inverse proportion, taxi cost/distance, meeting/catch-up, ratio part/difference)
  * multi-step but answerable problems that previously triggered false refusal
    (rectangle width relation + area -> perimeter, uphill/downhill average speed, partial sums)
Thoughts state the relation/formula choice, not just a label.
"""
import random
from fractions import Fraction

import sympy as sp

from . import gen_data as gd
from . import gen_new as gn
from .common import answers_equal, format_tool_output
from .gen_cot import TOOL_PROMPT

FAMILIES = [
    "cuboid", "rect", "circle", "seq", "work", "price", "proportion",
    "taxi", "motion", "func", "ratio", "average", "twostep",
]
FAMILY_WEIGHTS = [0.14, 0.10, 0.08, 0.10, 0.10, 0.08, 0.07, 0.08, 0.08, 0.05, 0.05, 0.04, 0.03]


def _q(lang, zh, en):
    return zh if lang == "zh" else en


def _cuboid(rng, lang):
    L = rng.randint(4, 15)
    W = rng.randint(3, 12)
    H = rng.randint(3, 10)
    sub = rng.choice(["vol", "surf", "open", "cut", "edge"])
    if sub == "vol":
        return dict(
            zh=f"一个长方体长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米，它的体积是多少立方厘米？",
            en=f"A cuboid is {L} cm long, {W} cm wide and {H} cm high. What is its volume in cubic centimeters?",
            thought="求体积用长×宽×高，不能把三个棱长相加。",
            body=f"ans = {L}*{W}*{H}\n", expected=Fraction(L * W * H))
    if sub == "surf":
        return dict(
            zh=f"一个长方体长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米，它的表面积是多少平方厘米？",
            en=f"A cuboid is {L} cm long, {W} cm wide and {H} cm high. What is its surface area in square centimeters?",
            thought="表面积=2×(长×宽+长×高+宽×高)，别只算体积。",
            body=f"ans = 2*({L}*{W}+{L}*{H}+{W}*{H})\n",
            expected=Fraction(2 * (L * W + L * H + W * H)))
    if sub == "open":
        return dict(
            zh=f"做一个无盖长方体鱼缸，长 {L} 分米、宽 {W} 分米、高 {H} 分米，需要多少平方分米玻璃？",
            en=f"An open-top rectangular fish tank is {L} dm long, {W} dm wide and {H} dm high. How many square decimeters of glass are needed?",
            thought="无盖只算一个底面：长×宽+2×(长×高+宽×高)。",
            body=f"ans = {L}*{W}+2*({L}*{H}+{W}*{H})\n",
            expected=Fraction(L * W + 2 * (L * H + W * H)))
    if sub == "cut":
        a = rng.choice([1, 2, 3])
        L = a * rng.randint(3, 8)
        W = a * rng.randint(3, 7)
        H = a * rng.randint(2, 6)
        return dict(
            zh=f"一个长方体木块长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米，锯成棱长 {a} 厘米的小正方体，最多可以锯成多少个？",
            en=f"A wooden block is {L} cm long, {W} cm wide and {H} cm high. It is cut into cubes of edge {a} cm. At most how many cubes can be cut?",
            thought="小正方体个数=大长方体体积÷小正方体体积。",
            body=f"ans = sp.Rational({L}*{W}*{H}, {a}**3)\n",
            expected=Fraction(L * W * H, a ** 3))
    return dict(
        zh=f"用铁丝做一个长 {L} 厘米、宽 {W} 厘米、高 {H} 厘米的长方体框架，至少需要多少厘米铁丝？",
        en=f"A wire frame is made in the shape of a cuboid {L} cm long, {W} cm wide and {H} cm high. How many centimeters of wire are needed?",
        thought="棱长总和=4×(长+宽+高)，不是表面积。",
        body=f"ans = 4*({L}+{W}+{H})\n", expected=Fraction(4 * (L + W + H)))


def _rect(rng, lang):
    sub = rng.choice(["area", "perimeter", "from_p", "from_area", "diff_perimeter"])
    if sub == "area":
        L = rng.randint(6, 30)
        W = rng.randint(4, 20)
        return dict(
            zh=f"一个长方形长 {L} 米、宽 {W} 米，它的面积是多少平方米？",
            en=f"A rectangle is {L} m long and {W} m wide. What is its area in square meters?",
            thought="求面积用长×宽，不是2×(长+宽)。",
            body=f"ans = {L}*{W}\n", expected=Fraction(L * W))
    if sub == "perimeter":
        L = rng.randint(6, 30)
        W = rng.randint(4, 20)
        return dict(
            zh=f"一个长方形长 {L} 米、宽 {W} 米，它的周长是多少米？",
            en=f"A rectangle is {L} m long and {W} m wide. What is its perimeter in meters?",
            thought="求周长用2×(长+宽)，不是长×宽。",
            body=f"ans = 2*({L}+{W})\n", expected=Fraction(2 * (L + W)))
    if sub == "from_p":
        L = rng.randint(8, 20)
        W = rng.randint(4, L - 2)
        P = 2 * (L + W)
        return dict(
            zh=f"一个长方形的周长是 {P} 米，长是 {L} 米，它的面积是多少平方米？",
            en=f"A rectangle has a perimeter of {P} m and a length of {L} m. What is its area in square meters?",
            thought="先由周长÷2−长求宽，再长×宽。",
            body=f"ans = {L}*sp.Rational({P}, 2)-{L}*{L}\n", expected=Fraction(L * W))
    if sub == "from_area":
        L = rng.randint(6, 20)
        W = rng.randint(3, 12)
        A = L * W
        return dict(
            zh=f"一个长方形的面积是 {A} 平方米，长是 {L} 米，它的周长是多少米？",
            en=f"A rectangle has an area of {A} square meters and a length of {L} m. What is its perimeter in meters?",
            thought="先由面积÷长求宽，再算2×(长+宽)。",
            body=f"ans = 2*({L}+sp.Rational({A}, {L}))\n", expected=Fraction(2 * (L + W)))
    W = rng.randint(4, 15)
    k = rng.randint(2, 8)
    L = W + k
    A = L * W
    return dict(
        zh=f"一个长方形的长比宽多 {k} 米，面积是 {A} 平方米，它的周长是多少米？",
        en=f"A rectangle is {k} meters longer than it is wide. Its area is {A} square meters. What is its perimeter in meters?",
        thought="设宽为x，由x(x+k)=面积解出宽，再求周长。",
        body=f"x = sp.Symbol('x')\nw = [s for s in sp.solve(sp.Eq(x*(x+{k}), {A}), x) if s > 0][0]\nans = 2*(w+(w+{k}))\n",
        expected=Fraction(2 * (L + W)))


def _circle(rng, lang):
    r = rng.randint(2, 12)
    pi = Fraction(314, 100)
    sub = rng.choice(["cr", "ca", "from_c_r", "from_c_a"])
    if sub == "cr":
        return dict(
            zh=f"一个圆的半径是 {r} 厘米，圆周率取 3.14，它的周长是多少厘米？",
            en=f"A circle has a radius of {r} cm. Using pi = 3.14, what is its circumference in centimeters?",
            thought="求周长用2πr，不是πr²。",
            body=f"ans = 2*sp.Rational('3.14')*{r}\n", expected=2 * pi * r)
    if sub == "ca":
        return dict(
            zh=f"一个圆的半径是 {r} 厘米，圆周率取 3.14，它的面积是多少平方厘米？",
            en=f"A circle has a radius of {r} cm. Using pi = 3.14, what is its area in square centimeters?",
            thought="求面积用πr²，不是2πr。",
            body=f"ans = sp.Rational('3.14')*{r}**2\n", expected=pi * r * r)
    C = 2 * pi * r
    cs = gn.num_str(C)
    if sub == "from_c_r":
        return dict(
            zh=f"一个圆的周长是 {cs} 厘米，圆周率取 3.14，它的半径是多少厘米？",
            en=f"A circle has a circumference of {cs} cm. Using pi = 3.14, what is its radius in centimeters?",
            thought="半径=周长÷π÷2，别直接除以π。",
            body=f"ans = sp.Rational('{cs}')/sp.Rational('3.14')/2\n", expected=Fraction(r))
    return dict(
        zh=f"一个圆的周长是 {cs} 厘米，圆周率取 3.14，它的面积是多少平方厘米？",
        en=f"A circle has a circumference of {cs} cm. Using pi = 3.14, what is its area in square centimeters?",
        thought="先由周长÷2π求半径，再用πr²求面积。",
        body=f"ans = sp.Rational('3.14')*(sp.Rational('{cs}')/(2*sp.Rational('3.14')))**2\n", expected=pi * r * r)


def _seq(rng, lang):
    a1 = rng.randint(2, 25)
    d = rng.randint(2, 9)
    n = rng.randint(6, 20)
    sub = rng.choice(["nth", "sum", "index", "partial"])
    if sub == "nth":
        return dict(
            zh=f"一个等差数列的首项是 {a1}，公差是 {d}，它的第 {n} 项是多少？",
            en=f"An arithmetic sequence has first term {a1} and common difference {d}. What is the {n}th term?",
            thought="第n项=a1+(n−1)d，不是求和公式。",
            body=f"ans = {a1}+({n}-1)*{d}\n", expected=Fraction(a1 + (n - 1) * d))
    if sub == "sum":
        return dict(
            zh=f"一个等差数列的首项是 {a1}，公差是 {d}，前 {n} 项的和是多少？",
            en=f"An arithmetic sequence has first term {a1} and common difference {d}. What is the sum of the first {n} terms?",
            thought="求和=na1+n(n−1)d÷2，别只算第n项。",
            body=f"ans = sp.Rational({n}*(2*{a1}+({n}-1)*{d}), 2)\n",
            expected=Fraction(n * (2 * a1 + (n - 1) * d), 2))
    if sub == "index":
        target = a1 + (n - 1) * d
        return dict(
            zh=f"一个等差数列的首项是 {a1}，公差是 {d}，第几项的值是 {target}？",
            en=f"An arithmetic sequence has first term {a1} and common difference {d}. Which term equals {target}?",
            thought="由a1+(n−1)d=该值反解项数n。",
            body=f"ans = sp.Rational({target}-{a1}, {d})+1\n", expected=Fraction(n))
    S4 = 4 * a1 + 6 * d
    S8 = 8 * a1 + 28 * d
    return dict(
        zh=f"一个等差数列前 4 项的和是 {S4}，前 8 项的和是 {S8}，它的第 10 项是多少？",
        en=f"The sum of the first 4 terms of an arithmetic sequence is {S4}, and the sum of the first 8 terms is {S8}. What is the 10th term?",
        thought="用前n项和列两个方程求首项和公差，再算第10项。",
        body=("a, d = sp.symbols('a d')\n"
              f"sol = sp.solve([sp.Eq(4*(2*a+3*d)/2, {S4}), sp.Eq(8*(2*a+7*d)/2, {S8})], [a, d], dict=True)[0]\n"
              "ans = sol[a]+9*sol[d]\n"),
        expected=Fraction(a1 + 9 * d))


def _work(rng, lang):
    a = rng.randint(6, 24)
    b = rng.randint(6, 30)
    if b == a:
        b += 3
    sub = rng.choice(["coop", "a_then_coop", "coop_then_a", "a_then_b"])
    if sub == "coop":
        return dict(
            zh=f"一项工程甲单独做要 {a} 天，乙单独做要 {b} 天，两人合作需要多少天完成？",
            en=f"Worker A can finish a job in {a} days and worker B in {b} days. How many days do they need working together?",
            thought="合作时间=1÷(1/a+1/b)，不是直接平均。",
            body=f"ans = sp.Rational({a}*{b}, {a}+{b})\n", expected=Fraction(a * b, a + b))
    if sub == "a_then_coop":
        t = rng.randint(1, a - 2)
        return dict(
            zh=f"一项工程甲单独做要 {a} 天，乙单独做要 {b} 天。甲先做 {t} 天后，两人合作，还需要多少天完成？",
            en=f"Worker A can finish a job in {a} days and worker B in {b} days. A works alone for {t} days, then they work together. How many more days are needed?",
            thought="先算甲已做t/a，剩余量÷合作效率和。",
            body=f"ans = sp.Rational((1-sp.Rational({t}, {a})), (sp.Rational(1, {a})+sp.Rational(1, {b})))\n",
            expected=Fraction((a - t) * b, a + b))
    if sub == "coop_then_a":
        t = rng.randint(1, 2)
        return dict(
            zh=f"一项工程甲单独做要 {a} 天，乙单独做要 {b} 天。两人合作 {t} 天后，剩下的由甲单独做，甲还需要多少天？",
            en=f"Worker A can finish a job in {a} days and worker B in {b} days. After working together for {t} {'day' if t == 1 else 'days'}, A finishes the rest alone. How many more days does A need?",
            thought="剩余量=1−合作t天完成量，再除以甲效率。",
            body=f"ans = sp.Rational(1-{t}*(sp.Rational(1, {a})+sp.Rational(1, {b})), sp.Rational(1, {a}))\n",
            expected=Fraction((a * b - t * (a + b)), b))
    t = rng.randint(1, a - 2)
    return dict(
        zh=f"一项工程甲单独做要 {a} 天，乙单独做要 {b} 天。甲先做 {t} 天后，剩下的由乙单独做，乙还需要多少天？",
        en=f"Worker A can finish a job in {a} days and worker B in {b} days. A works for {t} days, then B finishes the rest alone. How many more days does B need?",
        thought="剩余量=1−t/a，再除以乙效率1/b。",
        body=f"ans = sp.Rational(1-sp.Rational({t}, {a}), sp.Rational(1, {b}))\n",
        expected=Fraction((a - t) * b, a))


def _price(rng, lang):
    p = rng.choice([80, 120, 160, 200, 240, 300, 400])
    fold = rng.choice([6, 7, 8, 9])
    sub = rng.choice(["sale", "discount", "original", "raise_drop"])
    if sub == "sale":
        return dict(
            zh=f"一件衣服原价 {p} 元，打 {fold} 折出售，现价是多少元？",
            en=f"A jacket costs ${p} and is sold at {fold * 10}% of its original price. What is the sale price in dollars?",
            thought="现价=原价×折扣（打几折就乘十分之几）。",
            body=f"ans = sp.Rational({p}*{fold}, 10)\n", expected=Fraction(p * fold, 10))
    if sub == "discount":
        return dict(
            zh=f"一件衣服原价 {p} 元，打 {fold} 折出售，便宜了多少元？",
            en=f"A jacket costs ${p} and is discounted by {(10 - fold) * 10}%. How many dollars is the discount?",
            thought="便宜的钱=原价×(1−折扣)，不是原价×折扣。",
            body=f"ans = sp.Rational({p}*(10-{fold}), 10)\n", expected=Fraction(p * (10 - fold), 10))
    if sub == "original":
        s = Fraction(p * fold, 10)
        ss = gn.num_str(s)
        return dict(
            zh=f"一件衣服打 {fold} 折后售价 {ss} 元，它的原价是多少元？",
            en=f"A jacket is sold at {fold * 10}% of its original price for ${ss}. What was the original price in dollars?",
            thought="已知现价和折扣，原价=现价÷折扣。",
            body=f"ans = sp.Rational('{ss}')/sp.Rational({fold}, 10)\n", expected=Fraction(p))
    u = rng.choice([10, 20, 25])
    d = rng.choice([10, 20, 25])
    base = rng.choice([200, 300, 400, 500])
    expected = Fraction(base) * (1 + Fraction(u, 100)) * (1 - Fraction(d, 100))
    return dict(
        zh=f"一件商品原价 {base} 元，先涨价 {u}%，再打 {10 - d // 10} 折，现价是多少元？",
        en=f"An item costs ${base}. Its price is first raised by {u}%, then discounted by {d}%. What is the final price in dollars?",
        thought="先乘(1+涨价率)，再乘(1−降价率)，两步不能合并。",
        body=f"ans = {base}*(1+sp.Rational({u}, 100))*(1-sp.Rational({d}, 100))\n", expected=expected)


def _proportion(rng, lang):
    x1 = rng.randint(2, 12)
    y1 = rng.randint(2, 30)
    x2 = rng.randint(2, 12)
    if x2 == x1:
        x2 += 1
    sub = rng.choice(["direct", "inverse"])
    if sub == "direct":
        return dict(
            zh=f"已知 y 与 x 成正比例，当 x = {x1} 时 y = {y1}，当 x = {x2} 时 y 是多少？",
            en=f"y is directly proportional to x. When x = {x1}, y = {y1}. What is y when x = {x2}?",
            thought="正比例y=kx，先求k=y÷x，再乘新x。",
            body=f"ans = sp.Rational({y1}, {x1})*{x2}\n", expected=Fraction(y1 * x2, x1))
    return dict(
        zh=f"已知 y 与 x 成反比例，当 x = {x1} 时 y = {y1}，当 x = {x2} 时 y 是多少？",
        en=f"y is inversely proportional to x. When x = {x1}, y = {y1}. What is y when x = {x2}?",
        thought="反比例xy=k，先求k=x×y，再除以新x。",
        body=f"ans = sp.Rational({x1}*{y1}, {x2})\n", expected=Fraction(x1 * y1, x2))


def _taxi(rng, lang):
    b = rng.choice([6, 8, 10, 12])
    c = rng.choice([2, 3, 4])
    r = rng.choice(["1.5", "1.8", "2", "2.5"])
    d = c + rng.randint(2, 10)
    rf = Fraction(r)
    cost = Fraction(b) + (d - c) * rf
    cs = gn.num_str(cost)
    sub = rng.choice(["cost", "dist"])
    if sub == "cost":
        return dict(
            zh=f"某市出租车起步价 {b} 元（含 {c} 千米），超过 {c} 千米的部分每千米 {r} 元。乘坐 {d} 千米应付多少元？",
            en=f"A taxi charges a base fare of ${b} for the first {c} km and ${r} per km beyond that. How much does a {d} km ride cost in dollars?",
            thought="分段计费：起步价+超出里程×每千米单价。",
            body=f"ans = {b}+({d}-{c})*sp.Rational('{r}')\n", expected=cost)
    return dict(
        zh=f"某市出租车起步价 {b} 元（含 {c} 千米），超过 {c} 千米的部分每千米 {r} 元。乘车付了 {cs} 元，行驶了多少千米？",
        en=f"A taxi charges a base fare of ${b} for the first {c} km and ${r} per km beyond that. A ride costs ${cs}. How many kilometers was the ride?",
        thought="先减去起步价，再除以超出部分单价，最后加起步里程。",
        body=f"ans = {c}+(sp.Rational('{cs}')-{b})/sp.Rational('{r}')\n", expected=Fraction(d))


def _motion(rng, lang):
    sub = rng.choice(["uphill", "meet", "catch"])
    if sub == "uphill":
        v1 = rng.choice([10, 12, 15, 20, 24])
        v2 = rng.choice([15, 18, 20, 30, 36])
        if v1 == v2:
            v2 += 6
        return dict(
            zh=f"小明骑车去时上坡每小时 {v1} 千米，原路返回下坡每小时 {v2} 千米，往返全程的平均速度是多少千米/时？",
            en=f"A cyclist rides uphill at {v1} km/h and returns along the same route at {v2} km/h. What is the average speed for the whole round trip in km/h?",
            thought="往返平均速度=总路程÷总时间，不是两速度平均。",
            body=f"ans = sp.Rational(2*{v1}*{v2}, {v1}+{v2})\n", expected=Fraction(2 * v1 * v2, v1 + v2))
    D = rng.choice([60, 72, 84, 96, 108, 120])
    v1 = rng.choice([12, 15, 18, 20, 24])
    v2 = rng.choice([18, 20, 24, 30, 36])
    if v2 == v1:
        v2 += 6
    if sub == "meet":
        return dict(
            zh=f"甲、乙两地相距 {D} 千米，两人分别从两地同时出发相向而行，速度分别为每小时 {v1} 千米和 {v2} 千米，几小时后相遇？",
            en=f"Two people start at the same time from towns {D} km apart and ride toward each other at {v1} km/h and {v2} km/h. How many hours until they meet?",
            thought="相遇时间=总路程÷速度和，不是除以速度差。",
            body=f"ans = sp.Rational({D}, {v1}+{v2})\n", expected=Fraction(D, v1 + v2))
    hi, lo = max(v1, v2), min(v1, v2)
    return dict(
        zh=f"甲在乙前面 {D} 千米处，两人同向而行，甲每小时行 {lo} 千米，乙每小时行 {hi} 千米，乙几小时能追上甲？",
        en=f"Person A is {D} km ahead of person B. They travel in the same direction at {lo} km/h (A) and {hi} km/h (B). How many hours does B need to catch up with A?",
        thought="追及时间=路程差÷速度差，不是除以速度和。",
        body=f"ans = sp.Rational({D}, {hi}-{lo})\n", expected=Fraction(D, hi - lo))


def _func(rng, lang):
    a = rng.choice([1, 2, 3, -1, -2])
    b = rng.choice([-5, -3, -2, -1, 1, 2, 3, 4, 5])
    c = rng.choice([-4, -1, 1, 2, 3, 5, 6])
    sub = rng.choice(["eval", "solve"])
    if sub == "eval":
        v = rng.choice([-3, -2, -1, 1, 2, 3])
        val = a * v * v + b * v + c
        def _poly(x2):
            a_s = f"-{abs(a)}" if a < 0 else str(a)
            if b == 1:
                b_s = "+x"
            elif b == -1:
                b_s = "-x"
            elif b > 0:
                b_s = f"+{b}x"
            else:
                b_s = f"-{abs(b)}x"
            c_s = f"-{abs(c)}" if c < 0 else f"+{c}"
            return f"{a_s}{x2}{b_s}{c_s}"
        return dict(
            zh=f"已知 f(x) = {_poly('x²')}，求 f({v}) 的值。",
            en=f"Given f(x) = {_poly('x^2')}, find f({v}).",
            thought="把x的值代入解析式逐项算，注意负号平方为正。",
            body=f"ans = {a}*({v})**2+({b})*({v})+({c})\n", expected=Fraction(val))
    a = rng.choice([2, 3, 4, 5])
    b = rng.choice([-6, -4, -2, 2, 4, 6])
    x = rng.randint(-4, 6)
    y = a * x + b
    return dict(
        zh=f"已知 f(x) = {a}x{b if b < 0 else '+'+str(b)}，且 f(x) = {y}，求 x。",
        en=f"Given f(x) = {a}x{b if b < 0 else '+'+str(b)}, and f(x) = {y}, find x.",
        thought="由ax+b=给定值反解x，别把f(x)当斜率。",
        body=f"ans = sp.Rational({y}-({b}), {a})\n", expected=Fraction(x))


def _ratio(rng, lang):
    r1 = rng.randint(2, 6)
    r2 = rng.randint(2, 6)
    if r1 == r2:
        r1 += 1
    if r1 < r2:
        r1, r2 = r2, r1
    unit = rng.randint(8, 30)
    N = (r1 + r2) * unit
    sub = rng.choice(["part", "diff", "total_from_diff"])
    if sub == "part":
        return dict(
            zh=f"把 {N} 本图书按 {r1}:{r2} 分给甲、乙两班，甲班分得多少本？",
            en=f"{N} books are shared between Class A and Class B in the ratio {r1}:{r2}. How many books does Class A get?",
            thought="按比例分配：总量÷总份数×甲份数。",
            body=f"ans = sp.Rational({N}*{r1}, {r1}+{r2})\n", expected=Fraction(N * r1, r1 + r2))
    if sub == "diff":
        return dict(
            zh=f"把 {N} 本图书按 {r1}:{r2} 分给甲、乙两班，甲班比乙班多分得多少本？",
            en=f"{N} books are shared between Class A and Class B in the ratio {r1}:{r2}. How many more books does Class A get than Class B?",
            thought="先算每份=总量÷总份数，再乘份数差。",
            body=f"ans = sp.Rational({N}*({r1}-{r2}), {r1}+{r2})\n", expected=Fraction(N * (r1 - r2), r1 + r2))
    diff = (r1 - r2) * unit
    return dict(
        zh=f"甲、乙两班图书本数的比是 {r1}:{r2}，甲班比乙班多 {diff} 本，两班共有多少本？",
        en=f"The ratio of books of Class A to Class B is {r1}:{r2}, and Class A has {diff} more books than Class B. How many books do they have in total?",
        thought="先由差÷份数差求一份，再乘总份数。",
        body=f"ans = sp.Rational({diff}*({r1}+{r2}), {r1}-{r2})\n", expected=Fraction(N))


def _average(rng, lang):
    a = rng.randint(70, 92)
    b = rng.randint(70, 95)
    n = rng.choice([3, 4])
    total = (n * a + b) / (n + 1)
    return dict(
        zh=f"小明前 {n} 次数学测验的平均分是 {a} 分，第 {n + 1} 次考了 {b} 分，这 {n + 1} 次的平均分是多少分？",
        en=f"Ben's average score on his first {n} math tests was {a}. He scored {b} on the next test. What is his average score over all {n + 1} tests?",
        thought="先算总分=前n次平均×n+新分数，再除以总次数。",
        body=f"ans = sp.Rational({n}*{a}+{b}, {n + 1})\n", expected=Fraction(n * a + b, n + 1))


def _twostep(rng, lang):
    sub = rng.choice(["floor_cost", "paint_cost"])
    L = rng.randint(4, 12)
    W = rng.randint(3, 9)
    p = rng.choice([30, 45, 60, 80])
    if sub == "floor_cost":
        return dict(
            zh=f"一个长方形房间长 {L} 米、宽 {W} 米，铺地板每平方米 {p} 元，铺满需要多少元？",
            en=f"A rectangular room is {L} m long and {W} m wide. Flooring costs ${p} per square meter. How much does it cost to floor the whole room?",
            thought="先求面积=长×宽，再乘每平方米单价。",
            body=f"ans = {L}*{W}*{p}\n", expected=Fraction(L * W * p))
    H = rng.randint(2, 5)
    S = 2 * (L * W + L * H + W * H)
    return dict(
        zh=f"一个长方体纸箱长 {L} 分米、宽 {W} 分米、高 {H} 分米，在表面贴每平方分米 {p} 元的贴纸，需要多少元？",
        en=f"A cardboard box is {L} dm long, {W} dm wide and {H} dm high. Stickers cost ${p} per square decimeter of surface. How much does it cost to cover the surface?",
        thought="先算表面积2×(长×宽+长×高+宽×高)，再乘单价。",
        body=f"ans = 2*({L}*{W}+{L}*{H}+{W}*{H})*{p}\n", expected=Fraction(S * p))


_FAMILY_FUNCS = {
    "cuboid": _cuboid, "rect": _rect, "circle": _circle, "seq": _seq, "work": _work,
    "price": _price, "proportion": _proportion, "taxi": _taxi, "motion": _motion,
    "func": _func, "ratio": _ratio, "average": _average, "twostep": _twostep,
}


def build_relation_conversation(seed: int, force_family=None, force_lang=None):
    rng = random.Random(seed)
    fam = force_family or rng.choices(FAMILIES, weights=FAMILY_WEIGHTS, k=1)[0]
    lang = force_lang or ("zh" if rng.random() < 0.65 else "en")
    it = _FAMILY_FUNCS[fam](rng, lang)
    code = "import sympy as sp\n" + it["body"] + gn.TAIL
    gold = gn.num_str(it["expected"])
    stdout, stderr, rc, timed_out = gd.run_inprocess(code)
    assert rc == 0 and not timed_out, f"relation code failed: {it['question'] if 'question' in it else it['zh']}\n{code}\n{stderr}"
    out = stdout.strip()
    assert answers_equal(f"答：{out}", f"答：{gold}"), f"relation gold mismatch: {out} vs {gold} | {it['zh']} | {code}"
    segs = [
        ("user", TOOL_PROMPT.format(question=it[lang])),
        ("assistant", f"思路: {it['thought']}\n```python\n{code}\n```"),
        ("tool", format_tool_output(stdout, "", 0)),
        ("assistant", f"答：{out}"),
    ]
    meta = {"domain": f"rel_{fam}", "sub": fam, "mode": "rel_tool", "category": "relation",
            "lang": lang, "gold": out, "question": it[lang], "thought": it["thought"]}
    return segs, meta


if __name__ == "__main__":
    import collections
    cnt = collections.Counter()
    for i in range(600):
        segs, meta = build_relation_conversation(500000 + i * 7919)
        cnt[(meta["domain"], meta["lang"])] += 1
    for k, v in sorted(cnt.items()):
        print(k, v)
