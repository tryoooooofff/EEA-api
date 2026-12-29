"""New domain generators for NLA-M0.1 v2 dataset:
geometry formulas (circle / triangle / trapezoid / cuboid / rect-square-parallelogram),
sequences (arithmetic nth / sum / patterns+geometric),
engineering & ratio allocation, function problems (symbol chains / custom ops / blank solving /
piecewise tiered pricing / explicit function evaluation), and basic multi-step word problems.

Every generator has signature gen_xxx(rng, heldout) -> (question, code, clean_bugs, gold, domain).
All code is short (3-7 lines), prints exactly one clean number via TAIL, and gold is the exact
SymPy value so build_one_conversation's answers_equal assertion validates it.
"""
import random
from fractions import Fraction

import sympy as sp

TAIL_PRINT = "print(int(_r) if abs(_r - round(_r)) < 1e-9 else (_r if abs(_f - _r) < 1e-9 else ans))"
TAIL = "_f = float(ans)\n_r = round(_f, 4)\n" + TAIL_PRINT + "\n"

# records the most recent sub-type per domain so gen_cot can pick a matching 思路
LAST_SUB = {}


def num_lit(v):
    f = Fraction(v)
    if f.denominator == 1:
        return str(f.numerator)
    return f"sp.Rational({f.numerator}, {f.denominator})"


def num_str(v):
    f = Fraction(v)
    if f.denominator == 1:
        return str(f.numerator)
    d = f.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1:
        s = format(float(f), ".10f").rstrip("0").rstrip(".")
        return s
    return f"{f.numerator}/{f.denominator}"


def spv(v):
    f = Fraction(v)
    return sp.Rational(f.numerator, f.denominator)


def fmt_sp(v):
    if isinstance(v, sp.Rational):
        return str(sp.Integer(v.p) if v.q == 1 else v)
    if isinstance(v, sp.Integer):
        return str(int(v))
    return str(v)


def build_code(body):
    return "import sympy as sp\n" + body + TAIL


def mk_bugs(code, extra=None):
    from .gen_data import run_inprocess
    trials = [code.replace(TAIL_PRINT, "print(sol_val)")]
    if "sp." in code:
        trials.append(code.replace("import sympy as sp\n", "", 1))
    if "sp.Rational" in code:
        trials.append(code.replace("sp.Rational", "Rational"))
    if "sp.solve" in code:
        trials.append(code.replace("sp.solve", "solve"))
    if "[0]" in code:
        trials.append(code.replace("[0]", "[1]", 1))
    trials.append(code.replace("ans = ", "ans = (", 1))
    if extra:
        trials.extend(extra)
    out, seen = [], {code}
    for bc in trials:
        if bc in seen:
            continue
        seen.add(bc)
        _, _, rc, _ = run_inprocess(bc)
        if rc != 0:
            out.append(bc)
        if len(out) >= 3:
            break
    return out


def _pick(rng, heldout, train, held):
    return rng.choice(held if heldout else train)


# ---------------- Geometry: circle ----------------

def gen_circle(rng, heldout):
    shape = rng.choice(["圆形花坛", "圆形草坪", "圆形水池", "圆形铁片", "圆形菜地", "圆形桌面",
                        "圆形广场", "圆形空地", "圆形喷水池", "圆形"])
    u = rng.choice(["厘米", "分米", "米"])
    pi = rng.choice(["圆周率取3.14", "圆周率按3.14计算", "π取3.14", "π按3.14计算", "取π=3.14"])
    if heldout:
        r = rng.choice([rng.randint(31, 60), Fraction(rng.choice([5, 7, 9, 11, 13, 15]), 2)])
    else:
        r = Fraction(rng.randint(2, 30))
    r = Fraction(r)
    pi_f = Fraction(314, 100)
    sub = rng.choice(["cr", "ca", "cd", "cda", "from_c_area", "from_c_r", "ring"])
    LAST_SUB["circle"] = sub

    if sub == "cr":
        ans = 2 * pi_f * r
        train = [
            "用一根铁丝围成一个半径为{r}{u}的{shape}，接头处忽略不计，{pi}，至少需要多长的铁丝？",
            "一个{shape}的半径是{r}{u}，{pi}，这个{shape}的周长是多少{u}？",
            "已知一个圆的半径是{r}{u}，{pi}，求这个圆的周长。",
            "一个{shape}的半径为{r}{u}，{pi}，绕它走一圈是多少{u}？",
            "量得一个圆的半径是{r}{u}，{pi}，这个圆的周长是多少{u}？",
            "一个半径{r}{u}的{shape}，{pi}，它的周长是多少{u}？",
            "要在一块半径{r}{u}的{shape}周围围上护栏，{pi}，护栏至少长多少{u}？",
            "一个圆的半径是{r}{u}，{pi}，求它的周长是多少{u}。",
            "做一个半径{r}{u}的圆形帽沿，{pi}，需要多长的花边？",
            "一个半径{r}{u}的圆形钟面，{pi}，它的周长是多少{u}？",
            "公园里有一个半径为{r}{u}的{shape}，{pi}，绕它一周的长度是多少{u}？",
            "已知圆的半径是{r}{u}，{pi}，它的周长是多少{u}？",
        ]
        held = [
            "某圆形设施半径{r}{u}，{pi}，则其周长为多少{u}？",
            "若圆的半径为{r}{u}，{pi}，请计算其周长。",
            "一个圆规画出的圆半径为{r}{u}，{pi}，画出的圆周长为多少{u}？",
            "圆形蓄水池半径{r}{u}，{pi}，绕池边一周的长度是多少{u}？",
            "测得圆半径{r}{u}，{pi}，该圆周长是多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(r=num_str(r), u=u, shape=shape, pi=pi)
        body = f"pi = sp.Rational(314, 100)\nr = {num_lit(r)}\nans = 2*pi*r\n"
    elif sub == "ca":
        ans = pi_f * r * r
        train = [
            "一个{shape}的半径是{r}{u}，{pi}，这个{shape}的面积是多少平方{u}？",
            "已知一个圆的半径是{r}{u}，{pi}，求这个圆的面积是多少平方{u}。",
            "一个{shape}的半径为{r}{u}，{pi}，它的面积是多少平方{u}？",
            "量得一个圆的半径是{r}{u}，{pi}，这个圆的面积是多少平方{u}？",
            "一个半径{r}{u}的{shape}，{pi}，它的面积是多少平方{u}？",
            "要计算一块半径{r}{u}的圆形铁片的面积，{pi}，结果是多少平方{u}？",
            "一个圆形桌面半径{r}{u}，{pi}，桌面的面积是多少平方{u}？",
            "一个半径{r}{u}的圆形水池，{pi}，它的水面面积是多少平方{u}？",
            "已知圆的半径是{r}{u}，{pi}，求圆的面积。",
            "一个{shape}的半径是{r}{u}，{pi}，求它的占地面积是多少平方{u}。",
        ]
        held = [
            "某圆形场地半径{r}{u}，{pi}，其面积为多少平方{u}？",
            "若圆的半径为{r}{u}，{pi}，请计算其面积。",
            "一个圆形花圃半径{r}{u}，{pi}，花圃面积是多少平方{u}？",
            "测得圆半径{r}{u}，{pi}，该圆面积是多少平方{u}？",
            "圆形镜面半径{r}{u}，{pi}，镜面面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(r=num_str(r), u=u, shape=shape, pi=pi)
        body = f"pi = sp.Rational(314, 100)\nr = {num_lit(r)}\nans = pi*r**2\n"
    elif sub == "cd":
        d = 2 * r
        ans = pi_f * d
        train = [
            "一个{shape}的直径是{d}{u}，{pi}，这个{shape}的周长是多少{u}？",
            "已知一个圆的直径是{d}{u}，{pi}，求这个圆的周长。",
            "一个圆形花坛的直径是{d}{u}，{pi}，绕花坛走一圈是多少{u}？",
            "一个{shape}的直径为{d}{u}，{pi}，它的周长是多少{u}？",
            "量得一个圆的直径是{d}{u}，{pi}，这个圆的周长是多少{u}？",
            "要在一个直径{d}{u}的圆形桌面边缘贴一圈花边，{pi}，花边至少长多少{u}？",
            "一个圆形水池直径{d}{u}，{pi}，水池的周长是多少{u}？",
            "一个直径{d}{u}的圆形铁片，{pi}，它的周长是多少{u}？",
        ]
        held = [
            "某圆形设施直径{d}{u}，{pi}，则其周长为多少{u}？",
            "若圆的直径为{d}{u}，{pi}，请计算其周长。",
            "一个圆形花坛直径{d}{u}，{pi}，它的周长是多少{u}？",
            "测得圆直径{d}{u}，{pi}，该圆周长是多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(d=num_str(d), u=u, shape=shape, pi=pi)
        body = f"pi = sp.Rational(314, 100)\nd = {num_lit(d)}\nans = pi*d\n"
    elif sub == "cda":
        d = 2 * r
        ans = pi_f * (d / 2) ** 2
        train = [
            "一个{shape}的直径是{d}{u}，{pi}，这个{shape}的面积是多少平方{u}？",
            "已知一个圆的直径是{d}{u}，{pi}，求这个圆的面积。",
            "一个圆形桌面的直径是{d}{u}，{pi}，桌面面积是多少平方{u}？",
            "一个{shape}的直径为{d}{u}，{pi}，它的面积是多少平方{u}？",
            "量得一个圆的直径是{d}{u}，{pi}，这个圆的面积是多少平方{u}？",
            "一个直径{d}{u}的圆形水池，{pi}，它的水面面积是多少平方{u}？",
            "一个圆形花坛直径{d}{u}，{pi}，花坛的面积是多少平方{u}？",
            "已知圆的直径是{d}{u}，{pi}，求它的面积是多少平方{u}。",
        ]
        held = [
            "某圆形场地直径{d}{u}，{pi}，其面积为多少平方{u}？",
            "若圆的直径为{d}{u}，{pi}，请计算其面积。",
            "一个圆形花圃直径{d}{u}，{pi}，面积是多少平方{u}？",
            "测得圆直径{d}{u}，{pi}，该圆面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(d=num_str(d), u=u, shape=shape, pi=pi)
        body = f"pi = sp.Rational(314, 100)\nd = {num_lit(d)}\nans = pi*(d/2)**2\n"
    elif sub == "from_c_area":
        C = 2 * pi_f * r
        ans = pi_f * r * r
        train = [
            "一个圆的周长是{C}{u}，{pi}，这个圆的面积是多少平方{u}？",
            "已知一个{shape}的周长是{C}{u}，{pi}，求它的面积是多少平方{u}。",
            "一个{shape}的周长是{C}{u}，{pi}，这个{shape}的面积是多少平方{u}？",
            "用一根长{C}{u}的铁丝围成一个圆，{pi}，这个圆的面积是多少平方{u}？",
            "一个圆形花坛的周长是{C}{u}，{pi}，花坛的面积是多少平方{u}？",
            "已知圆的周长是{C}{u}，{pi}，求圆的面积。",
        ]
        held = [
            "某圆形设施周长{C}{u}，{pi}，则其面积为多少平方{u}？",
            "若圆的周长为{C}{u}，{pi}，请计算其面积。",
            "一个圆形水池周长{C}{u}，{pi}，水面面积是多少平方{u}？",
            "测得圆周长{C}{u}，{pi}，该圆面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(C=num_str(C), u=u, shape=shape, pi=pi)
        body = (f"pi = sp.Rational(314, 100)\nC = {num_lit(C)}\n"
                "r = C/(2*pi)\nans = pi*r**2\n")
    elif sub == "from_c_r":
        C = 2 * pi_f * r
        ans = r
        train = [
            "一个圆的周长是{C}{u}，{pi}，这个圆的半径是多少{u}？",
            "已知一个{shape}的周长是{C}{u}，{pi}，求它的半径。",
            "用一根长{C}{u}的铁丝围成一个圆，{pi}，这个圆的半径是多少{u}？",
            "一个圆形花坛的周长是{C}{u}，{pi}，花坛的半径是多少{u}？",
            "已知圆的周长是{C}{u}，{pi}，求圆的半径是多少{u}。",
        ]
        held = [
            "某圆形设施周长{C}{u}，{pi}，则其半径为多少{u}？",
            "若圆的周长为{C}{u}，{pi}，请计算其半径。",
            "测得圆周长{C}{u}，{pi}，该圆半径是多少{u}？",
            "一个圆形水池周长{C}{u}，{pi}，它的半径是多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(C=num_str(C), u=u, shape=shape, pi=pi)
        body = (f"pi = sp.Rational(314, 100)\nC = {num_lit(C)}\n"
                "ans = C/(2*pi)\n")
    else:
        r2 = r
        R = r + rng.randint(1, 12)
        ans = pi_f * (R * R - r2 * r2)
        train = [
            "一个环形铁片的外圆半径是{R}{u}，内圆半径是{r}{u}，{pi}，这个环形铁片的面积是多少平方{u}？",
            "一个圆环的外圆半径是{R}{u}，内圆半径是{r}{u}，{pi}，求圆环的面积。",
            "一个圆形花坛半径{r}{u}，在它外围修一条宽{W}{u}的环形小路，{pi}，小路面积是多少平方{u}？",
            "一个圆环外圆半径{R}{u}，内圆半径{r}{u}，{pi}，它的面积是多少平方{u}？",
            "一个环形零件外圆半径{R}{u}，内圆半径{r}{u}，{pi}，它的面积是多少平方{u}？",
        ]
        held = [
            "某圆环外半径为{R}{u}、内半径为{r}{u}，{pi}，求其面积（平方{u}）。",
            "环形垫片外圆半径{R}{u}，内圆半径{r}{u}，{pi}，其面积是多少平方{u}？",
            "外圆半径{R}{u}、内圆半径{r}{u}的圆环，{pi}，面积是多少平方{u}？",
            "一个环形铁圈外半径{R}{u}，内半径{r}{u}，{pi}，铁圈面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            R=num_str(R), r=num_str(r2), u=u, pi=pi, W=num_str(R - r2))
        body = (f"pi = sp.Rational(314, 100)\nR = {num_lit(R)}\nr = {num_lit(r2)}\n"
                "ans = pi*(R**2 - r**2)\n")

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "circle"


# ---------------- Geometry: triangle area ----------------

def gen_tri_area(rng, heldout):
    shape = rng.choice(["三角形铁皮", "三角形菜地", "三角形红领巾", "三角形广告牌", "三角形草坪",
                        "三角形木板", "三角形玻璃", "三角形小旗", "三角形土地", "三角形纸片"])
    u = rng.choice(["厘米", "分米", "米"])
    sub = rng.choice(["fwd", "fwd", "inv_h", "inv_b", "legs", "three"])
    LAST_SUB["tri_area"] = sub
    lo, hi = (31, 75) if heldout else (4, 42)
    b = rng.randint(lo, hi)
    h = rng.randint(lo, hi)

    if sub == "fwd":
        ans = Fraction(b * h, 2)
        train = [
            "一块{shape}的底边长{b}{u}，对应的高是{h}{u}，求这块{shape}的面积。",
            "一个{shape}的底是{b}{u}，高是{h}{u}，它的面积是多少平方{u}？",
            "已知一个三角形的底为{b}{u}，高为{h}{u}，求这个三角形的面积。",
            "一块{shape}，底边长{b}{u}，这条底边上的高是{h}{u}，它的面积是多少平方{u}？",
            "一个三角形的底是{b}{u}，对应的高是{h}{u}，这个三角形的面积是多少？",
            "量得一块{shape}的底为{b}{u}，高为{h}{u}，这块{shape}的面积是多少平方{u}？",
            "一块三角形草坪的底长{b}{u}，高是{h}{u}，草坪的面积是多少平方{u}？",
            "一个{shape}的底边长{b}{u}，高是{h}{u}，求它的面积是多少平方{u}。",
            "一块三角形的底是{b}{u}，高是{h}{u}，求它的面积。",
        ]
        held = [
            "某{shape}底边长{b}{u}、对应高{h}{u}，其面积为多少平方{u}？",
            "若三角形底为{b}{u}、高为{h}{u}，请计算其面积。",
            "一块三角形木板底长{b}{u}，高{h}{u}，面积是多少平方{u}？",
            "测得三角形底{b}{u}、高{h}{u}，该三角形面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(shape=shape, b=num_str(b), h=num_str(h), u=u)
        body = f"b = {b}\nh = {h}\nans = sp.Rational(b*h, 2)\n"
    elif sub == "inv_h":
        if (b * h) % 2:
            b += 1
        S = Fraction(b * h, 2)
        ans = Fraction(h)
        train = [
            "一个{shape}的面积是{S}平方{u}，底是{b}{u}，它的高是多少{u}？",
            "已知一个三角形的面积是{S}平方{u}，底是{b}{u}，求它的高。",
            "一块{shape}的面积是{S}平方{u}，底边长{b}{u}，这条底边上的高是多少{u}？",
            "一个三角形的面积是{S}平方{u}，底是{b}{u}，对应的高是多少{u}？",
            "一块三角形菜地的面积是{S}平方米，底是{b}米，高是多少米？",
        ]
        held = [
            "某{shape}面积为{S}平方{u}、底为{b}{u}，求对应的高（{u}）。",
            "若三角形面积为{S}平方{u}，底为{b}{u}，则高是多少{u}？",
            "已知三角形面积{S}平方{u}、底{b}{u}，对应高为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(shape=shape, S=num_str(S), b=num_str(b), u=u)
        body = f"S = {num_lit(S)}\nb = {b}\nans = 2*S/b\n"
    elif sub == "inv_b":
        if (b * h) % 2:
            h += 1
        S = Fraction(b * h, 2)
        ans = Fraction(b)
        train = [
            "一个{shape}的面积是{S}平方{u}，高是{h}{u}，它的底是多少{u}？",
            "已知一个三角形的面积是{S}平方{u}，高是{h}{u}，求它的底。",
            "一块{shape}的面积是{S}平方{u}，对应的高是{h}{u}，底边长是多少{u}？",
            "一个三角形的面积是{S}平方{u}，高是{h}{u}，底是多少{u}？",
            "一块三角形铁皮的面积是{S}平方{u}，高是{h}{u}，底是多少{u}？",
        ]
        held = [
            "某{shape}面积为{S}平方{u}、高为{h}{u}，求对应的底（{u}）。",
            "若三角形面积为{S}平方{u}，高为{h}{u}，则底是多少{u}？",
            "已知三角形面积{S}平方{u}、高{h}{u}，对应底为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(shape=shape, S=num_str(S), h=num_str(h), u=u)
        body = f"S = {num_lit(S)}\nh = {h}\nans = 2*S/h\n"
    elif sub == "legs":
        a = rng.randint(lo, hi)
        c = rng.randint(lo, hi)
        if (a * c) % 2:
            a += 1
        ans = Fraction(a * c, 2)
        train = [
            "一个直角三角形的两条直角边分别是{a}{u}和{c}{u}，这个直角三角形的面积是多少平方{u}？",
            "一块直角三角形木板的直角边分别是{a}{u}和{c}{u}，它的面积是多少平方{u}？",
            "一个三角形是直角三角形，两条直角边长{a}{u}和{c}{u}，求它的面积。",
            "已知直角三角形的两条直角边为{a}{u}、{c}{u}，求面积是多少平方{u}。",
            "一块直角三角形的直角边分别长{a}{u}和{c}{u}，面积是多少平方{u}？",
        ]
        held = [
            "直角三角形两直角边为{a}{u}、{c}{u}，其面积为多少平方{u}？",
            "若直角三角形直角边长{a}{u}和{c}{u}，请计算其面积。",
            "一块直角三角形铁片的两条直角边是{a}{u}与{c}{u}，面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(a=num_str(a), c=num_str(c), u=u)
        body = f"a = {a}\nb = {c}\nans = sp.Rational(a*b, 2)\n"
    else:
        s1 = rng.randint(lo, hi)
        s2 = rng.randint(lo, hi)
        if (b * h) % 2:
            h += 1
        ans = Fraction(b * h, 2)
        train = [
            "一个三角形的三条边分别长{s1}{u}、{s2}{u}和{b}{u}，已知{b}{u}这条底边上的高是{h}{u}，求这个三角形的面积是多少平方{u}？",
            "一块{shape}的三条边分别长{s1}{u}、{s2}{u}、{b}{u}，{b}{u}这条边上的高是{h}{u}，求它的面积。",
            "一个三角形三条边长为{s1}{u}、{s2}{u}和{b}{u}，其中底边{b}{u}对应的高是{h}{u}，它的面积是多少平方{u}？",
            "已知三角形三边分别是{s1}{u}、{s2}{u}和{b}{u}，底边{b}{u}上的高是{h}{u}，求面积。",
        ]
        held = [
            "某三角形三边为{s1}{u}、{s2}{u}、{b}{u}，底边{b}{u}上的高为{h}{u}，其面积为多少平方{u}？",
            "三角形三边长{s1}{u}、{s2}{u}、{b}{u}，其中{b}{u}边上的高是{h}{u}，求面积（平方{u}）。",
        ]
        q = _pick(rng, heldout, train, held).format(
            shape=shape, s1=num_str(s1), s2=num_str(s2), b=num_str(b), h=num_str(h), u=u)
        body = f"b = {b}\nh = {h}\nans = sp.Rational(b*h, 2)\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "tri_area"


# ---------------- Geometry: trapezoid area ----------------

def gen_trap_area(rng, heldout):
    shape = rng.choice(["梯形果园", "梯形菜地", "梯形花坛", "梯形铁皮", "梯形堤坝", "梯形木板",
                        "梯形土地", "梯形草坪", "梯形水渠横截面", "梯形"])
    u = rng.choice(["厘米", "分米", "米"])
    sub = rng.choice(["fwd", "fwd", "inv_h", "inv_a", "inv_b"])
    LAST_SUB["trap_area"] = sub
    lo, hi = (31, 75) if heldout else (4, 40)
    a = rng.randint(lo, hi)
    b = rng.randint(a + 2, hi + 15)
    h = rng.randint(lo, hi)
    if ((a + b) * h) % 2:
        h += 1

    if sub == "fwd":
        S = Fraction((a + b) * h, 2)
        ans = S
        train = [
            "一个{shape}的上底是{a}{u}，下底是{b}{u}，高是{h}{u}，这个{shape}的面积是多少平方{u}？",
            "一块{shape}的上底长{a}{u}，下底长{b}{u}，高{h}{u}，它的面积是多少平方{u}？",
            "已知一个梯形的上底为{a}{u}，下底为{b}{u}，高为{h}{u}，求这个梯形的面积。",
            "一个{shape}的上底{a}{u}、下底{b}{u}、高{h}{u}，求它的面积是多少平方{u}。",
            "一块梯形地的上底长{a}{u}、下底长{b}{u}、高{h}{u}，它的面积是多少平方{u}？",
            "一个梯形的上底是{a}{u}，下底是{b}{u}，高是{h}{u}，这个梯形的面积是多少？",
            "量得一块{shape}的上底{a}{u}、下底{b}{u}、高{h}{u}，它的面积是多少平方{u}？",
            "一个梯形花坛的上底{a}{u}，下底{b}{u}，高{h}{u}，它的占地面积是多少平方{u}？",
        ]
        held = [
            "某{shape}上底{a}{u}、下底{b}{u}、高{h}{u}，其面积为多少平方{u}？",
            "若梯形上底{a}{u}、下底{b}{u}、高{h}{u}，请计算其面积。",
            "测得梯形上底{a}{u}、下底{b}{u}、高{h}{u}，面积是多少平方{u}？",
            "一块梯形土地的上底{a}{u}、下底{b}{u}、高{h}{u}，面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            shape=shape, a=num_str(a), b=num_str(b), h=num_str(h), u=u)
        body = f"a = {a}\nb = {b}\nh = {h}\nans = sp.Rational((a + b)*h, 2)\n"
    elif sub == "inv_h":
        S = Fraction((a + b) * h, 2)
        ans = Fraction(h)
        train = [
            "一个梯形的面积是{S}平方{u}，上底{a}{u}，下底{b}{u}，求这个梯形的高是多少{u}？",
            "已知一个{shape}的面积是{S}平方{u}，上底{a}{u}，下底{b}{u}，它的高是多少{u}？",
            "一块梯形地的面积是{S}平方{u}，上底{a}{u}，下底{b}{u}，高是多少{u}？",
            "一个梯形的面积是{S}平方{u}，上底是{a}{u}，下底是{b}{u}，高是多少{u}？",
            "一块{shape}的面积是{S}平方{u}，上底长{a}{u}，下底长{b}{u}，求高。",
        ]
        held = [
            "某梯形面积{S}平方{u}、上底{a}{u}、下底{b}{u}，求高（{u}）。",
            "若梯形面积{S}平方{u}，上底{a}{u}，下底{b}{u}，则高是多少{u}？",
            "已知{shape}面积{S}平方{u}、上底{a}{u}、下底{b}{u}，高为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            shape=shape, S=num_str(S), a=num_str(a), b=num_str(b), u=u)
        body = f"S = {num_lit(S)}\na = {a}\nb = {b}\nans = 2*S/(a + b)\n"
    elif sub == "inv_a":
        S = Fraction((a + b) * h, 2)
        ans = Fraction(a)
        train = [
            "一个梯形的面积是{S}平方{u}，下底{b}{u}，高{h}{u}，求这个梯形的上底是多少{u}？",
            "已知一个{shape}的面积是{S}平方{u}，下底{b}{u}，高{h}{u}，它的上底是多少{u}？",
            "一块梯形地的面积是{S}平方{u}，下底{b}{u}，高{h}{u}，上底是多少{u}？",
            "一个梯形面积{S}平方{u}，下底{b}{u}，高{h}{u}，求上底。",
        ]
        held = [
            "某梯形面积{S}平方{u}、下底{b}{u}、高{h}{u}，求上底（{u}）。",
            "若梯形面积{S}平方{u}，下底{b}{u}，高{h}{u}，则上底是多少{u}？",
            "已知{shape}面积{S}平方{u}、下底{b}{u}、高{h}{u}，上底为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            shape=shape, S=num_str(S), b=num_str(b), h=num_str(h), u=u)
        body = f"S = {num_lit(S)}\nb = {b}\nh = {h}\nans = 2*S/h - b\n"
    else:
        S = Fraction((a + b) * h, 2)
        ans = Fraction(b)
        train = [
            "一个梯形的面积是{S}平方{u}，上底{a}{u}，高{h}{u}，求这个梯形的下底是多少{u}？",
            "已知一个{shape}的面积是{S}平方{u}，上底{a}{u}，高{h}{u}，它的下底是多少{u}？",
            "一块梯形地的面积是{S}平方{u}，上底{a}{u}，高{h}{u}，下底是多少{u}？",
            "一个梯形面积{S}平方{u}，上底{a}{u}，高{h}{u}，求下底。",
        ]
        held = [
            "某梯形面积{S}平方{u}、上底{a}{u}、高{h}{u}，求下底（{u}）。",
            "若梯形面积{S}平方{u}，上底{a}{u}，高{h}{u}，则下底是多少{u}？",
            "已知{shape}面积{S}平方{u}、上底{a}{u}、高{h}{u}，下底为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            shape=shape, S=num_str(S), a=num_str(a), h=num_str(h), u=u)
        body = f"S = {num_lit(S)}\na = {a}\nh = {h}\nans = 2*S/h - a\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "trap_area"


# ---------------- Geometry: cuboid / cube volume & surface ----------------

def gen_cuboid(rng, heldout):
    obj = rng.choice(["长方体木箱", "长方体水箱", "长方体礼盒", "长方体砖块", "长方体铁块",
                      "长方体鱼缸", "长方体包装盒", "长方体蓄水池", "长方体沙坑", "长方体仓库", "长方体"])
    u = rng.choice(["厘米", "分米", "米"])
    lo, hi = (31, 70) if heldout else (3, 30)
    l = rng.randint(lo, hi)
    w = rng.randint(lo, hi)
    h = rng.randint(lo, hi)
    sub = rng.choice(["vol", "surf", "open", "cube_v", "cube_s", "cube_a", "inv_h", "base"])
    LAST_SUB["cuboid"] = sub

    if sub == "vol":
        ans = Fraction(l * w * h)
        train = [
            "一个{obj}的长、宽、高分别是{l}{u}、{w}{u}、{h}{u}，求这个{obj}的体积。",
            "一个{obj}的长是{l}{u}，宽是{w}{u}，高是{h}{u}，这个{obj}的体积是多少立方{u}？",
            "已知一个{obj}的长为{l}{u}，宽为{w}{u}，高为{h}{u}，求它的体积。",
            "一个{obj}的长、宽、高分别是{l}{u}、{w}{u}、{h}{u}，它的容积（体积）是多少立方{u}？",
            "一个{obj}，长{l}{u}、宽{w}{u}、高{h}{u}，它的体积是多少立方{u}？",
            "求长{l}{u}、宽{w}{u}、高{h}{u}的{obj}的体积是多少立方{u}。",
            "一个{obj}的长宽高分别为{l}{u}、{w}{u}、{h}{u}，体积是多少？",
            "一块长方体木料的尺寸是{l}{u}×{w}{u}×{h}{u}，它的体积是多少立方{u}？",
        ]
        held = [
            "某{obj}尺寸为{l}{u}×{w}{u}×{h}{u}，其体积为多少立方{u}？",
            "若{obj}长{l}{u}、宽{w}{u}、高{h}{u}，请计算其体积。",
            "一个{obj}三边分别为{l}{u}、{w}{u}、{h}{u}，体积是多少立方{u}？",
            "测得{obj}长{l}{u}、宽{w}{u}、高{h}{u}，体积是多少立方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            obj=obj, l=num_str(l), w=num_str(w), h=num_str(h), u=u)
        body = f"l = {l}\nw = {w}\nh = {h}\nans = l*w*h\n"
    elif sub == "surf":
        ans = Fraction(2 * (l * w + l * h + w * h))
        train = [
            "一个{obj}的长是{l}{u}，宽是{w}{u}，高是{h}{u}，这个{obj}的表面积是多少平方{u}？",
            "一个{obj}的长、宽、高分别是{l}{u}、{w}{u}、{h}{u}，求这个{obj}的表面积。",
            "已知一个{obj}的长为{l}{u}，宽为{w}{u}，高为{h}{u}，它的表面积是多少平方{u}？",
            "一个长方体礼盒长{l}{u}、宽{w}{u}、高{h}{u}，包装这个礼盒至少需要多少平方{u}的包装纸？",
            "做一个长{l}{u}、宽{w}{u}、高{h}{u}的{obj}，至少需要多少平方{u}的材料？",
            "求长{l}{u}、宽{w}{u}、高{h}{u}的长方体的表面积。",
            "一个{obj}的长宽高分别为{l}{u}、{w}{u}、{h}{u}，它的表面积是多少平方{u}？",
        ]
        held = [
            "某{obj}长{l}{u}、宽{w}{u}、高{h}{u}，其表面积为多少平方{u}？",
            "若{obj}三边为{l}{u}、{w}{u}、{h}{u}，请计算其表面积。",
            "一个{obj}长{l}{u}、宽{w}{u}、高{h}{u}，表面积是多少平方{u}？",
            "测得{obj}长{l}{u}、宽{w}{u}、高{h}{u}，表面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            obj=obj, l=num_str(l), w=num_str(w), h=num_str(h), u=u)
        body = f"l = {l}\nw = {w}\nh = {h}\nans = 2*(l*w + l*h + w*h)\n"
    elif sub == "open":
        ans = Fraction(l * w + 2 * (l * h + w * h))
        train = [
            "一个无盖的{obj}长{l}{u}、宽{w}{u}、高{h}{u}，做这个{obj}至少需要多少平方{u}的材料？",
            "做一个无盖的长方体鱼缸，长{l}{u}、宽{w}{u}、高{h}{u}，至少需要多少平方{u}的玻璃？",
            "一个无盖长方体水箱长{l}{u}、宽{w}{u}、高{h}{u}，它的表面积是多少平方{u}？",
            "用铁皮做一个无盖的长方体盒子，长{l}{u}、宽{w}{u}、高{h}{u}，至少需要多少平方{u}铁皮？",
        ]
        held = [
            "某无盖{obj}长{l}{u}、宽{w}{u}、高{h}{u}，其表面积为多少平方{u}？",
            "若一个无盖长方体容器长{l}{u}、宽{w}{u}、高{h}{u}，需要多少平方{u}材料？",
            "无盖长方体盒子长{l}{u}、宽{w}{u}、高{h}{u}，表面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            obj=obj, l=num_str(l), w=num_str(w), h=num_str(h), u=u)
        body = f"l = {l}\nw = {w}\nh = {h}\nans = l*w + 2*(l*h + w*h)\n"
    elif sub == "cube_v":
        a = rng.randint(lo, hi)
        ans = Fraction(a ** 3)
        train = [
            "一个正方体的棱长是{a}{u}，这个正方体的体积是多少立方{u}？",
            "一个正方体木块的棱长为{a}{u}，它的体积是多少立方{u}？",
            "已知一个正方体的棱长是{a}{u}，求它的体积。",
            "一个正方体水箱的棱长是{a}{u}，它的容积是多少立方{u}？",
            "一块正方体铁块的棱长是{a}{u}，它的体积是多少立方{u}？",
            "棱长为{a}{u}的正方体，体积是多少立方{u}？",
        ]
        held = [
            "某正方体棱长{a}{u}，其体积为多少立方{u}？",
            "若正方体棱长为{a}{u}，请计算其体积。",
            "一个正方体盒子棱长{a}{u}，体积是多少立方{u}？",
            "测得正方体棱长{a}{u}，体积是多少立方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(a=num_str(a), u=u)
        body = f"a = {a}\nans = a**3\n"
    elif sub == "cube_s":
        a = rng.randint(lo, hi)
        ans = Fraction(6 * a * a)
        train = [
            "一个正方体的棱长是{a}{u}，这个正方体的表面积是多少平方{u}？",
            "一个正方体木块的棱长为{a}{u}，它的表面积是多少平方{u}？",
            "已知一个正方体的棱长是{a}{u}，求它的表面积。",
            "做一个棱长{a}{u}的正方体纸盒，至少需要多少平方{u}的纸板？",
            "一块正方体木块的棱长是{a}{u}，它的表面积是多少平方{u}？",
            "棱长为{a}{u}的正方体，表面积是多少平方{u}？",
        ]
        held = [
            "某正方体棱长{a}{u}，其表面积为多少平方{u}？",
            "若正方体棱长为{a}{u}，请计算其表面积。",
            "一个正方体盒子棱长{a}{u}，表面积是多少平方{u}？",
            "测得正方体棱长{a}{u}，表面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(a=num_str(a), u=u)
        body = f"a = {a}\nans = 6*a**2\n"
    elif sub == "cube_a":
        a = rng.randint(2, 16)
        V = a ** 3
        ans = Fraction(a)
        train = [
            "一个正方体的体积是{V}立方{u}，它的棱长是多少{u}？",
            "已知一个正方体的体积是{V}立方{u}，求它的棱长。",
            "一个正方体水箱的容积是{V}立方{u}，它的棱长是多少{u}？",
            "一块正方体铁块的体积是{V}立方{u}，它的棱长是多少{u}？",
        ]
        held = [
            "某正方体体积{V}立方{u}，其棱长为多少{u}？",
            "若正方体体积为{V}立方{u}，请计算其棱长。",
            "一个正方体体积{V}立方{u}，棱长是多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(V=V, u=u)
        body = f"V = {V}\nans = sp.root(V, 3)\n"
    elif sub == "inv_h":
        V = l * w * h
        ans = Fraction(h)
        train = [
            "一个{obj}的体积是{V}立方{u}，长{l}{u}，宽{w}{u}，它的高是多少{u}？",
            "已知一个{obj}的体积是{V}立方{u}，长{l}{u}，宽{w}{u}，求它的高。",
            "一个长方体水箱的容积是{V}立方{u}，长{l}{u}，宽{w}{u}，它的深是多少{u}？",
            "某{obj}的体积为{V}立方{u}，底面积是长{l}{u}、宽{w}{u}，求高是多少{u}。",
        ]
        held = [
            "某{obj}体积{V}立方{u}、长{l}{u}、宽{w}{u}，求高（{u}）。",
            "若{obj}体积{V}立方{u}，长{l}{u}，宽{w}{u}，则高是多少{u}？",
            "已知{obj}容积{V}立方{u}、长{l}{u}、宽{w}{u}，高为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            obj=obj, V=V, l=num_str(l), w=num_str(w), u=u)
        body = f"V = {V}\nl = {l}\nw = {w}\nans = sp.Rational(V, l*w)\n"
    else:
        ans = Fraction(l * w)
        train = [
            "一个{obj}长{l}{u}、宽{w}{u}，它的占地面积是多少平方{u}？",
            "一个{obj}的长是{l}{u}，宽是{w}{u}，占地面积是多少平方{u}？",
            "挖一个长{l}{u}、宽{w}{u}的长方体水池，这个水池占地多少平方{u}？",
            "一个{obj}长{l}{u}、宽{w}{u}，底面积是多少平方{u}？",
        ]
        held = [
            "某{obj}长{l}{u}、宽{w}{u}，其占地面积为多少平方{u}？",
            "若{obj}长{l}{u}、宽{w}{u}，底面积是多少平方{u}？",
            "长方体水池长{l}{u}、宽{w}{u}，占地面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            obj=obj, l=num_str(l), w=num_str(w), u=u)
        body = f"l = {l}\nw = {w}\nans = l*w\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "cuboid"


# ---------------- Geometry: rectangle / square / parallelogram ----------------

def gen_rect_sq_para(rng, heldout):
    u = rng.choice(["厘米", "分米", "米"])
    sub = rng.choice(["ra", "rs", "rp", "rpsa", "rpsb", "sp", "sa", "spa", "sas", "pa", "ph"])
    LAST_SUB["rect_sq_para"] = sub
    lo, hi = (31, 75) if heldout else (4, 40)
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    rect = rng.choice(["长方形花坛", "长方形菜地", "长方形草坪", "长方形铁皮", "长方形木板",
                       "长方形纸片", "长方形水池", "长方形操场", "长方形土地"])
    sq = rng.choice(["正方形地砖", "正方形手帕", "正方形桌面", "正方形草坪", "正方形木板",
                     "正方形花坛", "正方形纸片", "正方形铁片"])
    para = rng.choice(["平行四边形木板", "平行四边形菜地", "平行四边形铁皮", "平行四边形土地",
                       "平行四边形地砖", "平行四边形草坪"])

    if sub == "ra":
        ans = Fraction(a * b)
        trees = rng.randint(3, 9)
        train = [
            "一个{rect}长{a}{u}，宽{b}{u}，这个{rect}的面积是多少平方{u}？",
            "一个{rect}长{a}{u}，宽{b}{u}，花坛周围种了{trees}棵树，这个{rect}的面积是多少平方{u}？",
            "一块{rect}的长是{a}{u}，宽是{b}{u}，它的面积是多少平方{u}？",
            "已知一个长方形的长是{a}{u}，宽是{b}{u}，求它的面积。",
            "一个{rect}长{a}{u}、宽{b}{u}，它的面积是多少平方{u}？",
            "量得一个长方形的长{a}{u}，宽{b}{u}，面积是多少平方{u}？",
            "学校有一块{rect}，长{a}{u}，宽{b}{u}，这块地的面积是多少平方{u}？",
            "一个长方形的长为{a}{u}，宽为{b}{u}，求面积是多少平方{u}。",
            "一块{rect}长{a}{u}，宽{b}{u}，周围种了{trees}棵树，这块地的面积是多少平方{u}？",
        ]
        held = [
            "某{rect}长{a}{u}、宽{b}{u}，其面积为多少平方{u}？",
            "若长方形长{a}{u}、宽{b}{u}，请计算其面积。",
            "测得{rect}长{a}{u}、宽{b}{u}，面积是多少平方{u}？",
            "一个长方形长{a}{u}，宽{b}{u}，面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            rect=rect, a=num_str(a), b=num_str(b), u=u, trees=trees)
        body = f"a = {a}\nb = {b}\nans = a*b\n"
    elif sub == "rs":
        S = a * b
        ans = Fraction(b)
        train = [
            "一个长方形的面积是{S}平方{u}，它的一条边是{a}{u}，另一条边是多少{u}？",
            "一个{rect}的面积是{S}平方{u}，长是{a}{u}，宽是多少{u}？",
            "已知一个长方形的面积是{S}平方{u}，一边长{a}{u}，求另一边长。",
            "一块{rect}的面积是{S}平方{u}，一条边长{a}{u}，另一条边是多少{u}？",
            "一个长方形的面积是{S}平方{u}，宽是{a}{u}，长是多少{u}？",
        ]
        held = [
            "某长方形面积{S}平方{u}、一边长{a}{u}，求另一边（{u}）。",
            "若长方形面积{S}平方{u}，一条边{a}{u}，则另一边是多少{u}？",
            "已知{rect}面积{S}平方{u}、一边{a}{u}，另一边为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            rect=rect, S=S, a=num_str(a), u=u)
        body = f"S = {S}\na = {a}\nans = sp.Rational(S, a)\n"
    elif sub == "rp":
        ans = Fraction(2 * (a + b))
        train = [
            "一个{rect}长{a}{u}，宽{b}{u}，它的周长是多少{u}？",
            "一个长方形的长是{a}{u}，宽是{b}{u}，这个长方形的周长是多少{u}？",
            "已知一个{rect}的长为{a}{u}，宽为{b}{u}，求它的周长。",
            "一块{rect}长{a}{u}、宽{b}{u}，绕它走一圈是多少{u}？",
            "一个{rect}长{a}{u}、宽{b}{u}，要在四周围上栅栏，栅栏至少长多少{u}？",
        ]
        held = [
            "某{rect}长{a}{u}、宽{b}{u}，其周长为多少{u}？",
            "若长方形长{a}{u}、宽{b}{u}，请计算其周长。",
            "测得长方形长{a}{u}、宽{b}{u}，周长是多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            rect=rect, a=num_str(a), b=num_str(b), u=u)
        body = f"a = {a}\nb = {b}\nans = 2*(a + b)\n"
    elif sub == "rpsa":
        P = 2 * (a + b)
        ans = Fraction(b * a)
        train = [
            "一个长方形的周长是{P}{u}，其中一条边长是{a}{u}，这个长方形的面积是多少平方{u}？",
            "用铁丝围成一个周长为{P}{u}的长方形框架，已知一条边为{a}{u}，围成的长方形面积是多少平方{u}？",
            "一个{rect}的周长是{P}{u}，长是{a}{u}，它的面积是多少平方{u}？",
            "已知长方形周长{P}{u}，一边长{a}{u}，求面积是多少平方{u}。",
            "一个长方形周长{P}{u}，宽{a}{u}，它的面积是多少平方{u}？",
        ]
        held = [
            "某长方形周长{P}{u}、一边长{a}{u}，其面积为多少平方{u}？",
            "若长方形周长{P}{u}，一条边{a}{u}，则面积是多少平方{u}？",
            "已知长方形周长{P}{u}、一边{a}{u}，求面积（平方{u}）。",
        ]
        q = _pick(rng, heldout, train, held).format(
            rect=rect, P=P, a=num_str(a), u=u)
        body = f"P = {P}\na = {a}\nans = (sp.Rational(P, 2) - a)*a\n"
    elif sub == "rpsb":
        P = 2 * (a + b)
        ans = Fraction(b)
        train = [
            "一个长方形的周长是{P}{u}，长是{a}{u}，宽是多少{u}？",
            "一个{rect}的周长是{P}{u}，其中一条边是{a}{u}，另一条边是多少{u}？",
            "已知长方形周长{P}{u}，长{a}{u}，求宽。",
            "一个长方形周长{P}{u}，一边长{a}{u}，另一边长是多少{u}？",
        ]
        held = [
            "某长方形周长{P}{u}、一边长{a}{u}，求另一边（{u}）。",
            "若长方形周长{P}{u}，一边{a}{u}，则另一边是多少{u}？",
            "已知长方形周长{P}{u}、长{a}{u}，宽为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            rect=rect, P=P, a=num_str(a), u=u)
        body = f"P = {P}\na = {a}\nans = sp.Rational(P, 2) - a\n"
    elif sub == "sp":
        ans = Fraction(4 * a)
        train = [
            "一个{sq}的边长是{a}{u}，这个{sq}的周长是多少{u}？",
            "一块{sq}的边长为{a}{u}，它的周长是多少{u}？",
            "已知一个正方形的边长是{a}{u}，求它的周长。",
            "一个{sq}的边长{a}{u}，绕它一周的长度是多少{u}？",
            "一块正方形草坪的边长是{a}{u}，要在四周围上护栏，护栏至少长多少{u}？",
        ]
        held = [
            "某{sq}边长{a}{u}，其周长为多少{u}？",
            "若正方形边长{a}{u}，请计算其周长。",
            "测得正方形边长{a}{u}，周长是多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(sq=sq, a=num_str(a), u=u)
        body = f"a = {a}\nans = 4*a\n"
    elif sub == "sa":
        ans = Fraction(a * a)
        train = [
            "一个{sq}的边长是{a}{u}，这个{sq}的面积是多少平方{u}？",
            "一块{sq}的边长为{a}{u}，这块{sq}的面积是多少平方{u}？",
            "已知一个正方形的边长是{a}{u}，求它的面积。",
            "一个正方形花坛的边长是{a}{u}，它的面积是多少平方{u}？",
            "一块{sq}边长{a}{u}，它的面积是多少平方{u}？",
            "一个正方形的边长是{a}{u}，它的面积是多少平方{u}？",
        ]
        held = [
            "某{sq}边长{a}{u}，其面积为多少平方{u}？",
            "若正方形边长{a}{u}，请计算其面积。",
            "测得正方形边长{a}{u}，面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(sq=sq, a=num_str(a), u=u)
        body = f"a = {a}\nans = a**2\n"
    elif sub == "spa":
        P = 4 * a
        ans = Fraction(a * a)
        train = [
            "一个正方形的周长是{P}{u}，它的面积是多少平方{u}？",
            "一个{sq}的周长是{P}{u}，这个{sq}的面积是多少平方{u}？",
            "已知正方形周长{P}{u}，求它的面积。",
            "用一根长{P}{u}的铁丝围成一个正方形，这个正方形的面积是多少平方{u}？",
        ]
        held = [
            "某正方形周长{P}{u}，其面积为多少平方{u}？",
            "若正方形周长{P}{u}，请计算其面积。",
            "已知正方形周长{P}{u}，面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(sq=sq, P=P, u=u)
        body = f"P = {P}\nans = (sp.Rational(P, 4))**2\n"
    elif sub == "sas":
        a2 = rng.randint(2, 30)
        S = a2 * a2
        ans = Fraction(a2)
        train = [
            "一个正方形的面积是{S}平方{u}，它的边长是多少{u}？",
            "一个{sq}的面积是{S}平方{u}，边长是多少{u}？",
            "已知正方形面积{S}平方{u}，求它的边长。",
        ]
        held = [
            "某正方形面积{S}平方{u}，其边长为多少{u}？",
            "若正方形面积{S}平方{u}，请计算其边长。",
        ]
        q = _pick(rng, heldout, train, held).format(sq=sq, S=S, u=u)
        body = f"S = {S}\nans = sp.root(S, 2)\n"
    elif sub == "pa":
        ans = Fraction(a * b)
        train = [
            "一个{para}的底是{a}{u}，高是{b}{u}，它的面积是多少平方{u}？",
            "一块{para}的底是{a}{u}，这条底边上的高是{b}{u}，它的面积是多少平方{u}？",
            "已知一个平行四边形的底是{a}{u}，高是{b}{u}，求它的面积。",
            "一个平行四边形和梯形不同：现有一个平行四边形的底是{a}{u}，高是{b}{u}，求这个平行四边形的面积是多少平方{u}？",
            "一块{para}的底长{a}{u}，高{b}{u}，面积是多少平方{u}？",
            "一个{para}的底为{a}{u}，高为{b}{u}，求面积是多少平方{u}。",
        ]
        held = [
            "某{para}底{a}{u}、高{b}{u}，其面积为多少平方{u}？",
            "若平行四边形底{a}{u}、高{b}{u}，请计算其面积。",
            "测得平行四边形底{a}{u}、高{b}{u}，面积是多少平方{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            para=para, a=num_str(a), b=num_str(b), u=u)
        body = f"b = {a}\nh = {b}\nans = b*h\n"
    else:
        S = a * b
        ans = Fraction(b)
        train = [
            "一个平行四边形的面积是{S}平方{u}，底是{a}{u}，高是多少{u}？",
            "已知一个{para}的面积是{S}平方{u}，底是{a}{u}，求它的高。",
            "一块{para}的面积是{S}平方{u}，底边长{a}{u}，这条底边上的高是多少{u}？",
            "一个平行四边形面积{S}平方{u}，底{a}{u}，高是多少{u}？",
        ]
        held = [
            "某平行四边形面积{S}平方{u}、底{a}{u}，求高（{u}）。",
            "若平行四边形面积{S}平方{u}，底{a}{u}，则高是多少{u}？",
            "已知{para}面积{S}平方{u}、底{a}{u}，高为多少{u}？",
        ]
        q = _pick(rng, heldout, train, held).format(
            para=para, S=S, a=num_str(a), u=u)
        body = f"S = {S}\nb = {a}\nans = sp.Rational(S, b)\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "rect_sq_para"


# ---------------- Sequences: arithmetic nth term ----------------

def gen_seq_nth(rng, heldout):
    sub = rng.choice(["inc", "dec", "diff", "first", "idx", "from_p"])
    LAST_SUB["seq_nth"] = sub
    lo_a, hi_a = (51, 160) if heldout else (3, 60)
    d = rng.randint(2, 15)
    n = rng.randint(6, 45) if not heldout else rng.randint(46, 80)

    if sub == "inc":
        a1 = rng.randint(lo_a, hi_a)
        ans = Fraction(a1 + (n - 1) * d)
        train = [
            "一个等差数列的首项是{a1}，公差是{d}，第{n}项是多少？",
            "一个等差数列第1项是{a1}，从第2项起每一项都比前一项大{d}，第{n}项是多少？",
            "一列数按规律排列，第1个数是{a1}，以后每后一个数比前一个数大{d}，第{n}个数是多少？",
            "已知等差数列首项{a1}，公差{d}，求它的第{n}项。",
            "一个等差数列的第一项是{a1}，以后每一项比前一项多{d}，第{n}项是多少？",
            "等差数列{a1}，{a2}，{a3}，…，第{n}项是多少？",
            "已知一列数从{a1}开始，每次增加{d}，第{n}个数是多少？",
            "一个等差数列的第1项为{a1}，公差为{d}，则第{n}项为多少？",
            "若等差数列首项为{a1}，公差为{d}，求第{n}项。",
            "一个等差数列从{a1}开始，每一项比前一项大{d}，第{n}项是多少？",
        ]
        held = [
            "某数列首项{a1}，其后每项均比前项增加{d}，求第{n}项的值。",
            "数列第1项是{a1}，相邻两项之差恒为{d}，那么第{n}项等于多少？",
            "一个等差数列以{a1}开头，公差{d}，它的第{n}项是多少？",
            "按每次加{d}的规律从{a1}排下去，第{n}个数是？",
            "已知{a1}是等差数列的首项，{d}是公差，求第{n}项。",
        ]
        q = _pick(rng, heldout, train, held).format(
            a1=a1, d=d, n=n, a2=a1 + d, a3=a1 + 2 * d)
        body = f"a1 = {a1}\nd = {d}\nn = {n}\nans = a1 + (n - 1)*d\n"
    elif sub == "dec":
        n = rng.randint(5, 35)
        a1 = (n - 1) * d + rng.randint(5, 60)
        ans = Fraction(a1 - (n - 1) * d)
        train = [
            "一个等差数列第1项是{a1}，从第2项起每一项都比前一项少{d}，第{n}项是多少？",
            "一个等差数列的首项是{a1}，以后每一项比前一项少{d}，第{n}项是多少？",
            "一列数按规律排列，第1个数是{a1}，以后每后一个数比前一个数小{d}，第{n}个数是多少？",
            "已知等差数列首项{a1}，每一项比前一项少{d}，求第{n}项。",
            "一个等差数列的第一项是{a1}，公差为-{d}，第{n}项是多少？",
            "一个等差数列从{a1}开始，每次减少{d}，第{n}项是多少？",
            "等差数列{a1}，{a2}，{a3}，…，第{n}项是多少？",
        ]
        held = [
            "某数列首项{a1}，其后每项均比前项减少{d}，求第{n}项的值。",
            "数列第1项是{a1}，相邻两项之差恒为-{d}，那么第{n}项等于多少？",
            "一个等差数列以{a1}开头，每项比前项少{d}，它的第{n}项是多少？",
            "按每次减{d}的规律从{a1}排下去，第{n}个数是？",
        ]
        q = _pick(rng, heldout, train, held).format(
            a1=a1, d=d, n=n, a2=a1 - d, a3=a1 - 2 * d)
        body = f"a1 = {a1}\nd = {d}\nn = {n}\nans = a1 - (n - 1)*d\n"
    elif sub == "diff":
        p = rng.randint(1, 6)
        qidx = p + rng.randint(2, 8)
        ap = rng.randint(lo_a, hi_a + 40)
        aq = ap + (qidx - p) * d
        ans = Fraction(d)
        train = [
            "一个等差数列的第{p}项是{ap}，第{qidx}项是{aq}，这个等差数列的公差是多少？",
            "已知等差数列第{p}项为{ap}，第{qidx}项为{aq}，求这个数列的公差。",
            "一个等差数列的第{p}项等于{ap}，第{qidx}项等于{aq}，它的公差是多少？",
            "等差数列中，第{p}项是{ap}，第{qidx}项是{aq}，求公差。",
            "某等差数列第{p}项为{ap}，第{qidx}项为{aq}，这个数列的公差是多少？",
        ]
        held = [
            "某等差数列第{p}项={ap}、第{qidx}项={aq}，其公差为多少？",
            "若等差数列第{p}项是{ap}，第{qidx}项是{aq}，请计算公差。",
            "已知等差数列中a{p}={ap}，a{qidx}={aq}，求公差d。",
        ]
        q = _pick(rng, heldout, train, held).format(p=p, qidx=qidx, ap=ap, aq=aq)
        body = f"ap = {ap}\naq = {aq}\nans = sp.Rational(aq - ap, {qidx} - {p})\n"
    elif sub == "first":
        p = rng.randint(2, 5)
        qidx = p + rng.randint(2, 7)
        a1v = rng.randint(lo_a, hi_a)
        ap = a1v + (p - 1) * d
        aq = a1v + (qidx - 1) * d
        ans = Fraction(a1v)
        train = [
            "已知一个等差数列的第{p}项等于{ap}，第{qidx}项等于{aq}，求这个数列的首项（第1项）是多少？",
            "一个等差数列的第{p}项是{ap}，第{qidx}项是{aq}，这个数列的首项是多少？",
            "已知等差数列第{p}项为{ap}，第{qidx}项为{aq}，求首项。",
            "等差数列中第{p}项是{ap}，第{qidx}项是{aq}，它的第1项是多少？",
            "一个等差数列第{p}项等于{ap}，第{qidx}项等于{aq}，求第1项。",
        ]
        held = [
            "某等差数列第{p}项={ap}、第{qidx}项={aq}，其首项为多少？",
            "若等差数列第{p}项是{ap}，第{qidx}项是{aq}，请计算首项。",
            "已知等差数列a{p}={ap}，a{qidx}={aq}，求a1。",
        ]
        q = _pick(rng, heldout, train, held).format(p=p, qidx=qidx, ap=ap, aq=aq)
        body = (f"ap = {ap}\naq = {aq}\nd = sp.Rational(aq - ap, {qidx} - {p})\n"
                f"ans = ap - ({p} - 1)*d\n")
    elif sub == "idx":
        a1 = rng.randint(lo_a, hi_a)
        k = rng.randint(8, 60)
        v = a1 + (k - 1) * d
        ans = Fraction(k)
        train = [
            "一个等差数列首项是{a1}，公差是{d}，已知其中某一项是{v}，这一项是这个数列的第几项？",
            "一个等差数列的首项是{a1}，公差是{d}，若某一项为{v}，它是第几项？",
            "已知等差数列首项{a1}，公差{d}，数值{v}是这个数列的第几项？",
            "等差数列首项{a1}、公差{d}，第几项的值是{v}？",
            "一个等差数列从{a1}开始每次增加{d}，{v}是第几个数？",
        ]
        held = [
            "某等差数列首项{a1}、公差{d}，数值{v}是它的第几项？",
            "若等差数列首项{a1}，公差{d}，求使该项等于{v}的项数。",
            "已知等差数列首项{a1}，公差{d}，v={v}对应的项数是第几项？",
        ]
        q = _pick(rng, heldout, train, held).format(a1=a1, d=d, v=v)
        body = f"a1 = {a1}\nd = {d}\nans = sp.Rational({v} - a1, d) + 1\n"
    else:
        p = rng.randint(2, 8)
        ap = rng.randint(lo_a, hi_a + 30)
        n2 = p + rng.randint(3, 20)
        ans = Fraction(ap + (n2 - p) * d)
        train = [
            "一个等差数列的第{p}项是{ap}，公差是{d}，第{n2}项是多少？",
            "已知等差数列第{p}项为{ap}，公差为{d}，求第{n2}项。",
            "一个等差数列第{p}项等于{ap}，公差{d}，它的第{n2}项是多少？",
            "等差数列第{p}项是{ap}，以后每项比前项大{d}，第{n2}项是多少？",
        ]
        held = [
            "某等差数列第{p}项={ap}、公差{d}，其第{n2}项为多少？",
            "若等差数列第{p}项是{ap}，公差{d}，请计算第{n2}项。",
            "已知等差数列a{p}={ap}，d={d}，求a{n2}。",
        ]
        q = _pick(rng, heldout, train, held).format(p=p, ap=ap, d=d, n2=n2)
        body = f"ap = {ap}\nd = {d}\nans = ap + ({n2} - {p})*d\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "seq_nth"


# ---------------- Sequences: arithmetic sum ----------------

def gen_seq_sum(rng, heldout):
    sub = rng.choice(["fl", "fd", "fn"])
    LAST_SUB["seq_sum"] = sub
    lo_a, hi_a = (41, 120) if heldout else (2, 45)

    if sub == "fl":
        a1 = rng.randint(lo_a, hi_a)
        n = rng.randint(5, 40)
        an = a1 + (n - 1) * rng.randint(2, 14)
        if (n * (a1 + an)) % 2:
            an += 1
        ans = Fraction(n * (a1 + an), 2)
        train = [
            "一个等差数列的首项是{a1}，末项是{an}，一共有{n}项，这{n}项的和是多少？",
            "已知等差数列首项{a1}，末项{an}，共{n}项，求这{n}项的和。",
            "一个等差数列的首项为{a1}，末项为{an}，项数为{n}，这个数列的和是多少？",
            "等差数列首项{a1}，末项{an}，一共有{n}项，它们的总和是多少？",
            "一个等差数列从{a1}到{an}共有{n}项，求所有项的和。",
            "已知一个等差数列首项{a1}、末项{an}、项数{n}，求其前{n}项和。",
        ]
        held = [
            "某等差数列首项{a1}、末项{an}、项数{n}，其和为多少？",
            "若等差数列首项{a1}，末项{an}，共{n}项，请计算各项之和。",
            "已知等差数列首项{a1}，末项{an}，共{n}项，总和是多少？",
            "等差数列从{a1}到{an}共{n}项，求这{n}项之和。",
        ]
        q = _pick(rng, heldout, train, held).format(a1=a1, an=an, n=n)
        body = f"a1 = {a1}\nan = {an}\nn = {n}\nans = sp.Rational(n*(a1 + an), 2)\n"
    elif sub == "fd":
        a1 = rng.randint(lo_a, hi_a)
        d = rng.randint(2, 14)
        n = rng.randint(5, 35)
        ans = Fraction(n * (2 * a1 + (n - 1) * d), 2)
        train = [
            "等差数列的第1项是{a1}，公差为{d}，它前{n}项的总和是多少？",
            "一个等差数列首项是{a1}，公差是{d}，求这个数列前{n}项的和。",
            "已知等差数列首项{a1}，公差{d}，求前{n}项的和是多少？",
            "一个等差数列的第1项为{a1}，公差为{d}，前{n}项的和是多少？",
            "等差数列首项{a1}、公差{d}，它的前{n}项和是多少？",
            "已知一个等差数列从{a1}开始，公差为{d}，求前{n}项之和。",
        ]
        held = [
            "某等差数列首项{a1}、公差{d}，其前{n}项和为多少？",
            "若等差数列首项{a1}，公差{d}，请计算前{n}项之和。",
            "已知等差数列首项{a1}，公差{d}，求前{n}项总和。",
            "等差数列首项{a1}、公差{d}，前{n}项的和是多少？",
        ]
        q = _pick(rng, heldout, train, held).format(a1=a1, d=d, n=n)
        body = f"a1 = {a1}\nd = {d}\nn = {n}\nans = sp.Rational(n*(2*a1 + (n - 1)*d), 2)\n"
    else:
        n = rng.randint(5, 40)
        a1 = rng.randint(lo_a, hi_a)
        an = a1 + (n - 1) * rng.randint(2, 14)
        if (n * (a1 + an)) % 2:
            an += 1
        S = n * (a1 + an) // 2
        ans = Fraction(n)
        train = [
            "一个等差数列的首项是{a1}，末项是{an}，前{n}项的和是{S}，这个数列一共有多少项？",
            "已知等差数列首项{a1}，末项{an}，各项之和为{S}，求项数。",
            "一个等差数列首项{a1}、末项{an}，和为{S}，这个数列共有几项？",
            "等差数列从{a1}加到{an}，总和为{S}，一共有多少项？",
        ]
        held = [
            "某等差数列首项{a1}、末项{an}，各项和{S}，求项数。",
            "若等差数列首项{a1}，末项{an}，和为{S}，则共有多少项？",
            "已知等差数列首项{a1}、末项{an}、总和{S}，项数为多少？",
        ]
        q = _pick(rng, heldout, train, held).format(a1=a1, an=an, S=S, n=n)
        body = f"a1 = {a1}\nan = {an}\nS = {S}\nans = sp.Rational(2*S, a1 + an)\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "seq_sum"


# ---------------- Sequences: pattern / geometric ----------------

def gen_seq_other(rng, heldout):
    sub = rng.choice(["pnth", "pnext", "pnext_dec", "gnth", "gnext"])
    LAST_SUB["seq_other"] = sub
    if sub in ("pnth", "pnext", "pnext_dec"):
        if sub == "pnext_dec":
            d = -rng.randint(2, 9)
            a1 = rng.randint(30, 60) if not heldout else rng.randint(61, 120)
        else:
            d = rng.randint(2, 12)
            a1 = rng.randint(2, 20) if not heldout else rng.randint(21, 60)
        terms = [a1, a1 + d, a1 + 2 * d, a1 + 3 * d]
        tstr = "，".join(str(t) for t in terms)
        if sub == "pnth":
            n = rng.randint(10, 50) if not heldout else rng.randint(51, 90)
            ans = Fraction(a1 + (n - 1) * d)
            train = [
                "按规律排列的一列数：{tstr}，…，照这样排下去，第{n}个数是多少？",
                "找规律：{tstr}，…，第{n}个数是多少？",
                "一列数按规律排列：{tstr}，…，照这样排下去，第{n}个数是多少？",
                "观察规律：{tstr}，…，第{n}个数是多少？",
                "有一列数：{tstr}，…，按此规律第{n}个数是多少？",
                "按规律排列的一列数：{tstr}，…，第{n}个数是多少？",
            ]
            held = [
                "已知数列{tstr}，…，按此规律第{n}项等于多少？",
                "数列{tstr}，…，依此规律第{n}个数是多少？",
                "观察{tstr}，…，这列数的第{n}个数是多少？",
                "一列数{tstr}，…，照此规律排列，第{n}个数为多少？",
            ]
            q = _pick(rng, heldout, train, held).format(tstr=tstr, n=n)
            body = (f"a1 = {a1}\nd = {abs(d)}\nn = {n}\n"
                    + ("ans = a1 + (n - 1)*d\n" if d > 0 else "ans = a1 - (n - 1)*d\n"))
        elif sub == "pnext":
            ans = Fraction(a1 + 4 * d)
            train = [
                "找规律填数：{tstr}，下一个数是多少？",
                "按规律排列的一列数：{tstr}，下一个数是多少？",
                "一列数按规律排列：{tstr}，…，下一个数是多少？",
                "观察规律：{tstr}，接下来一个数是多少？",
                "找规律：{tstr}，下一个数是多少？",
                "有一列数：{tstr}，按此规律下一个数是多少？",
            ]
            held = [
                "数列{tstr}，…，依此规律下一个数是多少？",
                "已知{tstr}，…，按此规律接下来是哪个数？",
                "观察{tstr}，…，下一个数应为多少？",
            ]
            q = _pick(rng, heldout, train, held).format(tstr=tstr)
            body = f"a1 = {a1}\nd = {d}\nans = a1 + 4*d\n"
        else:
            ans = Fraction(a1 + 4 * d)
            train = [
                "找规律填数：{tstr}，下一个数是多少？",
                "按规律排列的一列数：{tstr}，…，下一个数是多少？",
                "一列数按规律排列：{tstr}，接下来一个数是多少？",
                "观察规律：{tstr}，下一个数是多少？",
            ]
            held = [
                "数列{tstr}，…，依此规律下一个数是多少？",
                "已知{tstr}，…，下一个数应为多少？",
            ]
            q = _pick(rng, heldout, train, held).format(tstr=tstr)
            body = f"a1 = {a1}\nd = {abs(d)}\nans = a1 - 4*d\n"
    else:
        a1 = rng.randint(2, 12) if not heldout else rng.randint(13, 30)
        q_choices = [2, 3, 4] if not heldout else [2, 3, 4, 5]
        qv = rng.choice(q_choices)
        if sub == "gnth":
            n = rng.randint(4, 8)
            ans = Fraction(a1 * qv ** (n - 1))
            train = [
                "一个等比数列的首项是{a1}，公比是{qv}，求这个等比数列的第{n}项是多少？",
                "已知等比数列首项{a1}，公比{qv}，求第{n}项。",
                "一个等比数列首项为{a1}，公比为{qv}，它的第{n}项是多少？",
                "等比数列的首项是{a1}，公比是{qv}，第{n}项是多少？",
                "一列数按规律排列：{t1}，{t2}，{t3}，…，第{n}个数是多少？",
            ]
            held = [
                "某等比数列首项{a1}、公比{qv}，其第{n}项为多少？",
                "若等比数列首项{a1}，公比{qv}，请计算第{n}项。",
                "已知等比数列首项{a1}，公比{qv}，求第{n}项的值。",
                "等比数列从{a1}开始，每项乘以{qv}，第{n}项是多少？",
            ]
            q = _pick(rng, heldout, train, held).format(
                a1=a1, qv=qv, n=n, t1=a1, t2=a1 * qv, t3=a1 * qv * qv)
            body = f"a1 = {a1}\nq = {qv}\nn = {n}\nans = a1*q**(n - 1)\n"
        else:
            ans = Fraction(a1 * qv ** 4)
            train = [
                "按规律排列的一列数：{t1}，{t2}，{t3}，{t4}，…，下一个数是多少？",
                "找规律填数：{t1}，{t2}，{t3}，{t4}，下一个数是多少？",
                "一列数按规律排列：{t1}，{t2}，{t3}，{t4}，接下来一个数是多少？",
                "观察规律：{t1}，{t2}，{t3}，{t4}，下一个数是多少？",
            ]
            held = [
                "数列{t1}，{t2}，{t3}，{t4}，…，依此规律下一个数是多少？",
                "已知{t1}，{t2}，{t3}，{t4}，…，下一个数应为多少？",
            ]
            q = _pick(rng, heldout, train, held).format(
                t1=a1, t2=a1 * qv, t3=a1 * qv * qv, t4=a1 * qv ** 3)
            body = f"a1 = {a1}\nq = {qv}\nans = a1*q**4\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "seq_other"


# ---------------- Engineering: work / rates ----------------

def gen_work_eng(rng, heldout):
    sub = rng.choice(["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w7b", "w7c", "w8",
                      "w9", "w10", "w11", "w12", "w13", "w14", "w16"])
    LAST_SUB["work_eng"] = sub

    if sub == "w1":
        n = rng.choice([4, 5, 6, 8, 10, 12, 15, 20, 25])
        L = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15])
        u = rng.choice(["千米", "米"])
        job = rng.choice(["水渠", "公路", "铁路", "管道", "小路", "隧道"])
        ans = Fraction(1, n)
        train = [
            "修一条{L}{u}长的{job}，{n}天修完，平均每天修这条{job}的多少．",
            "一条{L}{u}长的{job}，{n}天修完，平均每天修这条{job}的几分之几？",
            "工程队修一条{L}{u}的{job}，{n}天完成任务，平均每天完成全长的几分之几？",
            "修路队修一条{L}{u}长的{job}，{n}天修完，平均每天修全长的多少？",
            "要修一条长{L}{u}的{job}，{n}天修完，平均每天修这条{job}的几分之几．",
            "某工程队{L}{u}长的{job}用{n}天修完，平均每天修全长的几分之几？",
            "修一条长{L}{u}的{job}，{n}天修完，平均每天完成这条{job}的几分之几．",
        ]
        held = [
            "某{job}全长{L}{u}，{n}天修完，平均每天完成全长的几分之几？",
            "一条{L}{u}的{job}用了{n}天完工，平均每天修全长的多少？",
            "工程队{n}天修完一条{L}{u}长的{job}，平均每天完成全长的几分之几？",
            "若一条{L}{u}的{job}{n}天修完，则平均每天修这条{job}的几分之几？",
        ]
        q = _pick(rng, heldout, train, held).format(L=L, u=u, job=job, n=n)
        body = f"ans = sp.Rational(1, {n})\n"
    elif sub == "w2":
        den = rng.choice([4, 5, 6, 8, 10, 12, 15, 20, 25])
        num = rng.randint(2, den - 1) if rng.random() < 0.35 else 1
        ans = Fraction(den, num)
        job = rng.choice(["铁路", "公路", "水渠", "工程", "路"])
        train = [
            "修路队修一条{job}，每天修({num}/{den})，多少天可修完．",
            "一项工程，每天完成全长的({num}/{den})，多少天可以完成？",
            "某队修一条{job}，每天修全长的({num}/{den})，修完这条路需要多少天？",
            "一件工作，每天做它的({num}/{den})，几天能做完？",
            "修一条水渠，每天修全长的({num}/{den})，多少天修完？",
            "一个工程队每天完成总任务的({num}/{den})，完成全部任务要多少天．",
            "一项任务，每天完成({num}/{den})，多少天可以全部完成？",
            "修一条路，每天修({num}/{den})，多少天修完？",
        ]
        held = [
            "某工程每天完成全长的({num}/{den})，完成全部需要多少天？",
            "若一项工作每天推进({num}/{den})，多少天可以做完？",
            "一个施工队每天完成任务的({num}/{den})，完工共需多少天？",
            "每天修全长的({num}/{den})，修完这条水渠需要多少天．",
        ]
        q = _pick(rng, heldout, train, held).format(num=num, den=den, job=job)
        body = f"ans = sp.Rational({den}, {num})\n"
    elif sub == "w3":
        a, b = rng.choice([(10, 15), (12, 20), (20, 30), (15, 30), (10, 30), (12, 24),
                           (18, 36), (24, 48), (15, 10), (20, 60), (30, 60), (40, 60),
                           (8, 24), (12, 36), (16, 48), (25, 100), (6, 12), (9, 18),
                           (14, 21), (21, 42), (20, 20), (30, 20), (45, 30), (60, 40)])
        ans = Fraction(a * b, a + b)
        train = [
            "修一条路，甲工程队单独干要{a}天修完，乙工程队单独干要{b}天修完，如果两队合修，几天可以修完？",
            "一项工程，甲单独做{a}天完成，乙单独做{b}天完成，两人合作需要多少天完成？",
            "加工一批零件，师傅单独做{a}天完成，徒弟单独做{b}天完成，两人合作几天完成？",
            "挖一条水渠，甲队独做{a}天完工，乙队独做{b}天完工，两队合做几天完工？",
            "一份稿件，甲单独打{a}小时打完，乙单独打{b}小时打完，两人合打需要几小时？",
            "修路队修一条公路，甲队单独修{a}天完成，乙队单独修{b}天完成，两队同时修几天完成．",
            "一项工作，甲独做{a}天完成，乙独做{b}天完成，甲乙合作几天可以完成？",
        ]
        held = [
            "某工程甲队单独{a}天完工，乙队单独{b}天完工，两队合作需要多少天？",
            "若一项任务甲单独需{a}天、乙单独需{b}天，二人合作几天完成？",
            "甲乙两人各自独做一项工作分别需{a}天和{b}天，合作完成需几天？",
            "一条水渠甲队独修{a}天、乙队独修{b}天可完工，两队合修几天完工？",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, b=b)
        body = f"ans = sp.Rational({a}*{b}, {a} + {b})\n"
    elif sub == "w4":
        pairs = [(8, 6), (10, 15), (12, 8), (15, 10), (20, 15), (24, 18), (30, 20),
                 (12, 18), (16, 12), (20, 30), (25, 20), (18, 12), (24, 36), (15, 20)]
        for _ in range(60):
            a, b = rng.choice(pairs)
            t = rng.randint(1, a - 1)
            ans = t + Fraction(a - t, a) * b
            if ans.denominator == 1:
                break
        train = [
            "一项工程，甲单独做{a}天完成，甲先做了{t}天，剩下的由乙单独做，乙单独完成这项工程需要{b}天，完成这项工程一共用了多少天？",
            "修一条水渠，甲队独修{a}天完成，甲队先修了{t}天，余下的由乙队独修，乙队独修需要{b}天，一共用了多少天？",
            "加工一批零件，甲单独做{a}天完成，甲先做{t}天后由乙接着做，乙单独做需{b}天，完成任务共需几天？",
            "一项工作，甲先单独做{t}天，剩下的由乙单独做，已知甲独做{a}天完成，乙独做{b}天完成，完成这项工作共用多少天．",
            "修一条公路，甲队单独修{a}天完成，先由甲队修{t}天，剩下的由乙队修，乙队单独修需要{b}天，一共用了多少天？",
        ]
        held = [
            "某工程甲独做{a}天完成，甲先做{t}天后乙接手，乙独做需{b}天，总共用多少天？",
            "若一项任务甲单独{a}天完成，甲先做{t}天，余下由乙单独做且乙独做需{b}天，共需多少天？",
            "甲、乙单独完成一项工作分别需{a}天和{b}天，甲先做{t}天后乙做剩余部分，共用几天？",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, b=b, t=t)
        body = f"ans = {t} + sp.Rational({a} - {t}, {a})*{b}\n"
    elif sub == "w5":
        pairs = [(10, 15), (12, 24), (20, 30), (15, 30), (12, 20), (24, 36), (30, 60),
                 (20, 60), (18, 36), (16, 48), (40, 60), (25, 100), (10, 30)]
        for _ in range(80):
            a, b = rng.choice(pairs)
            t = rng.randint(1, a - 1)
            ans = t + Fraction(a - t, a) / (Fraction(1, a) + Fraction(1, b))
            if ans.denominator == 1:
                break
        train = [
            "一项工程，甲单独做{a}天完成，乙单独做{b}天完成。甲先做了{t}天，然后两人合作，还需要多少天才能完成？",
            "修一条公路，甲队独修{a}天完成，乙队独修{b}天完成，甲队先修{t}天后两队合修，还要几天修完？",
            "一批零件，师傅独做{a}天完成，徒弟独做{b}天完成，师傅先做{t}天，然后两人合作，还需几天完成？",
            "一项任务，甲独做{a}天完工，乙独做{b}天完工，甲先做{t}天后乙加入合作，余下部分还要几天完成．",
            "修一条水渠，甲队单独修{a}天完成，乙队单独修{b}天完成，甲队先修{t}天，剩下的两队合修，还需要多少天？",
        ]
        held = [
            "某工程甲独做{a}天、乙独做{b}天可完成，甲先做{t}天后二人合作，还需多少天？",
            "若一项工作甲单独需{a}天、乙单独需{b}天，甲先做{t}天，之后两人合做，余下需几天？",
            "甲乙独做一项任务分别要{a}天和{b}天，甲先做{t}天后乙加入，还要几天完工？",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, b=b, t=t)
        body = (f"ans = {t} + sp.Rational({a} - {t}, {a}) / "
                f"(sp.Rational(1, {a}) + sp.Rational(1, {b}))\n")
    elif sub == "w6":
        a = rng.choice([6, 8, 10, 12, 15, 20, 24])
        b = rng.choice([6, 8, 10, 12, 14, 15, 20, 24, 30])
        t = rng.randint(2, 6)
        ans = Fraction(t * (a + b), a * b)
        train = [
            "一件工程，甲单独做{a}天可以完成，乙单独做{b}天可以完成，甲乙合做{t}天，可以完成全工程的多少．",
            "一项工程，甲队独做{a}天完成，乙队独做{b}天完成，两队合做{t}天完成全工程的几分之几？",
            "修一条路，甲单独修{a}天完成，乙单独修{b}天完成，两人合修{t}天，修了这条路的几分之几？",
            "一份稿件，甲单独打{a}小时完成，乙单独打{b}小时完成，两人合打{t}小时完成这份稿件的几分之几？",
            "一项工作，甲独做{a}天完成，乙独做{b}天完成，甲乙合做{t}天完成了全部工作的几分之几？",
        ]
        held = [
            "某工程甲独做{a}天、乙独做{b}天完成，二人合做{t}天完成了工程的几分之几？",
            "若甲、乙单独完成一项任务分别需{a}天和{b}天，合作{t}天完成总任务的多少？",
            "一条水渠甲队独修{a}天、乙队独修{b}天，两队合修{t}天完成了全长的几分之几？",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, b=b, t=t)
        body = f"ans = sp.Rational({t}*({a} + {b}), {a}*{b})\n"
    elif sub == "w7":
        x = rng.choice([20, 25, 30, 35, 40, 50, 60, 75, 80, 100, 120, 150, 160, 200])
        n = rng.choice([10, 12, 15, 18, 20, 24, 25, 30])
        d = rng.choice([5, 10, 15, 20, 25, 40, 50])
        for _ in range(80):
            if Fraction(x * n, x + d).denominator == 1:
                break
            d = rng.choice([5, 10, 15, 20, 25, 40, 50])
        y = x + d
        ans = Fraction(x * n, y)
        train = [
            "工程队修一条公路，计划每天修{x}米，{n}天修完，实际每天比计划多修{d}米，实际多少天修完这条公路？",
            "加工一批零件，原计划每天加工{x}个，{n}天完成任务，实际每天加工{y}个，实际用了多少天？",
            "修路队原计划每天修{x}米，{n}天完成任务，实际每天比计划多修{d}米，实际用了多少天？",
            "工厂原计划每天生产{x}套服装，{n}天完成，实际每天生产{y}套，实际多少天完成？",
            "一项工程原计划每天完成{x}米，{n}天完工，实际每天完成{y}米，实际几天完工？",
        ]
        held = [
            "某工程计划每天{x}米、{n}天完成，实际每天多修{d}米，实际用多少天？",
            "若原计划每天加工{x}个零件、{n}天完成，实际每天加工{y}个，实际几天完成？",
            "修一条路原计划每天{x}米，{n}天修完，实际每天修{y}米，需多少天？",
        ]
        q = _pick(rng, heldout, train, held).format(x=x, y=y, n=n, d=d)
        body = f"ans = sp.Rational({x}*{n}, {y})\n"
    elif sub == "w7b":
        x = rng.choice([20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 160, 200])
        n = rng.choice([10, 12, 15, 18, 20, 24, 25, 30])
        d = rng.choice([5, 10, 15, 20, 25, 40, 50])
        for _ in range(80):
            if Fraction(x * n, x + d).denominator == 1:
                break
            d = rng.choice([5, 10, 15, 20, 25, 40, 50])
        y = x + d
        actual = Fraction(x * n, y)
        ans = n - actual
        train = [
            "玩具厂计划{n}天制作玩具，每天制作{x}个，现由于技术水平提高，每天比原计划多做{d}个，可以提前多少天完成任务？",
            "修路队原计划{n}天修完一条路，每天修{x}米，实际每天多修{d}米，可以提前几天完成？",
            "工厂原计划{n}天生产零件{x}个/天，实际每天生产{y}个，提前几天完成任务？",
            "一项工程计划{n}天完成，每天完成{x}米，实际每天完成{y}米，可以提前多少天完工？",
        ]
        held = [
            "某任务原计划{n}天、每天{x}个，实际每天多做{d}个，可提前几天完成？",
            "若原计划{n}天每天修{x}米，实际每天修{y}米，提前几天完工？",
            "计划{n}天每天生产{x}件，实际每天生产{y}件，提前多少天完成？",
        ]
        q = _pick(rng, heldout, train, held).format(x=x, y=y, n=n, d=d)
        body = f"ans = {n} - sp.Rational({x}*{n}, {y})\n"
    elif sub == "w7c":
        x = rng.choice([20, 25, 30, 40, 50, 60, 80, 100, 120])
        n = rng.choice([10, 12, 15, 18, 20, 24, 25, 30])
        t = rng.choice([2, 3, 4, 5, 6, 8])
        if t >= n:
            t = 2
        ans = Fraction(x * n, n - t)
        train = [
            "修路队原计划每天修路{x}米，{n}天完成任务，实际提前{t}天完成任务，实际每天修路多少米？",
            "工厂原计划每天生产{x}个零件，{n}天完成，实际提前{t}天完成，实际每天生产多少个？",
            "工程队计划每天修{x}米，{n}天修完，实际提前{t}天完工，实际每天修多少米？",
            "一项任务原计划每天做{x}个，{n}天完成，实际提前{t}天完成，实际每天做多少个？",
        ]
        held = [
            "某工程计划每天{x}米、{n}天完成，实际提前{t}天，实际每天修多少米？",
            "若原计划每天生产{x}件、{n}天完成，实际提前{t}天，实际每天生产多少件？",
            "计划每天修{x}米，{n}天修完，结果提前{t}天完成，实际每天修多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(x=x, n=n, t=t)
        body = f"ans = sp.Rational({x}*{n}, {n} - {t})\n"
    elif sub == "w8":
        for _ in range(80):
            p1 = rng.choice([10, 12, 15, 16, 18, 20, 24, 25, 30, 36, 40, 48, 60])
            n1 = rng.choice([8, 10, 12, 15, 16, 18, 20, 24, 25, 30])
            p2 = rng.choice([10, 12, 15, 16, 18, 20, 24, 25, 30, 36, 40, 48, 60, 80])
            if p2 != p1 and (p1 * n1) % p2 == 0:
                break
        ans = Fraction(p1 * n1, p2)
        train = [
            "某配件工厂原计划派{p1}人完成一项装配任务，{n1}天完成，因为工作需要，实际派了{p2}人，假设这些人的工作效率相同，实际几天可以完成任务．",
            "修一条路，{p1}人{n1}天可以修完，照这样计算，{p2}人需要多少天修完？",
            "一项工程，{p1}名工人{n1}天完成，如果改派{p2}名工人，需要多少天完成？",
            "学校用{p1}辆车运一批书，{n1}次运完，若改用{p2}辆车，几次可以运完？",
            "加工一批零件，{p1}台机器{n1}天完成，现改用{p2}台机器，几天可以完成？",
        ]
        held = [
            "某工程{p1}人{n1}天完成，若改派{p2}人（效率相同），需要多少天？",
            "若{p1}名工人{n1}天可完工，同样效率下{p2}名工人需几天？",
            "一项任务原需{p1}人{n1}天，现派出{p2}人，需多少天完成？",
        ]
        q = _pick(rng, heldout, train, held).format(p1=p1, n1=n1, p2=p2)
        body = f"ans = sp.Rational({p1}*{n1}, {p2})\n"
    elif sub == "w9":
        daily = rng.randint(5, 90)
        d = rng.randint(3, 10)
        R = rng.randint(10, 200)
        L = R + daily * d
        ans = Fraction(daily)
        train = [
            "修路队要修一条{L}千米的公路，修了{d}天后还剩{R}千米，修路队平均每天修多少千米．",
            "工程队修一条{L}米长的水渠，{d}天修了{M}米，平均每天修多少米？",
            "修一条{L}米长的路，已经修了{d}天，还剩{R}米没修，平均每天修多少米？",
            "筑路队修一条长{L}米的公路，修了{d}天后还剩{R}米，平均每天修多少米？",
            "修一条水渠，全长{L}米，已经修了{d}天，还剩{R}米，平均每天修多少米？",
        ]
        held = [
            "某公路全长{L}千米，修了{d}天后剩{R}千米，平均每天修多少千米？",
            "若一条{L}米的路修了{d}天还剩{R}米，平均每天修多少米？",
            "一条水渠长{L}米，{d}天修了{M}米，平均每天修多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(L=L, R=R, d=d, M=L - R)
        body = f"ans = sp.Rational({L} - {R}, {d})\n"
    elif sub == "w10":
        T, p = rng.choice([(100, 20), (120, 25), (150, 40), (200, 30), (240, 25), (300, 40),
                           (400, 25), (500, 60), (600, 30), (800, 25), (1000, 40), (1000, 75),
                           (120, 60), (200, 80), (400, 50), (240, 75)])
        A = T * p // 100
        kind = rng.choice(["remain", "done", "total"])
        if kind == "remain":
            ans = Fraction(T - A)
            train = [
                "胜利工程队修一条水渠，第一周修了{A}米，正好修了{p}%．还剩下多少米没有修？",
                "修路队修一条公路，已经修了{A}米，正好是全长的{p}%，还剩下多少米没修？",
                "一条水渠修了{A}米，占全长的{p}%，还剩多少米没有修？",
                "工程队修一条路，已修{A}米，完成了全长的{p}%，还剩多少米？",
            ]
            held = [
                "某工程已修{A}米，正好占全长的{p}%，剩余多少米未修？",
                "若一条公路修了{A}米，完成全长的{p}%，还剩多少米？",
                "修路队完成{A}米，占全长的{p}%，余下多少米？",
            ]
            q = _pick(rng, heldout, train, held).format(A=A, p=p)
            body = f"ans = sp.Rational({A}*100, {p}) - {A}\n"
        elif kind == "done":
            ans = Fraction(A)
            train = [
                "修路队计划修路{T}千米，已经修了{p}%，已经修了多少千米？",
                "一条公路全长{T}米，已经修了{p}%，已经修了多少米？",
                "工程队计划修一条{T}米长的水渠，已经完成了{p}%，完成了多少米？",
                "学校计划植树{T}棵，已经完成了{p}%，已经植树多少棵？",
            ]
            held = [
                "某工程计划修路{T}米，已完成{p}%，完成了多少米？",
                "若一条水渠全长{T}米，修了{p}%，已修多少米？",
                "计划植树{T}棵，完成{p}%，已植树多少棵？",
            ]
            q = _pick(rng, heldout, train, held).format(T=T, p=p)
            body = f"ans = sp.Rational({T}*{p}, 100)\n"
        else:
            ans = Fraction(T)
            train = [
                "学校运来一批图书，第一天借出{p}%，正好是{A}本，这批图书共有多少本？",
                "一条公路已经修了{A}米，占全长的{p}%，这条公路全长多少米？",
                "工程队修一条水渠，已经修了{A}米，正好是全长的{p}%，这条水渠全长多少米？",
                "某工厂生产一批零件，已完成{A}个，占总数的{p}%，这批零件共有多少个？",
            ]
            held = [
                "某批图书借出{p}%正好是{A}本，这批图书共有多少本？",
                "若一条公路已修{A}米，占全长{p}%，全长是多少米？",
                "完成了{A}个零件，占总数的{p}%，总数是多少个？",
            ]
            q = _pick(rng, heldout, train, held).format(T=T, p=p, A=A)
            body = f"ans = sp.Rational({A}*100, {p})\n"
    elif sub == "w11":
        R = rng.randint(20, 160)
        k = rng.randint(3, 8)
        m = rng.randint(10, 60)
        A = k * R - m
        ans = Fraction(R)
        train = [
            "工程队修一条水渠，已经完成{A}米，比剩下的{k}倍少{m}米．还剩下多少米没有完成？",
            "修路队修一条公路，已修的比未修的{k}倍少{m}米，已知已修{A}米，还剩多少米没修？",
            "某工厂生产一批零件，已经生产的比剩下的{k}倍少{m}个，已生产{A}个，还剩多少个？",
            "修一条路，已修长度比剩下的{k}倍少{m}米，已修{A}米，剩下多少米？",
        ]
        held = [
            "某工程已完成{A}米，比剩余部分的{k}倍少{m}米，剩余多少米？",
            "若已修{A}米，比未修的{k}倍少{m}米，未修多少米？",
            "已生产{A}个零件，比剩下的{k}倍少{m}个，还剩多少个？",
        ]
        q = _pick(rng, heldout, train, held).format(A=A, k=k, m=m)
        body = f"ans = sp.Rational({A} + {m}, {k})\n"
    elif sub == "w12":
        a, p = rng.choice([(10, 80), (12, 75), (15, 60), (20, 80), (10, 50), (8, 80),
                           (20, 125), (16, 80), (25, 50), (12, 60), (18, 75), (30, 120)])
        ans = Fraction(a * 100, p)
        train = [
            "一项工程，如果由甲独做，{a}天完成．已知乙的工作效率是甲的{p}%，如果工程由乙独自完成，需要几天完成？",
            "修一条路，甲队单独修{a}天完成，乙队的效率是甲队的{p}%，乙队单独修需要多少天？",
            "加工一批零件，甲单独做{a}小时完成，乙每小时加工的个数是甲的{p}%，乙单独做需几小时？",
            "一项工作，甲独做{a}天完成，乙的工效是甲的{p}%，乙独做这项工作需要多少天？",
        ]
        held = [
            "某工程甲独做{a}天完成，乙的效率为甲的{p}%，乙独做需多少天？",
            "若甲单独完成一项任务需{a}天，乙的效率是甲的{p}%，乙单独完成需几天？",
            "甲独做{a}天完工，乙的工效是甲的{p}%，乙独做要几天？",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, p=p)
        body = f"ans = sp.Rational({a}*100, {p})\n"
    elif sub == "w13":
        days = rng.randint(3, 25)
        x = rng.randint(4, 60)
        y = rng.randint(4, 60)
        L = (x + y) * days
        ans = Fraction(days)
        u = rng.choice(["米", "千米"])
        train = [
            "甲、乙两个工程队修一条长{L}{u}的公路，他们从两端同时开工，甲队每天修{x}{u}，乙队每天修{y}{u}，多少天后能够修完这条公路？",
            "一条水渠长{L}{u}，甲队每天修{x}{u}，乙队每天修{y}{u}，两队从两端同时施工，几天可以修完？",
            "修一条{L}{u}长的隧道，甲队每天掘进{x}{u}，乙队每天掘进{y}{u}，两队同时从两端掘进，多少天打通？",
            "一段公路长{L}{u}，甲队每天修{x}{u}，乙队每天修{y}{u}，两队合修几天完成？",
            "一条路长{L}{u}，甲队每天铺{x}{u}，乙队每天铺{y}{u}，两队同时从两端铺，几天铺完？",
        ]
        held = [
            "某公路长{L}{u}，甲乙两队每天分别修{x}{u}、{y}{u}，从两端同时开工需几天修完？",
            "若水渠长{L}{u}，两队每天分别修{x}{u}和{y}{u}，合修需多少天？",
            "一条隧道长{L}{u}，两队每天分别掘进{x}{u}、{y}{u}，同时施工几天打通？",
        ]
        q = _pick(rng, heldout, train, held).format(L=L, x=x, y=y, u=u)
        body = f"ans = sp.Rational({L}, {x} + {y})\n"
    elif sub == "w14":
        p = rng.choice([4, 5, 6, 8, 10, 12, 15, 20, 24, 25])
        d = rng.choice([3, 4, 5, 6, 8, 10, 12])
        per = rng.randint(5, 80)
        W = p * d * per
        ans = Fraction(per)
        train = [
            "修一条路，{p}人工作{d}天修路{W}米，平均每人每天修多少米？",
            "加工一批零件，{p}名工人{d}天加工{W}个，平均每人每天加工多少个？",
            "绿化队{p}人{d}天植树{W}棵，平均每人每天植树多少棵？",
            "{p}台机器{d}小时生产{W}个零件，平均每台机器每小时生产多少个？",
            "修路队{p}人{d}天修路{W}米，平均每人每天修路多少米？",
        ]
        held = [
            "某工程{p}人{d}天完成{W}米，平均每人每天完成多少米？",
            "若{p}名工人{d}天加工{W}个零件，平均每人每天加工多少个？",
            "{p}台机器{d}小时生产{W}件产品，平均每台每小时生产多少件？",
        ]
        q = _pick(rng, heldout, train, held).format(p=p, d=d, W=W)
        body = f"ans = sp.Rational({W}, {p}*{d})\n"
    else:
        a = rng.choice([2, 4, 5])
        b = rng.choice([3, 5, 8, 10])
        if b <= a:
            b = a + 3
        d = rng.choice([3, 4, 5, 6, 8, 10])
        x = a * rng.randint(4, 20)
        total = x * d * b // a
        ans = Fraction(total)
        train = [
            "修路队修一条公路，每天修{x}米，{d}天修了全长的({a}/{b})，这条公路全长多少米？",
            "修一条水渠，每天修{x}米，{d}天完成了全长的({a}/{b})，这条水渠长多少米？",
            "工程队铺一条路，{d}天铺了全长的({a}/{b})，平均每天铺{x}米，这条路全长多少米？",
            "某工程队修路，每天修{x}米，{d}天修了全长的({a}/{b})，这条路全长多少米？",
        ]
        held = [
            "某公路每天修{x}米，{d}天完成全长的({a}/{b})，全长多少米？",
            "若一条水渠每天修{x}米，{d}天修了全长的({a}/{b})，水渠全长多少米？",
            "工程队每天铺{x}米，{d}天铺了全长的({a}/{b})，全长是多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, b=b, d=d, x=x)
        body = f"ans = sp.Rational({x}*{d}*{b}, {a})\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "work_eng"


# ---------------- Engineering: ratio allocation ----------------

def gen_alloc_ratio(rng, heldout):
    sub = rng.choice(["r1", "r2", "r3", "r4", "r5", "r6"])
    LAST_SUB["alloc_ratio"] = sub

    if sub == "r1":
        a, b = rng.choice([(2, 3), (3, 5), (1, 4), (2, 5), (3, 4), (5, 7), (1, 2), (4, 5), (3, 7)])
        unit = rng.randint(10, 120)
        total = (a + b) * unit
        ans = Fraction(total * a, a + b)
        train = [
            "把{total}元按{a}:{b}分给甲、乙两队，甲队分得多少元？",
            "一项工程款{total}元按{a}:{b}分配给甲、乙两队，甲队应分得多少元？",
            "学校把{total}本图书按{a}:{b}分给甲、乙两个班，甲班分得多少本？",
            "甲乙两人合做一项工程共得报酬{total}元，按工作量{a}:{b}分配，甲应得多少元？",
            "一批货物{total}吨按{a}:{b}分给两辆车运，第一辆运多少吨？",
            "把{total}元奖金按{a}:{b}分给甲、乙两人，甲分得多少元？",
        ]
        held = [
            "某笔款项{total}元按{a}:{b}由甲、乙两队分享，甲队所得为多少元？",
            "若{total}本图书按{a}:{b}分给两个班，甲班分得多少本？",
            "一批{total}吨货物按{a}:{b}分配，第一份是多少吨？",
            "一项{total}元的工程款按{a}:{b}分配，甲队分得多少元？",
        ]
        q = _pick(rng, heldout, train, held).format(total=total, a=a, b=b)
        body = f"ans = sp.Rational({total}*{a}, {a} + {b})\n"
    elif sub == "r2":
        fr1, fr2 = rng.choice([((2, 5), (1, 3)), ((3, 5), (1, 4)), ((1, 2), (1, 3)),
                               ((3, 4), (1, 5)), ((2, 3), (1, 4)), ((4, 5), (1, 3)),
                               ((3, 8), (1, 4)), ((5, 6), (1, 3)), ((1, 3), (1, 5)),
                               ((3, 5), (1, 5))])
        diff = Fraction(fr1[0], fr1[1]) - Fraction(fr2[0], fr2[1])
        total = rng.choice([3600, 4800, 6000, 7200, 9000, 12000])
        m = int(total * diff)
        assert Fraction(m) == total * diff
        ans = Fraction(total)
        train = [
            "甲乙两个工程队合修一条路，甲队修了全长的({a}/{b})，乙队修了全长的({c}/{d})，甲队比乙队多修了{m}米，这条路共多少米？",
            "修一条公路，甲队修了全长的({a}/{b})，乙队修了全长的({c}/{d})，甲队比乙队多修{m}米，这条公路全长多少米？",
            "一项工程，甲完成了全工程的({a}/{b})，乙完成了全工程的({c}/{d})，甲比乙多完成{m}米，这项工程全长多少米？",
            "修一条水渠，甲队修了全长的({a}/{b})，乙队修了全长的({c}/{d})，甲队比乙队多修{m}米，这条水渠全长多少米？",
        ]
        held = [
            "某公路甲队修了全长的({a}/{b})、乙队修了({c}/{d})，甲比乙多修{m}米，全长多少米？",
            "若一项工程甲完成({a}/{b})、乙完成({c}/{d})，甲比乙多完成{m}米，总长多少米？",
            "修一条路，甲完成全长的({a}/{b})，乙完成({c}/{d})，甲比乙多{m}米，这条路全长多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(
            a=fr1[0], b=fr1[1], c=fr2[0], d=fr2[1], m=m)
        body = (f"ans = sp.Rational({m}, 1) / (sp.Rational({fr1[0]}, {fr1[1]}) - "
                f"sp.Rational({fr2[0]}, {fr2[1]}))\n")
    elif sub == "r3":
        fr1, fr2 = rng.choice([((2, 5), (1, 3)), ((1, 4), (1, 5)), ((1, 3), (1, 4)),
                               ((2, 5), (1, 4)), ((1, 3), (1, 6)), ((3, 8), (1, 4)),
                               ((2, 5), (1, 5)), ((1, 2), (1, 4))])
        rest = 1 - Fraction(fr1[0], fr1[1]) - Fraction(fr2[0], fr2[1])
        total = rng.choice([2400, 3000, 3600, 4200, 4800, 6000, 7200, 9000, 12000])
        m = int(total * rest)
        assert Fraction(m) == total * rest
        ans = Fraction(total)
        train = [
            "修一条水渠，第一次修了全长的({a}/{b})，第二次修了全长的({c}/{d})，还剩{m}米没修，求这条水渠全长多少米？",
            "一条公路，第一天修了全长的({a}/{b})，第二天修了全长的({c}/{d})，还剩{m}米没修，这条公路全长多少米？",
            "修一条路，第一周修了全长的({a}/{b})，第二周修了全长的({c}/{d})，还剩下{m}米没有修，这条路全长多少米？",
            "一项工程，甲队完成全长的({a}/{b})，乙队完成全长的({c}/{d})，还剩{m}米未完成，这项工程全长多少米？",
        ]
        held = [
            "某水渠第一次修了({a}/{b})，第二次修了({c}/{d})，还剩{m}米，全长多少米？",
            "若一条公路先后修了全长的({a}/{b})和({c}/{d})，还剩{m}米，全长多少米？",
            "一项工程完成({a}/{b})和({c}/{d})后还剩{m}米，总长多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(
            a=fr1[0], b=fr1[1], c=fr2[0], d=fr2[1], m=m)
        body = (f"ans = sp.Rational({m}, 1) / (1 - sp.Rational({fr1[0]}, {fr1[1]}) - "
                f"sp.Rational({fr2[0]}, {fr2[1]}))\n")
    elif sub == "r4":
        a, b = rng.choice([(3, 1), (4, 1), (5, 2), (5, 3), (7, 3), (3, 2), (4, 3), (5, 1)])
        unit = rng.randint(8, 40)
        diff = (a - b) * unit
        ans = Fraction(diff * a, a - b)
        train = [
            "晓明家5月份水费比电费少付{diff}元，电费与水费的比是{a}:{b}．晓明家应付电费多少元？",
            "小明家电费比水费多{diff}元，电费与水费的比是{a}:{b}，电费是多少元？",
            "甲、乙两数的比是{a}:{b}，甲数比乙数多{diff}，甲数是多少？",
            "两个工程队修路，甲队修的长度与乙队的比是{a}:{b}，甲队比乙队多修{diff}米，甲队修了多少米？",
            "商店里苹果与梨的重量比是{a}:{b}，苹果比梨多{diff}千克，苹果有多少千克？",
        ]
        held = [
            "某家庭电费与水费之比为{a}:{b}，电费比水费多{diff}元，电费是多少元？",
            "若甲乙两数之比为{a}:{b}，甲比乙多{diff}，甲数是多少？",
            "两队修路长度比{a}:{b}，甲比乙多{diff}米，甲修了多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(diff=diff, a=a, b=b)
        body = f"ans = sp.Rational({diff}*{a}, {a} - {b})\n"
    elif sub == "r5":
        a, b = rng.choice([(3, 5), (2, 5), (3, 7), (4, 7), (2, 3), (5, 8), (3, 8), (4, 9)])
        unit = rng.randint(5, 50)
        m = (b - a) * unit
        total = (a + b) * unit
        ans = Fraction(total)
        train = [
            "一批零件，甲、乙两人单独完成，所需的时间之比是{a}:{b}．现两人合作，完成任务时，甲比乙多加工{m}个，则这批零件有多少个？",
            "加工一批零件，甲乙单独完成所需时间比是{a}:{b}，两人合作完成任务时甲比乙多加工{m}个，这批零件共有多少个？",
            "一项工程，甲乙单独完成所需时间之比为{a}:{b}，两人合作完成时甲比乙多完成{m}米，这项工程共有多少米？",
            "甲、乙两人单独完成一项任务所需时间比是{a}:{b}，合作完成时甲比乙多做{m}个，这批任务共有多少个？",
        ]
        held = [
            "某批零件甲乙单独完成的时间比为{a}:{b}，合作完成时甲比乙多做{m}个，这批零件共有多少个？",
            "若甲乙单独完成一项工作所需时间比{a}:{b}，合作时甲比乙多做{m}个，总量是多少？",
            "一项任务甲、乙单独做所需时间之比{a}:{b}，两人合做甲比乙多完成{m}个，任务总量是多少个？",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, b=b, m=m)
        body = f"ans = sp.Rational({m}*({a} + {b}), {b} - {a})\n"
    else:
        a, b = rng.choice([(1, 100), (1, 50), (1, 20), (1, 10), (2, 3), (1, 4), (1, 8)])
        unit = rng.randint(2, 20)
        total = Fraction((a + b) * unit)
        ans = Fraction(total * b, a + b)
        train = [
            "有药水{total}千克，其中药粉和水的比是{a}:{b}，则水有多少千克．",
            "配制一种药水{total}千克，药粉与水的比是{a}:{b}，其中水有多少千克？",
            "一种混凝土{total}吨，水泥、沙子、水的比是{a}:{b}:{c}，水有多少吨？",
            "把{total}千克糖水分给甲乙两瓶，甲乙重量比是{a}:{b}，乙瓶有多少千克？",
            "配制盐水{total}克，盐与水的比是{a}:{b}，水有多少克？",
        ]
        held = [
            "某药水{total}千克，药粉与水的比为{a}:{b}，水有多少千克？",
            "若{total}克糖水中糖与水之比为{a}:{b}，水的质量是多少克？",
            "配制{total}千克药水，药粉与水的比是{a}:{b}，水有多少千克？",
        ]
        tpl = _pick(rng, heldout, train, held)
        if "{c}" in tpl:
            c = rng.randint(2, 5)
            tot3 = (a + b + c) * unit
            ans = Fraction(tot3 * c, a + b + c)
            q = tpl.format(total=tot3, a=a, b=b, c=c)
            body = f"ans = sp.Rational({tot3}*{c}, {a} + {b} + {c})\n"
        else:
            q = tpl.format(total=num_str(total), a=a, b=b, c=0)
            body = f"ans = sp.Rational({num_lit(total)}*{b}, {a} + {b})\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "alloc_ratio"


# ---------------- Functions: symbol chains & custom operations ----------------

def gen_func_symbol(rng, heldout):
    sub = rng.choice(["chain", "chain", "twoeq", "op"])
    LAST_SUB["func_symbol"] = sub

    if sub == "chain":
        syms = rng.sample(["○", "△", "□", "☆", "◇", "▽", "◎"], 3)
        s1, s2, s3 = syms
        kind = rng.choice(["A", "B", "C", "D"])
        if kind == "A":
            z = rng.randint(2, 12)
            y = rng.randint(2, 20)
            b = z * y
            a = rng.randint(2, 9)
            x = a * y
            eqs = [f"{s1}/{a}={s2}", f"{s3}*{s2}={b}", f"{s3}={z}"]
            body = f"z = {z}\ny = sp.Rational({b}, z)\nx = {a}*y\nans = x\n"
        elif kind == "B":
            z = rng.randint(2, 12)
            y = z + rng.randint(2, 15)
            k = y - z
            a = rng.choice([d for d in range(2, 10) if y % d == 0] or [1])
            x = y // a
            eqs = [f"{s1}*{a}={s2}", f"{s2}-{s3}={k}", f"{s3}={z}"]
            body = f"z = {z}\ny = z + {k}\nx = sp.Rational(y, {a})\nans = x\n"
        elif kind == "C":
            z = rng.randint(2, 12)
            k = rng.randint(2, 9)
            y = z * k
            a = rng.randint(2, 20)
            x = y + a
            eqs = [f"{s1}-{s2}={a}", f"{s2}/{s3}={k}", f"{s3}={z}"]
            body = f"z = {z}\ny = z*{k}\nx = y + {a}\nans = x\n"
        else:
            z = rng.randint(2, 10)
            a = rng.randint(2, 8)
            y = z * a
            x = rng.randint(2, 15)
            b = x * y
            eqs = [f"{s1}*{s2}={b}", f"{s2}/{s3}={a}", f"{s3}={z}"]
            body = f"z = {z}\ny = z*{a}\nx = sp.Rational({b}, y)\nans = x\n"
        rng.shuffle(eqs)
        eq1, eq2, eq3 = eqs
        train = [
            "如果{eq1}，{eq2}，{eq3}，那么{s1}=多少．",
            "已知{eq1}，{eq2}，{eq3}，求{s1}的值。",
            "若{eq1}，{eq2}，{eq3}，则{s1}等于多少？",
            "{eq1}，{eq2}，{eq3}，那么{s1}=多少？",
            "规定{eq1}，{eq2}，{eq3}，求{s1}。",
            "已知{eq1}，{eq2}，{eq3}，那么{s1}是多少？",
            "如果{eq1}，且{eq2}，{eq3}，那么{s1}等于多少．",
        ]
        held = [
            "有等式{eq1}、{eq2}和{eq3}，求{s1}的值。",
            "若{eq1}且{eq2}，并且{eq3}，那么{s1}是多少？",
            "根据{eq1}，{eq2}，{eq3}，算出{s1}。",
            "已知{eq1}，{eq2}，{eq3}，请计算{s1}。",
        ]
        q = _pick(rng, heldout, train, held).format(eq1=eq1, eq2=eq2, eq3=eq3, s1=s1)
        ans = Fraction(x)
    elif sub == "twoeq":
        syms = rng.sample(["○", "△", "□", "☆", "◇"], 2)
        s1, s2 = syms
        a = rng.randint(2, 15)
        c = rng.randint(2, 20)
        y = a * c
        x = rng.randint(2, 20)
        b = x * y
        ask_s2 = rng.random() < 0.5
        if not ask_s2:
            q = rng.choice([
                "已知{s1}*{s2}={b}，{s2}/{a}={c}，那么，{s1}=多少．",
                "已知{s1}*{s2}={b}，{s2}/{a}={c}，求{s1}的值。",
                "若{s1}*{s2}={b}，{s2}/{a}={c}，则{s1}等于多少？",
            ]).format(s1=s1, s2=s2, a=a, b=b, c=c)
            ans = Fraction(x)
            body = f"y = {a}*{c}\nx = sp.Rational({b}, y)\nans = x\n"
        else:
            q = rng.choice([
                "已知{s1}*{s2}={b}，{s2}/{a}={c}，那么，{s2}=多少．",
                "已知{s1}*{s2}={b}，{s2}/{a}={c}，求{s2}的值。",
                "若{s1}*{s2}={b}，{s2}/{a}={c}，则{s2}等于多少？",
            ]).format(s1=s1, s2=s2, a=a, b=b, c=c)
            ans = Fraction(y)
            body = f"y = {a}*{c}\nans = y\n"
    else:
        op = rng.choice(["poly2", "mul_add_sub", "3a_minus_half", "3a_4b", "avg_nested",
                         "prod2", "diff_sq", "sq_plus_2b", "ab_plus_b", "a2_b2"])
        if op == "poly2":
            p = rng.choice([2, 3])
            x = rng.randint(2, 15)
            y = rng.randint(2, 15)
            sym = rng.choice(["△", "※", "#"])
            form = f"{p}ab-b²" if p != 1 else "ab-b²"
            q = rng.choice([
                "如果定义a{sym}b={form}，那么{x}{sym}{y}=多少",
                "规定a{sym}b={form}，那么{x}{sym}{y}=多少．",
                "定义运算{sym}为：a{sym}b={form}，求{x}{sym}{y}的值。",
                "已知a{sym}b={form}，计算{x}{sym}{y}。",
            ]).format(sym=sym, form=form, x=x, y=y)
            body = f"a = {x}\nb = {y}\nans = {p}*a*b - b**2\n"
            ans = Fraction(p * x * y - y * y)
        elif op == "mul_add_sub":
            sym = rng.choice(["※", "△", "#"])
            x = rng.randint(2, 20)
            y = rng.randint(2, 20)
            q = rng.choice([
                "规定A{sym}B=A*B+A-B，那么{x}{sym}{y}=多少．",
                "定义运算{sym}：a{sym}b=a*b+a-b，求{x}{sym}{y}。",
                "规定a{sym}b=a*b+a-b，计算{x}{sym}{y}。",
                "已知A{sym}B=A*B+A-B，求{x}{sym}{y}的值。",
            ]).format(sym=sym, x=x, y=y)
            body = f"a = {x}\nb = {y}\nans = a*b + a - b\n"
            ans = Fraction(x * y + x - y)
        elif op == "3a_minus_half":
            sym = rng.choice(["※", "△", "#"])
            x = rng.randint(4, 20)
            y = rng.randint(2, 20)
            q = rng.choice([
                "a{sym}b表示a*3-b/2，那么{x}{sym}{y}应等于多少．",
                "规定a{sym}b=a*3-b/2，求{x}{sym}{y}的值。",
                "定义a{sym}b=a*3-b/2，计算{x}{sym}{y}。",
            ]).format(sym=sym, x=x, y=y)
            body = f"a = {x}\nb = {y}\nans = 3*a - sp.Rational(b, 2)\n"
            ans = Fraction(3 * x) - Fraction(y, 2)
        elif op == "3a_4b":
            sym = rng.choice(["△", "※"])
            x = rng.randint(3, 15)
            y = rng.randint(3, 15)
            z = rng.randint(3, 15)
            nested = rng.random() < 0.5
            if nested:
                q = rng.choice([
                    "设a，b表示两个不同的数，规定：a{sym}b=3a+4b，则({x}{sym}{y}){sym}{z}是多少．",
                    "规定a{sym}b=3a+4b，那么({x}{sym}{y}){sym}{z}=多少？",
                    "定义a{sym}b=3a+4b，求({x}{sym}{y}){sym}{z}的值。",
                ]).format(sym=sym, x=x, y=y, z=z)
                body = f"a = {x}\nb = {y}\nc = {z}\nt = 3*a + 4*b\nans = 3*t + 4*c\n"
                ans = Fraction(3 * (3 * x + 4 * y) + 4 * z)
            else:
                q = rng.choice([
                    "规定a{sym}b=3a+4b，那么{x}{sym}{y}=多少．",
                    "定义a{sym}b=3a+4b，求{x}{sym}{y}的值。",
                    "已知a{sym}b=3a+4b，计算{x}{sym}{y}。",
                ]).format(sym=sym, x=x, y=y)
                body = f"a = {x}\nb = {y}\nans = 3*a + 4*b\n"
                ans = Fraction(3 * x + 4 * y)
        elif op == "avg_nested":
            sym = rng.choice(["※", "△"])
            x = rng.randint(3, 15)
            y = rng.randint(2, 14)
            z = rng.randint(2, 14)
            q = rng.choice([
                "如果a{sym}b表示((a+b)/2)，那么{x}{sym}({y}{sym}{z})=多少．",
                "规定a{sym}b=(a+b)/2，求{x}{sym}({y}{sym}{z})的值。",
                "定义a{sym}b=(a+b)/2，计算{x}{sym}({y}{sym}{z})。",
            ]).format(sym=sym, x=x, y=y, z=z)
            body = (f"a = {x}\nb = {y}\nc = {z}\nt = sp.Rational(b + c, 2)\n"
                    "ans = sp.Rational(a + t, 2)\n")
            ans = (Fraction(x) + Fraction(y + z, 2)) / 2
        elif op == "prod2":
            sym = rng.choice(["△", "※"])
            x = rng.randint(1, 12)
            y = rng.randint(1, 12)
            q = rng.choice([
                "规定a{sym}b=(3a+2b)(a+2b)，那么{x}{sym}{y}=多少．",
                "定义a{sym}b=(3a+2b)(a+2b)，求{x}{sym}{y}的值。",
                "已知a{sym}b=(3a+2b)(a+2b)，计算{x}{sym}{y}。",
            ]).format(sym=sym, x=x, y=y)
            body = f"a = {x}\nb = {y}\nans = (3*a + 2*b)*(a + 2*b)\n"
            ans = Fraction((3 * x + 2 * y) * (x + 2 * y))
        elif op == "diff_sq":
            sym = rng.choice(["*", "△", "※"])
            x = rng.randint(10, 80)
            y = rng.randint(2, 20)
            q = rng.choice([
                "假设a、b表示任意整数，规定\"{sym}\"的运算如下：a{sym}b=(a+b)*(a-b)则{x}{sym}{y}=多少．",
                "规定a{sym}b=(a+b)*(a-b)，那么{x}{sym}{y}=多少？",
                "定义a{sym}b=(a+b)*(a-b)，求{x}{sym}{y}的值。",
            ]).format(sym=sym, x=x, y=y)
            body = f"a = {x}\nb = {y}\nans = (a + b)*(a - b)\n"
            ans = Fraction((x + y) * (x - y))
        elif op == "sq_plus_2b":
            sym = rng.choice(["※", "△"])
            x = rng.randint(2, 12)
            y = rng.randint(2, 10)
            z = rng.randint(2, 10)
            q = rng.choice([
                "设定a{sym}b=a**2+2b，那{x}{sym}({y}{sym}{z})=多少．",
                "规定a{sym}b=a**2+2b，求{x}{sym}({y}{sym}{z})的值。",
                "定义a{sym}b=a**2+2b，计算{x}{sym}({y}{sym}{z})。",
            ]).format(sym=sym, x=x, y=y, z=z)
            body = f"a = {x}\nb = {y}\nc = {z}\nt = b**2 + 2*c\nans = a**2 + 2*t\n"
            ans = Fraction(x ** 2 + 2 * (y ** 2 + 2 * z))
        elif op == "ab_plus_b":
            sym = rng.choice(["※", "△"])
            x = rng.randint(3, 20)
            y = rng.randint(3, 20)
            q = rng.choice([
                "规定a{sym}b=a*b+b，那么{x}{sym}{y}=多少．",
                "定义a{sym}b=a*b+b，求{x}{sym}{y}的值。",
                "已知a{sym}b=a*b+b，计算{x}{sym}{y}。",
            ]).format(sym=sym, x=x, y=y)
            body = f"a = {x}\nb = {y}\nans = a*b + b\n"
            ans = Fraction(x * y + y)
        else:
            sym = rng.choice(["△", "※"])
            x = rng.randint(2, 20)
            y = rng.randint(2, 20)
            q = rng.choice([
                "规定a{sym}b=a²+b²，那么{x}{sym}{y}=多少．",
                "定义a{sym}b=a²+b²，求{x}{sym}{y}的值。",
                "已知a{sym}b=a²+b²，计算{x}{sym}{y}。",
            ]).format(sym=sym, x=x, y=y)
            body = f"a = {x}\nb = {y}\nans = a**2 + b**2\n"
            ans = Fraction(x * x + y * y)

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "func_symbol"


# ---------------- Functions: fill-in-the-blank equations ----------------

def gen_func_blank(rng, heldout):
    sub = rng.choice(["div", "lin", "lin_frac", "quad", "shape"])
    LAST_SUB["func_blank"] = sub
    sym = rng.choice(["○", "△", "□", "☆"])

    if sub == "div":
        x = rng.randint(1, 20)
        b = rng.randint(1, 15)
        c = rng.randint(2, 9)
        a = c * (x + b)
        ans = Fraction(x)
        train = [
            "要使{a}/({sym}+{b})={c}成立，{sym}里应该填多少．",
            "要使{a}÷({sym}+{b})={c}成立，{sym}里应该填多少？",
            "已知{a}/({sym}+{b})={c}，那么{sym}=多少？",
            "如果{a}/({sym}+{b})={c}，求{sym}的值。",
            "若{a}除以({sym}+{b})的商是{c}，{sym}里应该填多少？",
        ]
        held = [
            "若等式{a}/({sym}+{b})={c}成立，求{sym}。",
            "已知{a}/({sym}+{b})={c}，请计算{sym}的值。",
            "求使{a}/({sym}+{b})={c}成立的{sym}。",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, b=b, c=c, sym=sym)
        body = (f"x = sp.Symbol('x')\n"
                f"ans = sp.solve(sp.Eq({a}/(x + {b}), {c}), x)[0]\n")
    elif sub == "lin":
        x = rng.randint(1, 25)
        p = rng.randint(2, 12)
        b = rng.randint(1, 20)
        c = p * (x + b)
        kind = rng.choice(["paren", "plain"])
        ans = Fraction(x)
        if kind == "paren":
            train = [
                "要使{p}×({sym}+{b})={c}成立，{sym}里应该填多少．",
                "如果{p}*({sym}+{b})={c}，那么{sym}=多少？",
                "已知{p}×({sym}+{b})={c}，求{sym}的值。",
                "若{p}({sym}+{b})={c}，{sym}里应填多少？",
            ]
            held = [
                "若等式{p}×({sym}+{b})={c}成立，求{sym}。",
                "求使{p}×({sym}+{b})={c}成立的{sym}。",
            ]
            q = _pick(rng, heldout, train, held).format(p=p, b=b, c=c, sym=sym)
            body = (f"x = sp.Symbol('x')\n"
                    f"ans = sp.solve(sp.Eq({p}*(x + {b}), {c}), x)[0]\n")
        else:
            c2 = p * x + b
            train = [
                "要使{p}{sym}+{b}={c2}成立，{sym}里应该填多少．",
                "如果{p}{sym}+{b}={c2}，那么{sym}=多少？",
                "已知方程{p}x+{b}={c2}，求x。",
                "若{p}x+{b}={c2}，x等于多少？",
            ]
            held = [
                "若等式{p}{sym}+{b}={c2}成立，求{sym}。",
                "求使{p}{sym}+{b}={c2}成立的{sym}。",
            ]
            q = _pick(rng, heldout, train, held).format(p=p, b=b, c2=c2, sym=sym)
            body = (f"x = sp.Symbol('x')\n"
                    f"ans = sp.solve(sp.Eq({p}*x + {b}, {c2}), x)[0]\n")
    elif sub == "lin_frac":
        qd = rng.choice([2, 3, 4, 5, 6])
        pn = rng.randint(1, qd - 1)
        y = qd * rng.randint(1, 8)
        b = rng.randint(2, 20)
        c = y - b - Fraction(pn, qd) * y
        ans = Fraction(y)
        train = [
            "{sym}-{b}-({pn}/{qd}){sym}={cs}．",
            "解方程：{sym}-{b}-({pn}/{qd}){sym}={cs}．",
            "已知{sym}-{b}-({pn}/{qd}){sym}={cs}，求{sym}。",
            "要使{sym}-{b}-({pn}/{qd}){sym}={cs}成立，{sym}等于多少？",
        ]
        held = [
            "若等式{sym}-{b}-({pn}/{qd}){sym}={cs}成立，求{sym}。",
            "求满足{sym}-{b}-({pn}/{qd}){sym}={cs}的{sym}。",
        ]
        q = _pick(rng, heldout, train, held).format(
            sym=sym, b=b, pn=pn, qd=qd, cs=num_str(c))
        body = (f"y = sp.Symbol('y')\n"
                f"ans = sp.solve(sp.Eq(y - {b} - sp.Rational({pn}, {qd})*y, "
                f"{num_lit(c)}), y)[0]\n")
    elif sub == "quad":
        r1 = -rng.randint(1, 9)
        r2 = rng.randint(1, 12)
        bcoef = -(r1 + r2)
        ccoef = r1 * r2
        bstr = (f"+{bcoef}" if bcoef > 0 else f"-{abs(bcoef)}")
        cstr = (f"+{ccoef}" if ccoef > 0 else f"-{abs(ccoef)}")
        ans = Fraction(r2)
        train = [
            "要使x²{bstr}x{cstr}=0成立，x的正数根是多少？",
            "已知方程x²{bstr}x{cstr}=0，求它的正数根。",
            "若x²{bstr}x{cstr}=0，x的正根是多少？",
            "方程x²{bstr}x{cstr}=0的正数解是多少？",
        ]
        held = [
            "若等式x²{bstr}x{cstr}=0成立，其正数根为多少？",
            "求方程x²{bstr}x{cstr}=0的正数根。",
            "已知x²{bstr}x{cstr}=0，x的正数解是多少？",
        ]
        q = _pick(rng, heldout, train, held).format(bstr=bstr, cstr=cstr)
        body = (f"x = sp.Symbol('x')\n"
                f"r = sp.solve(sp.Eq(x**2 {bstr}*x {cstr}, 0), x)\n"
                "ans = max(r)\n")
    else:
        x = rng.randint(2, 20)
        c = 2 * x
        kind = rng.choice(["add", "mul"])
        ans = Fraction(x)
        if kind == "add":
            train = [
                "{sym}+{sym}={c}，{sym}=多少．",
                "已知{sym}+{sym}={c}，求{sym}的值。",
                "若{sym}+{sym}={c}，那么{sym}等于多少？",
            ]
            held = [
                "若等式{sym}+{sym}={c}成立，求{sym}。",
                "求使{sym}+{sym}={c}成立的{sym}。",
            ]
            q = _pick(rng, heldout, train, held).format(sym=sym, c=c)
            body = f"ans = sp.Rational({c}, 2)\n"
        else:
            p = rng.randint(2, 9)
            b = rng.randint(2, 20)
            c2 = p * x + b
            train = [
                "{sym}×{p}+{b}={c2}，{sym}=多少．",
                "已知{p}{sym}+{b}={c2}，求{sym}的值。",
                "若{p}×{sym}+{b}={c2}，那么{sym}等于多少？",
            ]
            held = [
                "若等式{p}×{sym}+{b}={c2}成立，求{sym}。",
                "求使{p}{sym}+{b}={c2}成立的{sym}。",
            ]
            q = _pick(rng, heldout, train, held).format(sym=sym, p=p, b=b, c2=c2)
            body = f"ans = sp.Rational({c2} - {b}, {p})\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "func_blank"


# ---------------- Functions: piecewise / tiered pricing ----------------

def gen_func_piecewise(rng, heldout):
    sub = rng.choice(["taxi2", "taxi2_inv", "taxi3", "taxi3_inv", "water", "water_inv",
                      "elec", "elec_inv", "tax", "tax_after", "park", "park_inv",
                      "phone", "two_city"])
    LAST_SUB["func_piecewise"] = sub

    if sub == "taxi2":
        f = rng.choice([5, 6, 7, 8, 10])
        d0 = rng.choice([2, 3])
        p = rng.choice([Fraction(12, 10), Fraction(14, 10), Fraction(15, 10), Fraction(16, 10),
                        Fraction(18, 10), Fraction(2, 1), Fraction(24, 10)])
        d = rng.randint(d0 + 1, d0 + 20)
        ans = Fraction(f) + (d - d0) * p
        train = [
            "某市出租车起步价是{f}元（{d0}千米以内），超过{d0}千米的部分每千米按{ps}元计价，小明乘车行了{d}千米，应付车费多少元？",
            "出租车的收费标准是：起步价{f}元（{d0}千米以内，含{d0}千米），超过{d0}千米后每增加1千米收费{ps}元．小明乘出租车行了{d}千米，需付费多少元．",
            "某地出租车起步价为{f}元（{d0}千米以内），超过{d0}千米每千米收费{ps}元，李老师乘车{d}千米，应付车费多少元？",
            "出租车起步价{f}元，{d0}千米后每千米{ps}元，王阿姨乘车行驶{d}千米，应付多少元？",
            "某市出租车收费标准：{d0}千米以内{f}元，超过{d0}千米每千米{ps}元．小华乘车{d}千米，应付车费多少元？",
            "我市出租车在{d0}千米以内收{f}元，超过{d0}千米，每千米加收{ps}元，李师傅乘车{d}千米，要花多少钱？",
        ]
        held = [
            "某市出租车{d0}千米内收费{f}元，超出部分每千米{ps}元，乘车{d}千米应付多少元？",
            "若出租车起步价{f}元含{d0}千米，之后每千米{ps}元，行驶{d}千米的费用是多少元？",
            "出租车计费：前{d0}千米{f}元，其后每千米{ps}元，行驶{d}千米应付车费多少元？",
            "某地打车{d0}千米以内{f}元，超出每千米{ps}元，行程{d}千米需付多少钱？",
        ]
        q = _pick(rng, heldout, train, held).format(
            f=f, d0=d0, ps=num_str(p), d=d)
        body = (f"base = {f}\nd0 = {d0}\np = {num_lit(p)}\nd = {d}\n"
                "ans = base + max(0, d - d0)*p\n")
    elif sub == "taxi2_inv":
        f = rng.choice([5, 6, 7, 8, 10])
        d0 = rng.choice([2, 3])
        p = rng.choice([Fraction(12, 10), Fraction(14, 10), Fraction(15, 10), Fraction(16, 10),
                        Fraction(18, 10), Fraction(2, 1), Fraction(24, 10)])
        d = rng.randint(d0 + 1, d0 + 15)
        F = Fraction(f) + (d - d0) * p
        ans = Fraction(d)
        train = [
            "某市出租车起步价是{f}元（{d0}千米以内），超过{d0}千米的部分每千米按{ps}元计价，小明乘车共付车费{Fs}元，他乘车行了多少千米？",
            "出租车起步价{f}元（{d0}千米以内），超过部分每千米{ps}元．某人付车费{Fs}元，他乘车行了多少千米？",
            "某地出租车{d0}千米以内{f}元，超过{d0}千米每千米{ps}元，张叔叔付车费{Fs}元，行驶了多少千米？",
            "出租车的收费标准是：{d0}千米以内{f}元，超过{d0}千米每千米{ps}元．乘车付了{Fs}元，行了多少千米？",
        ]
        held = [
            "某市出租车{d0}千米内{f}元，超出每千米{ps}元，付车费{Fs}元，行程多少千米？",
            "若出租车起步价{f}元含{d0}千米，之后每千米{ps}元，车费{Fs}元对应多少千米？",
            "出租车前{d0}千米{f}元，其后每千米{ps}元，付费{Fs}元行驶了多少千米？",
        ]
        q = _pick(rng, heldout, train, held).format(
            f=f, d0=d0, ps=num_str(p), Fs=num_str(F))
        body = (f"base = {f}\nd0 = {d0}\np = {num_lit(p)}\nF = {num_lit(F)}\n"
                "ans = (F - base)/p + d0\n")
    elif sub == "taxi3":
        f = rng.choice([5, 6, 7, 8, 10])
        d1 = rng.choice([2, 3])
        d2 = d1 + rng.choice([2, 3, 4, 5])
        p1 = rng.choice([Fraction(12, 10), Fraction(14, 10), Fraction(15, 10), Fraction(16, 10), Fraction(18, 10)])
        p2 = rng.choice([Fraction(2, 1), Fraction(24, 10), Fraction(25, 10), Fraction(3, 1)])
        if p2 <= p1:
            p2 = p1 + Fraction(1, 2)
        d = rng.randint(d2 + 1, d2 + 15)
        ans = Fraction(f) + (d2 - d1) * p1 + (d - d2) * p2
        train = [
            "某市出租车起步价是{f}元，超过{d1}千米而在{d2}千米以内每千米按{p1s}元计价，{d2}千米以上部分每千米按{p2s}元计价，旅客乘车行驶{d}千米，应付车费多少元？",
            "出租车收费标准：{d1}千米以内{f}元，{d1}至{d2}千米每千米{p1s}元，{d2}千米以后每千米{p2s}元．小林乘车{d}千米，应付多少钱？",
            "某市出租车起步价{f}元（{d1}千米以内），{d1}到{d2}千米每千米{p1s}元，{d2}千米以上每千米{p2s}元，行驶{d}千米应付车费多少元？",
            "出租车的收费方式是：前{d1}千米{f}元，{d1}至{d2}千米每千米{p1s}元，超过{d2}千米的部分每千米{p2s}元．某人乘车{d}千米，车费是多少元？",
        ]
        held = [
            "某市出租车{d1}千米内{f}元，{d1}至{d2}千米每千米{p1s}元，超过{d2}千米每千米{p2s}元，乘车{d}千米应付多少元？",
            "若出租车收费分三段：{d1}千米内{f}元，{d1}至{d2}千米每千米{p1s}元，{d2}千米以上每千米{p2s}元，行驶{d}千米费用是多少？",
            "出租车计费：前{d1}千米{f}元，{d1}至{d2}千米每千米{p1s}元，之后每千米{p2s}元，行程{d}千米需付多少元？",
        ]
        q = _pick(rng, heldout, train, held).format(
            f=f, d1=d1, d2=d2, p1s=num_str(p1), p2s=num_str(p2), d=d)
        body = (f"base = {f}\nd1 = {d1}\nd2 = {d2}\np1 = {num_lit(p1)}\np2 = {num_lit(p2)}\n"
                f"d = {d}\n"
                "ans = base + min(max(d - d1, 0), d2 - d1)*p1 + max(d - d2, 0)*p2\n")
    elif sub == "taxi3_inv":
        f = rng.choice([5, 6, 7, 8, 10])
        d1 = rng.choice([2, 3])
        d2 = d1 + rng.choice([2, 3, 4])
        p1 = rng.choice([Fraction(12, 10), Fraction(14, 10), Fraction(15, 10), Fraction(16, 10)])
        p2 = rng.choice([Fraction(2, 1), Fraction(24, 10), Fraction(25, 10), Fraction(3, 1)])
        if p2 <= p1:
            p2 = p1 + Fraction(1, 2)
        d = rng.randint(d2 + 1, d2 + 12)
        F = Fraction(f) + (d2 - d1) * p1 + (d - d2) * p2
        ans = Fraction(d)
        train = [
            "某市出租车起步价{f}元（{d1}千米以内），{d1}至{d2}千米每千米{p1s}元，{d2}千米以上每千米{p2s}元．某人付车费{Fs}元，行驶了多少千米？",
            "出租车收费：{d1}千米内{f}元，{d1}至{d2}千米每千米{p1s}元，{d2}千米以后每千米{p2s}元．乘客付了{Fs}元，他乘车多少千米？",
            "某市出租车收费标准为：{d1}千米以内{f}元，{d1}到{d2}千米每千米{p1s}元，{d2}千米以上每千米{p2s}元．付车费{Fs}元可乘多少千米？",
        ]
        held = [
            "某市出租车{d1}千米内{f}元，{d1}至{d2}千米每千米{p1s}元，超过{d2}千米每千米{p2s}元，车费{Fs}元对应多少千米？",
            "若出租车三段计费（{d1}千米内{f}元，{d1}至{d2}千米每千米{p1s}元，之后每千米{p2s}元），付{Fs}元行驶多少千米？",
        ]
        q = _pick(rng, heldout, train, held).format(
            f=f, d1=d1, d2=d2, p1s=num_str(p1), p2s=num_str(p2), Fs=num_str(F))
        body = (f"base = {f}\nd1 = {d1}\nd2 = {d2}\np1 = {num_lit(p1)}\np2 = {num_lit(p2)}\n"
                f"F = {num_lit(F)}\n"
                "ans = d2 + (F - base - (d2 - d1)*p1)/p2\n")
    elif sub in ("water", "elec"):
        t = rng.choice([10, 12, 15, 20, 25, 30, 50, 100])
        p1 = rng.choice([Fraction(12, 10), Fraction(15, 10), Fraction(18, 10), Fraction(2, 1),
                         Fraction(21, 10), Fraction(43, 100), Fraction(48, 100)])
        p2 = rng.choice([Fraction(3, 1), Fraction(25, 10), Fraction(5, 1), Fraction(57, 100),
                         Fraction(6, 1), Fraction(2, 1)])
        if p2 <= p1:
            p2 = p1 + 1
        u = rng.randint(t + 1, t + 30)
        ans = Fraction(t) * p1 + (u - t) * p2
        if sub == "water":
            train = [
                "为鼓励居民节约用水，自来水公司规定：每户每月用水{t}吨以内（含{t}吨）按每吨{p1s}元收费，超过{t}吨的部分按每吨{p2s}元收费．某户本月用水{u}吨，应交水费多少元？",
                "某市自来水收费规定：每户每月用水{t}吨以内按每吨{p1s}元收费，超过{t}吨的部分按每吨{p2s}元收费．小明家本月用水{u}吨，应交水费多少元？",
                "自来水公司规定：每户每月用水不超过{t}吨时，按每吨{p1s}元收费，超过{t}吨的部分按每吨{p2s}元收费．王月家一个月共用水{u}吨，应交水费多少元？",
                "某市水费标准：每月用水{t}吨以内每吨{p1s}元，超出部分每吨{p2s}元．小华家用水{u}吨，应付水费多少元？",
            ]
            held = [
                "某市水费按月分段计费：{t}吨以内每吨{p1s}元，超出{t}吨每吨{p2s}元，用水{u}吨应付多少元？",
                "若自来水公司规定{t}吨以内每吨{p1s}元、超出部分每吨{p2s}元，某户用水{u}吨，水费是多少元？",
                "某户月用水{u}吨，前{t}吨每吨{p1s}元，超出部分每吨{p2s}元，应交水费多少元？",
            ]
        else:
            train = [
                "为节约能源，某单位按以下规定收取每月电费：用电不超过{t}度，按每度{p1s}元收费，如果超过{t}度，超过的部分按每度{p2s}元收费，若某用户五月份共用电{u}度，应交电费多少元？",
                "某市居民用电收费规定：每月用电{t}度以内每度{p1s}元，超过{t}度的部分每度{p2s}元．小明家本月用电{u}度，应交电费多少元？",
                "为鼓励节约用电，供电局规定：每户每月用电不超过{t}度按每度{p1s}元收费，超过{t}度的部分按每度{p2s}元收费．小刚家本月用电{u}度，应付电费多少元？",
            ]
            held = [
                "某市电费按月分段计费：{t}度以内每度{p1s}元，超出{t}度每度{p2s}元，用电{u}度应付多少元？",
                "若供电局规定{t}度以内每度{p1s}元、超出部分每度{p2s}元，某户用电{u}度，电费是多少元？",
                "某户本月用电{u}度，前{t}度每度{p1s}元，超出部分每度{p2s}元，应交电费多少元？",
            ]
        q = _pick(rng, heldout, train, held).format(
            t=t, p1s=num_str(p1), p2s=num_str(p2), u=u)
        body = (f"t = {t}\np1 = {num_lit(p1)}\np2 = {num_lit(p2)}\nu = {u}\n"
                "ans = min(u, t)*p1 + max(0, u - t)*p2\n")
    elif sub in ("water_inv", "elec_inv"):
        t = rng.choice([10, 12, 15, 20, 25, 30])
        p1 = rng.choice([Fraction(12, 10), Fraction(15, 10), Fraction(18, 10), Fraction(2, 1), Fraction(21, 10)])
        p2 = rng.choice([Fraction(3, 1), Fraction(25, 10), Fraction(5, 1), Fraction(6, 1)])
        if p2 <= p1:
            p2 = p1 + 1
        u = rng.randint(t + 1, t + 20)
        B = Fraction(t) * p1 + (u - t) * p2
        ans = Fraction(u)
        if sub == "water_inv":
            train = [
                "为鼓励居民节约用水，自来水公司规定：每户每月用水{t}吨以内（含{t}吨）按每吨{p1s}元收费，超过{t}吨的部分按每吨{p2s}元收费．某户上月共交水费{Bs}元，用水多少吨？",
                "某市自来水收费：每户每月用水{t}吨以内按每吨{p1s}元收费，超过{t}吨的部分按每吨{p2s}元收费．小文家上月交水费{Bs}元，用水多少吨？",
                "自来水公司规定：每户每月用水不超过{t}吨按每吨{p1s}元收费，超过部分按每吨{p2s}元收费．方华家上月交了{Bs}元水费，用水多少吨？",
            ]
            held = [
                "某市水费分段计费：{t}吨以内每吨{p1s}元，超出部分每吨{p2s}元，某户交水费{Bs}元，用水多少吨？",
                "若{t}吨以内每吨{p1s}元、超出每吨{p2s}元，某户水费{Bs}元，用水量是多少吨？",
            ]
        else:
            train = [
                "为节约用电，供电局规定：每户每月用电不超过{t}度按每度{p1s}元收费，超过{t}度的部分按每度{p2s}元收费．小明家上月交电费{Bs}元，用电多少度？",
                "某市电费收费规定：每月用电{t}度以内每度{p1s}元，超过{t}度的部分每度{p2s}元．某户上月交电费{Bs}元，用电多少度？",
            ]
            held = [
                "某市电费分段计费：{t}度以内每度{p1s}元，超出部分每度{p2s}元，某户交电费{Bs}元，用电多少度？",
                "若{t}度以内每度{p1s}元、超出每度{p2s}元，某户电费{Bs}元，用电量是多少度？",
            ]
        q = _pick(rng, heldout, train, held).format(
            t=t, p1s=num_str(p1), p2s=num_str(p2), Bs=num_str(B))
        body = (f"t = {t}\np1 = {num_lit(p1)}\np2 = {num_lit(p2)}\nB = {num_lit(B)}\n"
                "ans = t + (B - t*p1)/p2\n")
    elif sub in ("tax", "tax_after"):
        T = rng.choice([1600, 2000, 3000, 3500, 5000])
        I = T + rng.randint(2, 30) * 100
        r = rng.choice([3, 5, 10, 20])
        tax = (I - T) * Fraction(r, 100)
        ans = tax if sub == "tax" else I - tax
        if sub == "tax":
            train = [
                "按税法规定，月工资超过{T}元的部分要按{r}%缴纳个人所得税．李老师月工资{I}元，他应缴纳个人所得税多少元？",
                "某地规定：月收入超过{T}元的部分按{r}%征收个人所得税．王老师月收入{I}元，应缴税多少元？",
                "国家规定个人月收入超过{T}元的部分按{r}%缴税，张阿姨本月收入{I}元，应缴纳多少元税款？",
            ]
            held = [
                "若月收入超出{T}元部分按{r}%纳税，某人月收入{I}元，应纳税多少元？",
                "某月工资{I}元，超过{T}元的部分按{r}%计税，应缴税款是多少元？",
            ]
            q = _pick(rng, heldout, train, held).format(T=T, I=I, r=r)
            body = f"ans = ({I} - {T})*sp.Rational({r}, 100)\n"
        else:
            train = [
                "按税法规定，月工资超过{T}元的部分要按{r}%缴纳个人所得税．李老师月工资{I}元，他实际可领多少元？",
                "某地规定：月收入超过{T}元的部分按{r}%征收个人所得税．王老师月收入{I}元，税后实际收入是多少元？",
                "国家规定个人月收入超过{T}元的部分按{r}%缴税，张叔叔本月工资{I}元，纳税后实得多少元？",
                "某人月工资{I}元，超过{T}元的部分按{r}%缴纳个人所得税，实际拿到多少元？",
            ]
            held = [
                "若月收入超出{T}元部分按{r}%纳税，某人月收入{I}元，税后收入是多少元？",
                "某月工资{I}元，超过{T}元部分按{r}%计税，实得工资是多少元？",
            ]
            q = _pick(rng, heldout, train, held).format(T=T, I=I, r=r)
            body = f"ans = {I} - ({I} - {T})*sp.Rational({r}, 100)\n"
    elif sub == "park":
        f = rng.choice([4, 5, 6, 8, 10])
        p = rng.choice([Fraction(2, 1), Fraction(25, 10), Fraction(3, 1), Fraction(35, 10), Fraction(4, 1)])
        h = rng.randint(3, 12)
        ans = Fraction(f) + (h - 2) * p
        train = [
            "某停车场规定2小时内收{f}元停车费，超过2小时的部分按每小时{p2s}元收取．刘阿姨停车{h}小时，应交停车费多少元？",
            "一个停车场规定：停车2小时以内收费{f}元，超过2小时每小时收费{p2s}元．小明停车{h}小时，应付停车费多少元？",
            "停车场收费标准：前2小时{f}元，超过2小时后每小时{p2s}元．张叔叔停车{h}小时，要交多少元？",
            "某停车场2小时内收费{f}元，超过2小时每小时{p2s}元，一辆车停了{h}小时，应交多少元？",
        ]
        held = [
            "某停车场2小时内{f}元，超出2小时每小时{p2s}元，停车{h}小时应付多少元？",
            "若停车场前2小时收费{f}元，之后每小时{p2s}元，停车{h}小时的费用是多少元？",
        ]
        q = _pick(rng, heldout, train, held).format(f=f, p2s=num_str(p), h=h)
        body = f"base = {f}\np = {num_lit(p)}\nh = {h}\nans = base + max(0, h - 2)*p\n"
    elif sub == "park_inv":
        f = rng.choice([4, 5, 6, 8, 10])
        p = rng.choice([Fraction(2, 1), Fraction(25, 10), Fraction(3, 1), Fraction(35, 10), Fraction(4, 1)])
        h = rng.randint(3, 10)
        F = Fraction(f) + (h - 2) * p
        ans = Fraction(h)
        train = [
            "一停车场规定2小时内收{f}元停车费，超过的部分按每小时{p2s}元收取．刘阿姨开车离开时交了{Fs}元的停车费，她在这个停车场停车多长时间？",
            "某停车场2小时内收费{f}元，超过2小时每小时收费{p2s}元．某人交了{Fs}元停车费，他停车多少小时？",
            "停车场规定：前2小时{f}元，超过2小时每小时{p2s}元．一辆车交费{Fs}元，停了几个小时？",
        ]
        held = [
            "某停车场2小时内{f}元，超出每小时{p2s}元，交费{Fs}元，停车多少小时？",
            "若停车场前2小时收费{f}元，之后每小时{p2s}元，付费{Fs}元对应停车多久？",
        ]
        q = _pick(rng, heldout, train, held).format(f=f, p2s=num_str(p), Fs=num_str(F))
        body = f"base = {f}\np = {num_lit(p)}\nF = {num_lit(F)}\nans = (F - base)/p + 2\n"
    elif sub == "phone":
        first = rng.choice([Fraction(4, 10), Fraction(3, 10), Fraction(5, 10)])
        per = rng.choice([Fraction(6, 100), Fraction(5, 100), Fraction(8, 100)])
        units = rng.randint(3, 20)
        sec = 60 + 6 * units
        ans = first + units * per
        train = [
            "长途电话的收费方式如下：接通电话后的第一分钟收费{f1s}元，之后的每6秒钟收费{pers}元．小明通话时间是{sec}秒，这次通话应付电话费多少元？",
            "某电话收费标准：第一分钟收费{f1s}元，之后每6秒收费{pers}元．某人通话{sec}秒，应付电话费多少元？",
            "长途电话第一分钟收费{f1s}元，以后每6秒收费{pers}元．通话{sec}秒需付多少元？",
        ]
        held = [
            "某长途电话第一分钟{f1s}元，之后每6秒{pers}元，通话{sec}秒费用是多少元？",
            "若电话接通首分钟收费{f1s}元，其后每6秒{pers}元，通话{sec}秒应付多少元？",
        ]
        q = _pick(rng, heldout, train, held).format(
            f1s=num_str(first), pers=num_str(per), sec=sec)
        body = (f"first = {num_lit(first)}\nper = {num_lit(per)}\ns = {sec}\n"
                "ans = first + sp.Rational(s - 60, 6)*per\n")
    else:
        f2 = rng.choice([5, 6, 7, 8])
        d0 = 3
        p1 = rng.choice([Fraction(12, 10), Fraction(14, 10), Fraction(16, 10), Fraction(2, 1)])
        delta = rng.choice([Fraction(2, 10), Fraction(4, 10), Fraction(5, 10)])
        p2 = p1 + delta
        if delta == Fraction(1, 2):
            k = rng.choice([2, 4, 6, 8, 10])
        elif delta == Fraction(1, 5):
            k = rng.choice([5, 10, 15])
        else:
            k = rng.choice([5, 10])
        f1 = int(f2 + k * delta)
        d = d0 + k
        ans = Fraction(d)
        train = [
            "A市出租车收费标准：起步价{f1}元，{d0}千米后每千米{p1s}元；B市为：起步价{f2}元，{d0}千米后每千米{p2s}元．在A、B两市乘出租车多少千米时价钱相等．",
            "甲市出租车起步价{f1}元，超过{d0}千米每千米{p1s}元；乙市起步价{f2}元，超过{d0}千米每千米{p2s}元．乘多少千米时两城车费相同？",
            "A市出租车：起步价{f1}元，{d0}千米后每千米{p1s}元；B市出租车：起步价{f2}元，{d0}千米后每千米{p2s}元．行驶多少千米时两市收费相等？",
        ]
        held = [
            "A市打车起步价{f1}元（{d0}千米后每千米{p1s}元），B市起步价{f2}元（{d0}千米后每千米{p2s}元），行驶多少千米时费用相同？",
            "两城出租车分别起步{f1}元、{f2}元（均含{d0}千米），超出后每千米分别{p1s}元、{p2s}元，行程多少千米时价格相等？",
        ]
        q = _pick(rng, heldout, train, held).format(
            f1=f1, f2=f2, d0=d0, p1s=num_str(p1), p2s=num_str(p2))
        body = (f"ans = {d0} + sp.Rational({f1} - {f2}, 1) / "
                f"(sp.Rational({p2.numerator}, {p2.denominator}) - "
                f"sp.Rational({p1.numerator}, {p1.denominator}))\n")

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "func_piecewise"


# ---------------- Functions: explicit function evaluation / proportion ----------------

def _lin_str(a, b):
    s = f"{a}x" if a != 1 else "x"
    if b > 0:
        s += f"+{b}"
    elif b < 0:
        s += f"-{abs(b)}"
    return s


def _quad_str(a, b, c):
    s = f"{a}x²" if a != 1 else "x²"
    if b > 0:
        s += (f"+{b}x" if b != 1 else "+x")
    elif b < 0:
        s += (f"-{abs(b)}x" if abs(b) != 1 else "-x")
    if c > 0:
        s += f"+{c}"
    elif c < 0:
        s += f"-{abs(c)}"
    return s


def gen_func_eval(rng, heldout):
    sub = rng.choice(["lin", "quad", "lin_inv", "direct", "inverse", "tile", "shift"])
    LAST_SUB["func_eval"] = sub

    if sub == "lin":
        a = rng.randint(2, 9)
        b = rng.randint(-15, 15)
        k = rng.randint(-10, 12)
        fs = _lin_str(a, b)
        ans = Fraction(a * k + b)
        train = [
            "已知函数f(x)={fs}，求f({k})的值。",
            "若f(x)={fs}，则f({k})=多少？",
            "已知f(x)={fs}，计算f({k})。",
            "函数f(x)={fs}，求f({k})。",
            "若函数f(x)={fs}，求f({k})的值。",
            "已知一次函数f(x)={fs}，求f({k})。",
        ]
        held = [
            "设f(x)={fs}，求f({k})。",
            "若f(x)={fs}，请计算f({k})的值。",
            "已知f(x)={fs}，则f({k})等于多少？",
        ]
        q = _pick(rng, heldout, train, held).format(fs=fs, k=k)
        body = f"x = {k}\nans = {a}*x + ({b})\n"
    elif sub == "quad":
        a = rng.randint(1, 5)
        b = rng.randint(-9, 9)
        c = rng.randint(-12, 12)
        k = rng.randint(-8, 8)
        fs = _quad_str(a, b, c)
        ans = Fraction(a * k * k + b * k + c)
        train = [
            "已知函数f(x)={fs}，求f({k})的值。",
            "若f(x)={fs}，则f({k})=多少？",
            "已知f(x)={fs}，计算f({k})。",
            "函数f(x)={fs}，求f({k})。",
            "已知二次函数f(x)={fs}，求f({k})。",
            "若函数f(x)={fs}，求f({k})的值。",
        ]
        held = [
            "设f(x)={fs}，求f({k})。",
            "若f(x)={fs}，请计算f({k})的值。",
            "已知f(x)={fs}，则f({k})等于多少？",
        ]
        q = _pick(rng, heldout, train, held).format(fs=fs, k=k)
        body = f"x = {k}\nans = {a}*x**2 + ({b})*x + ({c})\n"
    elif sub == "lin_inv":
        a = rng.randint(2, 9)
        b = rng.randint(-12, 12)
        k = rng.randint(-10, 15)
        v = a * k + b
        fs = _lin_str(a, b)
        ans = Fraction(k)
        train = [
            "已知f(x)={fs}，且f(x)={v}，求x。",
            "若f(x)={fs}，当f(x)={v}时，x是多少？",
            "已知函数f(x)={fs}，若f(x)={v}，求x的值。",
            "f(x)={fs}，当函数值为{v}时，x等于多少？",
        ]
        held = [
            "设f(x)={fs}，且f(x)={v}，求x。",
            "若f(x)={fs}，解方程f(x)={v}。",
            "已知f(x)={fs}，若f(x)={v}，则x为多少？",
        ]
        q = _pick(rng, heldout, train, held).format(fs=fs, v=v)
        body = f"x = sp.Symbol('x')\nans = sp.solve(sp.Eq({a}*x + ({b}), {v}), x)[0]\n"
    elif sub == "direct":
        x1 = rng.choice([2, 3, 4, 5, 6, 8, 10, 12])
        k = rng.choice([2, 3, 4, 5, 6, 8, 10])
        y1 = x1 * k
        x2 = rng.choice([2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 18])
        ans = Fraction(y1 * x2, x1)
        train = [
            "y与x成正比例，当x={x1}时y={y1}，当x={x2}时y是多少？",
            "已知y与x成正比例，x={x1}时y={y1}，求x={x2}时y的值。",
            "如果y与x成正比例，且x={x1}时y={y1}，那么x={x2}时y等于多少？",
            "已知y和x成正比例，当x={x1}，y={y1}，求当x={x2}时的y。",
        ]
        held = [
            "若y与x成正比例，且x={x1}对应y={y1}，则x={x2}时y为多少？",
            "正比例关系中x={x1}时y={y1}，求x={x2}时的y。",
            "已知y与x成正比例，x={x1}时y={y1}，求x={x2}对应的y值。",
        ]
        q = _pick(rng, heldout, train, held).format(x1=x1, y1=y1, x2=x2)
        body = f"ans = sp.Rational({y1}*{x2}, {x1})\n"
    elif sub == "inverse":
        x1 = rng.choice([2, 3, 4, 5, 6, 8, 10])
        k = rng.choice([2, 3, 4, 5, 6, 8, 10, 12])
        y1 = k * x1
        x2 = rng.choice([2, 3, 4, 5, 6, 8, 10, 12])
        ans = Fraction(x1 * y1, x2)
        train = [
            "y与x成反比例，当x={x1}时y={y1}，当x={x2}时y是多少？",
            "已知y与x成反比例，x={x1}时y={y1}，求x={x2}时y的值。",
            "如果y与x成反比例，且x={x1}时y={y1}，那么x={x2}时y等于多少？",
            "已知y和x成反比例，当x={x1}，y={y1}，求当x={x2}时的y。",
        ]
        held = [
            "若y与x成反比例，且x={x1}对应y={y1}，则x={x2}时y为多少？",
            "反比例关系中x={x1}时y={y1}，求x={x2}时的y。",
            "已知y与x成反比例，x={x1}时y={y1}，求x={x2}对应的y值。",
        ]
        q = _pick(rng, heldout, train, held).format(x1=x1, y1=y1, x2=x2)
        body = f"ans = sp.Rational({x1}*{y1}, {x2})\n"
    elif sub == "tile":
        s1 = rng.choice([12, 18, 24, 30, 36, 45, 54])
        n1 = rng.choice([240, 360, 480, 540, 600, 720, 900])
        s2 = rng.choice([16, 24, 32, 36, 40, 48, 60])
        ans = Fraction(n1 * s2, s1)
        train = [
            "用同样的方砖铺地，铺{s1}平方米需要{n1}块，如果铺{s2}平方米要用多少块？",
            "铺{s1}平方米地面需要{n1}块地砖，照这样计算，铺{s2}平方米需要多少块？",
            "用同样的地砖铺地，{s1}平方米用{n1}块，铺{s2}平方米要用多少块砖？",
            "铺{s1}平方米用方砖{n1}块，照这样计算，铺{s2}平方米要用多少块？",
        ]
        held = [
            "若铺{s1}平方米需{n1}块方砖，铺{s2}平方米需要多少块？",
            "用同一种方砖，{s1}平方米用{n1}块，{s2}平方米需多少块？",
        ]
        q = _pick(rng, heldout, train, held).format(s1=s1, s2=s2, n1=n1)
        body = f"ans = sp.Rational({n1}*{s2}, {s1})\n"
    else:
        a = rng.choice([23, 32, 43, 56, 64, 72, 35, 48])
        b = rng.choice([12, 15, 18, 21, 24, 25, 26, 32])
        ab = a * b
        b2 = Fraction(b, 10)
        ans = Fraction(a) * b2
        train = [
            "已知{a}*{b}={ab}，那么{a}*{bs}=多少．",
            "已知{a}×{b}={ab}，那么{a}×{bs}=多少？",
            "根据{a}*{b}={ab}，直接写出{a}*{bs}的结果。",
        ]
        held = [
            "若{a}×{b}={ab}，则{a}×{bs}等于多少？",
            "已知{a}*{b}={ab}，求{a}*{bs}的值。",
        ]
        q = _pick(rng, heldout, train, held).format(
            a=a, b=b, ab=ab, bs=num_str(b2))
        body = f"ans = sp.Rational({a})*sp.Rational({b2.numerator}, {b2.denominator})\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "func_eval"


# ---------------- Basic multi-step word problems (coarse: other) ----------------

def gen_word_basic(rng, heldout):
    sub = rng.choice(["dist", "price", "remain_avg", "frac_mul", "frac_mul2", "frac_whole",
                      "percent_of", "percent_whole", "score", "ratio_mix", "seq_ops",
                      "unit_conv", "meet", "norm", "total_work", "sum_diff", "frac_expr",
                      "mult_chain"])
    LAST_SUB["word_basic"] = sub

    if sub == "dist":
        v = rng.randint(40, 180)
        t = rng.randint(2, 15)
        ans = Fraction(v * t)
        train = [
            "一列火车每小时行{v}千米，{t}小时可行多少千米？",
            "汽车平均每小时行驶{v}千米，{t}小时行驶多少千米？",
            "火车速度大约是每小时{v}千米，从甲城到乙城用了{t}小时，两城大约相距多少千米？",
            "一辆客车每小时行{v}千米，{t}小时共行多少千米？",
        ]
        held = [
            "某车速度为每小时{v}千米，行驶{t}小时的路程是多少千米？",
            "若火车每小时行{v}千米，{t}小时能行多少千米？",
        ]
        q = _pick(rng, heldout, train, held).format(v=v, t=t)
        body = f"ans = {v}*{t}\n"
    elif sub == "price":
        n = rng.choice([3, 4, 5, 6, 8])
        total = n * rng.choice([15, 20, 25, 30, 40, 50, 60, 80])
        people = rng.choice([12, 20, 24, 30, 36, 40, 45])
        ans = Fraction(total * people, n)
        train = [
            "买{n}套校服需要{total}元，我们班有{people}位同学，买校服共需多少元？",
            "买{n}个书包共花{total}元，学校要为{people}名同学每人买一个，一共需要多少元？",
            "{n}盒彩笔{total}元，买{people}盒需要多少元？",
            "买{n}本笔记本用{total}元，买{people}本同样的笔记本要多少元？",
        ]
        held = [
            "若{n}套校服共{total}元，买{people}套需要多少元？",
            "{n}个书包总价{total}元，买{people}个要花多少元？",
        ]
        q = _pick(rng, heldout, train, held).format(n=n, total=total, people=people)
        body = f"ans = sp.Rational({total}, {n})*{people}\n"
    elif sub == "remain_avg":
        total = rng.randint(40, 120)
        sold = rng.randint(10, total - 10)
        days = rng.randint(2, 8)
        for _ in range(30):
            if (total - sold) % days == 0:
                break
            days = rng.choice([2, 3, 4, 5, 6])
        ans = Fraction(total - sold, days)
        train = [
            "商店运来{total}箱水果，卖了{sold}箱，剩下的要在{days}天卖完，平均每天要卖多少箱？",
            "仓库里有{total}箱货物，运走{sold}箱，剩下的{days}天运完，平均每天运多少箱？",
            "图书室有{total}本书，借出{sold}本，剩下的平均分给{days}个班，每班分多少本？",
            "食堂运来{total}千克大米，吃了{sold}千克，剩下的{days}天吃完，平均每天吃多少千克？",
        ]
        held = [
            "若{total}箱水果卖了{sold}箱，余下的{days}天卖完，平均每天卖多少箱？",
            "有{total}本书借出{sold}本，剩下平均分给{days}个班，每班多少本？",
        ]
        q = _pick(rng, heldout, train, held).format(total=total, sold=sold, days=days)
        body = f"ans = sp.Rational({total} - {sold}, {days})\n"
    elif sub == "frac_mul":
        total = rng.choice([120, 180, 240, 270, 300, 360, 420, 480, 540, 600, 720, 900])
        a, b = rng.choice([(2, 3), (3, 4), (4, 5), (4, 9), (5, 6), (3, 5), (2, 5), (5, 8), (7, 9)])
        ans = Fraction(total * a, b)
        train = [
            "服装厂计划加工{total}套校服，已经加工了({a}/{b})，已经加工了多少套？",
            "学校买来{total}本图书，其中({a}/{b})是故事书，故事书有多少本？",
            "果园里有{total}棵果树，其中({a}/{b})是苹果树，苹果树有多少棵？",
            "修一条{total}米长的路，已经修了全长的({a}/{b})，已经修了多少米？",
            "一本书共{total}页，小明已经读了全书的({a}/{b})，读了多少页？",
        ]
        held = [
            "某批{total}套校服已加工({a}/{b})，完成了多少套？",
            "若{total}本图书中({a}/{b})是故事书，故事书有多少本？",
            "一条{total}米的路修了({a}/{b})，修了多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(total=total, a=a, b=b)
        body = f"ans = sp.Rational({total}*{a}, {b})\n"
    elif sub == "frac_mul2":
        total = rng.choice([1200, 1500, 1800, 2400, 3000, 3600])
        a, b = rng.choice([(4, 5), (3, 4), (2, 3), (5, 6)])
        c, d = rng.choice([(5, 8), (3, 4), (2, 3), (7, 9), (4, 5)])
        ans = Fraction(total) * Fraction(a, b) * Fraction(c, d)
        train = [
            "师徒两人共同加工{total}个零件，已经完成了全部任务的({a}/{b})，其中的({c}/{d})是师傅加工的．师傅已经加工了多少个零件？",
            "学校组织{total}名学生参加活动，其中({a}/{b})是男生，男生中的({c}/{d})参加了合唱队，参加合唱队的男生有多少人？",
            "仓库有{total}吨货物，运走了({a}/{b})，运走的货物中({c}/{d})是水泥，运走的水泥有多少吨？",
        ]
        held = [
            "某任务共{total}个零件，已完成({a}/{b})，其中({c}/{d})由师傅完成，师傅完成了多少个？",
            "若{total}名学生中({a}/{b})是男生，男生中({c}/{d})参加合唱，参加合唱的男生有多少人？",
        ]
        q = _pick(rng, heldout, train, held).format(total=total, a=a, b=b, c=c, d=d)
        body = (f"ans = sp.Rational({total}*{a}, {b})*sp.Rational({c}, {d})\n")
    elif sub == "frac_whole":
        a, b = rng.choice([(1, 3), (1, 4), (2, 5), (1, 5), (3, 8), (2, 3), (3, 7)])
        total = b * rng.randint(15, 90)
        part = total * (b - a) // b
        ans = Fraction(total)
        train = [
            "阳阳正在读一本书，第一周读了{part}页，还剩下这本书的({a}/{b})没有读．这本书一共有多少页？",
            "修一条路，已经修了{part}米，还剩下全长的({a}/{b})没有修，这条路全长多少米？",
            "一桶油用去{part}千克，还剩下全桶的({a}/{b})，这桶油原来有多少千克？",
            "小红看一本书，已经看了{part}页，还剩全书的({a}/{b})没看，这本书共有多少页？",
        ]
        held = [
            "若一本书已读{part}页，还剩全书的({a}/{b})未读，全书共多少页？",
            "一条路修了{part}米，还剩全长的({a}/{b})，全长是多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(part=part, a=a, b=b)
        body = f"ans = sp.Rational({part}*{b}, {b} - {a})\n"
    elif sub == "percent_of":
        total = rng.choice([20, 40, 50, 60, 80, 100, 120, 150, 200, 240, 300, 400])
        p = rng.choice([10, 20, 25, 30, 40, 50, 60, 75, 80])
        ans = Fraction(total * p, 100)
        train = [
            "修路队计划修路{total}千米，已经修了{p}%，已经修了多少千米？",
            "学校有{total}名学生，其中{p}%是女生，女生有多少人？",
            "一本书共{total}页，小明读了{p}%，读了多少页？",
            "果园里有{total}棵树，其中{p}%是桃树，桃树有多少棵？",
            "仓库有{total}吨粮食，运走了{p}%，运走了多少吨？",
        ]
        held = [
            "若计划修路{total}千米，已完成{p}%，完成了多少千米？",
            "某校{total}名学生中{p}%为女生，女生有多少人？",
        ]
        q = _pick(rng, heldout, train, held).format(total=total, p=p)
        body = f"ans = sp.Rational({total}*{p}, 100)\n"
    elif sub == "percent_whole":
        total = rng.choice([200, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000])
        p = rng.choice([10, 20, 25, 30, 40, 50, 60, 75, 80])
        part = total * p // 100
        ans = Fraction(total)
        train = [
            "{part}米是多少米的{p}%．",
            "已知{part}是某个数的{p}%，这个数是多少？",
            "某数的{p}%是{part}，求这个数。",
            "一个数的{p}%等于{part}，这个数是多少？",
        ]
        held = [
            "若某数的{p}%为{part}，这个数是多少？",
            "已知{part}占某数的{p}%，求这个数。",
        ]
        q = _pick(rng, heldout, train, held).format(part=part, p=p)
        body = f"ans = sp.Rational({part}*100, {p})\n"
    elif sub == "score":
        n = rng.choice([10, 12, 15, 20, 25, 30])
        p = rng.choice([4, 5, 6, 8, 10, 15])
        qd = rng.choice([1, 2, 3, 5])
        correct = rng.randint(n // 2, n - 1)
        score = correct * p - (n - correct) * qd
        ans = Fraction(correct)
        train = [
            "某次数学竞赛共{n}题，评分标准是：每做对一题得{p}分，每做错或不做一题扣{qd}分，小利参加这次竞赛得了{score}分，他做对了多少题？",
            "数学竞赛规定：每做对一道题得{p}分，做错一道题扣{qd}分，共有{n}道题，小红得了{score}分，她做对了几道题？",
            "一次知识竞赛共{n}题，答对一题得{p}分，答错或不答扣{qd}分，小明得了{score}分，他答对了多少题？",
            "某竞赛共有{n}道题，做对一题得{p}分，做错一题扣{qd}分，小刚得了{score}分，他做对了几题？",
        ]
        held = [
            "某竞赛共{n}题，答对得{p}分、答错扣{qd}分，某人得{score}分，答对了几题？",
            "若竞赛共{n}道题，做对一题{p}分，做错或不答扣{qd}分，得{score}分时做对多少题？",
        ]
        q = _pick(rng, heldout, train, held).format(n=n, p=p, qd=qd, score=score)
        body = f"ans = sp.Rational({score} + {n}*{qd}, {p} + {qd})\n"
    elif sub == "ratio_mix":
        a, b = rng.choice([(1, 100), (1, 50), (1, 20), (1, 10), (1, 4), (2, 3), (1, 8)])
        total = rng.choice([101, 102, 202, 303, 404, 505, 606, 808, 1010, 3030])
        if a == 1 and b == 100:
            total = rng.choice([101, 202, 303, 404, 505, 1010, 2020])
        ans = Fraction(total) * Fraction(b, a + b)
        train = [
            "有药水{total}千克，其中药粉和水的比是{a}:{b}，则水有多少千克．",
            "配制一种药水{total}克，药粉与水的比是{a}:{b}，其中水有多少克？",
            "一种糖水{total}克，糖与水的比是{a}:{b}，水有多少克？",
            "把{total}千克饮料按{a}:{b}分给两瓶，第二瓶有多少千克？",
        ]
        held = [
            "某药水{total}千克，药粉与水的比为{a}:{b}，水有多少千克？",
            "若{total}克糖水中糖与水之比为{a}:{b}，水的质量是多少克？",
        ]
        q = _pick(rng, heldout, train, held).format(total=total, a=a, b=b)
        body = f"ans = sp.Rational({total}*{b}, {a} + {b})\n"
    elif sub == "seq_ops":
        start = rng.randint(200, 900)
        minus = rng.randint(50, start - 100)
        plus = rng.randint(50, 500)
        ans = Fraction(start - minus + plus)
        train = [
            "养鸡场原来有{start}只鸡，卖了{minus}只，又孵出{plus}只小鸡．现在有多少只鸡？",
            "商店原有{start}箱牛奶，卖出{minus}箱，又运进{plus}箱，现在有多少箱？",
            "停车场有{start}辆车，开走了{minus}辆，又开来{plus}辆，现在有多少辆车？",
            "仓库有{start}吨货物，运出{minus}吨，又入库{plus}吨，现在有多少吨？",
        ]
        held = [
            "若原有{start}只鸡，卖出{minus}只又孵出{plus}只，现在有多少只？",
            "仓库原存{start}箱货物，运走{minus}箱又运来{plus}箱，现存多少箱？",
        ]
        q = _pick(rng, heldout, train, held).format(start=start, minus=minus, plus=plus)
        body = f"ans = {start} - {minus} + {plus}\n"
    elif sub == "unit_conv":
        kg = rng.choice([150, 200, 250, 300, 400, 500])
        k = rng.randint(2, 12)
        ans = Fraction(kg * k, 1000)
        train = [
            "一头狮子约重{kg}千克，一头蓝鲸舌头的重量是狮子的{k}倍．蓝鲸舌头重多少吨？",
            "一袋大米重{kg}千克，{k}袋这样的大米重多少吨？",
            "一头牛重{kg}千克，{k}头这样的牛重多少吨？",
            "一辆货车每次运{kg}千克货物，运{k}次共运多少吨？",
        ]
        held = [
            "若一头狮子重{kg}千克，另一动物体重是它的{k}倍，该动物重多少吨？",
            "{kg}千克一袋的粮食{k}袋共重多少吨？",
        ]
        q = _pick(rng, heldout, train, held).format(kg=kg, k=k)
        body = f"ans = sp.Rational({kg}*{k}, 1000)\n"
    elif sub == "meet":
        v1 = rng.randint(30, 90)
        v2 = rng.randint(30, 90)
        t = rng.randint(2, 12)
        S = (v1 + v2) * t
        ans = Fraction(t)
        train = [
            "甲乙两人相距{S}千米同时出发相向而行，甲速每小时{v1}千米，乙速每小时{v2}千米，多少小时后两人相遇？",
            "A、B两地相距{S}千米，两车同时从两地相向开出，速度分别是每小时{v1}千米和{v2}千米，几小时后相遇？",
            "两地相距{S}千米，甲、乙两人同时相向而行，速度分别为{v1}千米/时、{v2}千米/时，几小时相遇？",
        ]
        held = [
            "相距{S}千米的两人同时相向而行，速度分别{v1}、{v2}千米/时，多久相遇？",
            "若两车相距{S}千米相向而行，速度分别为{v1}和{v2}千米/时，相遇需几小时？",
        ]
        q = _pick(rng, heldout, train, held).format(S=S, v1=v1, v2=v2)
        body = f"ans = sp.Rational({S}, {v1} + {v2})\n"
    elif sub == "norm":
        per = rng.randint(20, 90)
        d1 = rng.randint(3, 10)
        total = per * d1
        target = rng.randint(2, 20) * per
        ans = Fraction(target, per)
        train = [
            "李可在一家玩具厂工作，她{d1}天装配了{total}个机器人．照这样的工作效率，要装配{target}个同样的机器人，要用多少天．",
            "加工一批零件，{d1}天加工了{total}个，照这样计算，加工{target}个需要多少天？",
            "王师傅{d1}天生产{total}个零件，照这样的速度，生产{target}个零件需要多少天？",
        ]
        held = [
            "若{d1}天装配{total}个机器人，照此效率装配{target}个需多少天？",
            "某工人{d1}天加工{total}个零件，按此速度加工{target}个需要几天？",
        ]
        q = _pick(rng, heldout, train, held).format(d1=d1, total=total, target=target)
        body = f"ans = sp.Rational({target}*{d1}, {total})\n"
    elif sub == "total_work":
        per = rng.choice([4, 5, 6, 8, 9, 10, 12, 15])
        d1 = rng.choice([10, 12, 15, 18, 20, 24])
        d2 = rng.choice([8, 10, 12, 15, 16, 20])
        total = per * d1
        ans = Fraction(total, d2)
        train = [
            "小红看一本书，每天看{per}页，{d1}天可看完．如果限定{d2}天看完，平均每天需要看多少页？",
            "修一条路，每天修{per}米，{d1}天可以修完．如果要{d2}天修完，每天需要修多少米？",
            "工厂每天生产{per}个零件，{d1}天完成订单．若要{d2}天完成，每天需生产多少个？",
            "一项工程每天做{per}个，{d1}天完成，如果要{d2}天完成，每天要做多少个？",
        ]
        held = [
            "若每天看{per}页、{d1}天看完，改成{d2}天看完，每天看多少页？",
            "每天修{per}米、{d1}天修完，若要{d2}天修完，每天修多少米？",
        ]
        q = _pick(rng, heldout, train, held).format(per=per, d1=d1, d2=d2)
        body = f"ans = sp.Rational({per}*{d1}, {d2})\n"
    elif sub == "sum_diff":
        bigger = rng.randint(30, 200)
        diff = rng.randint(5, bigger - 5)
        ans = Fraction(bigger - diff)
        train = [
            "六年级有{bigger}名学生，一年级的人数比六年级少{diff}名，一年级有多少名学生？",
            "果园里有苹果树{bigger}棵，梨树比苹果树少{diff}棵，梨树有多少棵？",
            "小明有{bigger}元，小红的钱比小明少{diff}元，小红有多少元？",
            "学校有{bigger}本故事书，科技书比故事书少{diff}本，科技书有多少本？",
        ]
        held = [
            "若六年级有{bigger}人，一年级比六年级少{diff}人，一年级有多少人？",
            "苹果树{bigger}棵，梨树比它少{diff}棵，梨树有多少棵？",
        ]
        q = _pick(rng, heldout, train, held).format(bigger=bigger, diff=diff)
        body = f"ans = {bigger} - {diff}\n"
    elif sub == "frac_expr":
        a, b = rng.choice([(3, 4), (2, 3), (3, 5), (5, 6), (4, 5), (5, 8), (7, 10)])
        c, d = rng.choice([(1, 2), (1, 3), (2, 5), (1, 4), (3, 8), (2, 7)])
        if Fraction(a, b) <= Fraction(c, d):
            c, d = 1, 4
        ans = (Fraction(a, b) + Fraction(c, d)) * (Fraction(a, b) - Fraction(c, d))
        train = [
            "列式计算：({a}/{b})与({c}/{d})的和乘以它们的差，积是多少？",
            "计算：({a}/{b})与({c}/{d})的和乘它们的差，结果是多少？",
            "求({a}/{b})与({c}/{d})两数的和与差的乘积。",
            "列式计算：({a}/{b})与({c}/{d})的差乘它们的和，积是多少？",
        ]
        held = [
            "计算({a}/{b})与({c}/{d})的和与差的乘积。",
            "求两数({a}/{b})、({c}/{d})的和乘以它们的差。",
        ]
        q = _pick(rng, heldout, train, held).format(a=a, b=b, c=c, d=d)
        body = (f"ans = (sp.Rational({a}, {b}) + sp.Rational({c}, {d}))*"
                f"(sp.Rational({a}, {b}) - sp.Rational({c}, {d}))\n")
    else:
        boxes = rng.randint(10, 40)
        per_box = rng.randint(3, 12)
        price = rng.randint(2, 9)
        ans = Fraction(boxes * per_box * price)
        train = [
            "老师准备为全班同学买彩色铅笔，买{boxes}盒，每盒{per_box}支，每支铅笔{price}元，一共花去多少元？",
            "学校买{boxes}箱矿泉水，每箱{per_box}瓶，每瓶{price}元，一共需要多少元？",
            "文具店卖出{boxes}盒钢笔，每盒{per_box}支，每支售价{price}元，共卖多少元？",
        ]
        held = [
            "若买{boxes}盒铅笔，每盒{per_box}支，每支{price}元，共花多少元？",
            "学校购进{boxes}箱水，每箱{per_box}瓶，每瓶{price}元，总价是多少元？",
        ]
        q = _pick(rng, heldout, train, held).format(boxes=boxes, per_box=per_box, price=price)
        body = f"ans = {boxes}*{per_box}*{price}\n"

    code = build_code(body)
    return q, code, mk_bugs(code), fmt_sp(spv(ans)), "word_basic"

