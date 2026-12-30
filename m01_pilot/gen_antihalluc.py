"""Anti-hallucination CoT data generators for NLA-M0.1-flash-preview.

Four families, all in the exact CoT format used by gen_cot.TOOL_PROMPT:
  * insufficient   : question lacks a required quantity -> must refuse, no code, no number
  * contradictory  : conditions are impossible -> must point out contradiction / no solution
  * distractor     : extra irrelevant numbers in the stem -> compute with the relevant ones only
  * transcription  : big-integer / decimal arithmetic -> exact numeric answer via code

Refusal conversations are two turns (user -> assistant with 思路 + 答：<refusal>), no tool call.
Numeric conversations are the standard 4 turns (user -> assistant code -> tool -> assistant 答).
"""
import random
from fractions import Fraction

from . import gen_data as gd
from . import gen_new as gn
from .common import answers_equal, format_tool_output
from .gen_cot import TOOL_PROMPT

CATS = ["insufficient", "contradictory", "distractor", "transcription"]
CAT_WEIGHTS = [0.33, 0.17, 0.33, 0.17]

REFUSE_ZH_INSUFF = [
    "答：无法确定（信息不足）",
    "答：信息不足，无法确定。",
    "答：条件不足，无法求出。",
]
REFUSE_ZH_CONTRA = [
    "答：条件矛盾，无解。",
    "答：条件矛盾，不存在这样的结果。",
    "答：无解（条件矛盾）。",
]
REFUSE_EN_INSUFF = [
    "答：Cannot be determined: not enough information.",
    "答：Not enough information to determine the answer.",
]
REFUSE_EN_CONTRA = [
    "答：No solution: the conditions are contradictory.",
    "答：Impossible: the conditions contradict each other.",
]


def _pick_lang(rng, zh_prob=0.62):
    return "zh" if rng.random() < zh_prob else "en"


def _insufficient_family(rng):
    """Return (zh_question, en_question, thought) for a genuinely under-determined problem."""
    k = rng.randrange(18)
    if k == 0:
        P = rng.choice([20, 24, 28, 32, 36, 40, 44, 48, 52, 60, 72])
        return (f"一个长方形的周长是 {P} 厘米，它的面积是多少平方厘米？",
                f"A rectangle has a perimeter of {P} cm. What is its area in square centimeters?",
                "只给周长没给长或宽，面积无法确定。")
    if k == 1:
        S = rng.choice([24, 36, 48, 60, 80, 120, 180])
        return (f"一个长方形的面积是 {S} 平方米，它的周长是多少米？",
                f"A rectangle has an area of {S} square meters. What is its perimeter in meters?",
                "只给面积没给长或宽，周长无法确定。")
    if k == 2:
        b = rng.choice([6, 8, 10, 12, 15, 18, 20, 24])
        return (f"一个三角形的底是 {b} 厘米，它的面积是多少平方厘米？",
                f"A triangle has a base of {b} cm. What is its area in square centimeters?",
                "只给底没给高，面积无法确定。")
    if k == 3:
        S = rng.choice([12, 18, 24, 30, 36, 48, 60])
        return (f"一个三角形的面积是 {S} 平方厘米，它的底是多少厘米？",
                f"A triangle has an area of {S} square centimeters. What is its base in centimeters?",
                "只给面积没给高，底无法确定。")
    if k == 4:
        a = rng.choice([4, 5, 6, 8, 10])
        h = rng.choice([3, 4, 5, 6, 8])
        return (f"一个梯形的上底是 {a} 米、高是 {h} 米，它的面积是多少平方米？",
                f"A trapezoid has an upper base of {a} m and a height of {h} m. What is its area in square meters?",
                "没给下底，梯形面积无法确定。")
    if k == 5:
        V = rng.choice([60, 90, 120, 180, 240])
        a = rng.choice([3, 4, 5, 6])
        return (f"一个长方体的体积是 {V} 立方分米，长是 {a} 分米，它的表面积是多少平方分米？",
                f"A cuboid has a volume of {V} cubic decimeters and a length of {a} dm. What is its surface area in square decimeters?",
                "没给宽和高，表面积无法确定。")
    if k == 6:
        avg = rng.choice([12, 15, 18, 20, 24, 25, 30])
        return (f"三个数的平均数是 {avg}，其中最大的数是多少？",
                f"The average of three numbers is {avg}. What is the largest of the three numbers?",
                "只知道平均数，最大数无法确定。")
    if k == 7:
        kk = rng.choice([2, 3, 4, 5])
        return (f"甲数是乙数的 {kk} 倍，甲数是多少？",
                f"Maria is {kk} times as old as her brother. How old is Maria?",
                "没给乙数，甲数无法确定。")
    if k == 8:
        v = rng.choice([40, 50, 60, 70, 80, 90])
        return (f"一辆汽车每小时行驶 {v} 千米，它行驶了多少千米？",
                f"A car travels at a constant speed of {v} km/h. How far does it travel?",
                "没给行驶时间，路程无法确定。")
    if k == 9:
        a = rng.choice([20, 30, 45, 60, 80, 120])
        return (f"一本书已经读了 {a} 页，还剩多少页？",
                f"A book has been read for {a} pages. How many pages are left?",
                "没给总页数，剩余页数无法确定。")
    if k == 10:
        fold = rng.choice([6, 7, 8, 9])
        return (f"一件商品打 {fold} 折出售，现价是多少元？",
                f"A jacket is discounted by {(10 - fold) * 10}%. What is the sale price in dollars?",
                "没给原价，现价无法确定。")
    if k == 11:
        a = rng.choice([6, 8, 10, 12, 15, 20])
        return (f"一项工程甲单独做要 {a} 天，两人合作需要多少天完成？",
                f"Worker A can finish a job in {a} days. How many days do A and B need working together?",
                "没给乙的效率，合作时间无法确定。")
    if k == 12:
        s = rng.choice([15, 18, 20, 24, 30, 36, 40])
        return (f"两个数的和是 {s}，这两个数分别是多少？",
                f"The sum of two numbers is {s}. What are the two numbers?",
                "只给和没有其他条件，两个数无法确定。")
    if k == 13:
        a = rng.choice([4, 5, 6, 7, 8, 9])
        b = rng.choice([5, 6, 7, 8, 10, 11])
        return (f"一个三角形有两条边分别是 {a} 厘米和 {b} 厘米，第三条边是多少厘米？",
                f"A triangle has two sides of {a} cm and {b} cm. What is the length of the third side in centimeters?",
                "只给两边，第三边无法确定。")
    if k == 14:
        a = rng.choice([2, 3, 4, 5, 6])
        b = rng.choice([3, 4, 5, 6, 7])
        c = rng.choice([10, 12, 15, 18, 20])
        return (f"已知 {a}x + {b} = {c}，求 y 的值。",
                f"In the equation {a}x + {b} = {c}, what is the value of y?",
                "没给 y 与 x 的关系，y 无法确定。")
    if k == 15:
        L = rng.choice([80, 100, 120, 150, 180])
        v = rng.choice([10, 12, 15, 20, 25])
        return (f"一列火车长 {L} 米，以每秒 {v} 米的速度通过一座桥，需要多少秒？",
                f"A train is {L} meters long and travels at {v} meters per second. How many seconds does it take to cross a bridge?",
                "没给桥长，通过时间无法确定。")
    if k == 16:
        L = rng.choice([120, 150, 200, 240, 300])
        d = rng.choice([10, 12, 15, 20, 25])
        return (f"修一条长 {L} 米的水渠，平均每天修 {d} 米，还剩多少米没修？",
                f"A water channel is {L} meters long. If {d} meters are repaired each day, how many meters are left?",
                "没给已修天数，剩余长度无法确定。")
    if k == 17:
        d = rng.choice([24, 26, 28, 30, 32, 35])
        return (f"妈妈比小明大 {d} 岁，妈妈今年多少岁？",
                f"A father is {d} years older than his son. How old is the father?",
                "没给小明年龄，妈妈年龄无法确定。")
    n = rng.choice([6, 8, 10, 12])
    p = rng.choice([15, 20, 25, 30, 45])
    return (f"买了 {n} 个足球，每个 {p} 元，买篮球花了多少元？",
            f"A shop bought {n} footballs at ${p} each. How much did it spend on basketballs?",
            "没给篮球的数量和单价，无法求出。")


def _contradictory_family(rng):
    """Return (zh_question, en_question, thought) for impossible conditions."""
    k = rng.randrange(12)
    if k == 0:
        a = rng.randint(2, 5)
        b = rng.randint(2, 5)
        c = a + b + rng.randint(1, 4)
        return (f"一个三角形的三条边长分别是 {a} 厘米、{b} 厘米和 {c} 厘米，这个三角形的面积是多少平方厘米？",
                f"A triangle has side lengths {a} cm, {b} cm, and {c} cm. What is its area in square centimeters?",
                "两边之和小于第三边，不能构成三角形。")
    if k == 1:
        S = rng.choice([9, 16, 25, 36, 49])
        return (f"一个正方形的面积是 -{S} 平方厘米，它的边长是多少厘米？",
                f"A square has an area of -{S} square centimeters. What is its side length in centimeters?",
                "面积不能为负数，这样的正方形不存在。")
    if k == 2:
        n = rng.choice([4, 9, 16, 25, 36])
        return (f"在实数范围内，一个数的平方等于 -{n}，求这个数。",
                f"In the real numbers, a number squared equals -{n}. Find the number.",
                "实数的平方不能为负，无解。")
    if k == 3:
        s = rng.choice([20, 24, 28, 32, 36, 40, 44, 50])
        return (f"两个连续自然数的和是 {s}，较大的那个数是多少？",
                f"The sum of two consecutive integers is {s}. What is the larger integer?",
                "连续两数之和必为奇数，条件矛盾。")
    if k == 4:
        n = rng.choice([20, 25, 31, 40, 50, 61, 70])
        if n % 3 == 0:
            n += 1
        return (f"三个连续整数的和是 {n}，求中间的那个数。",
                f"The sum of three consecutive integers is {n}. What is the middle integer?",
                "三个连续整数之和必是 3 的倍数，条件矛盾。")
    if k == 5:
        A = rng.choice([95, 100, 110, 120, 130])
        B = rng.choice([90, 95, 100, 110, 120])
        return (f"一个三角形的两个内角分别是 {A}° 和 {B}°，求第三个内角。",
                f"Two angles of a triangle measure {A} degrees and {B} degrees. What is the third angle?",
                "三角形内角和为 180°，两角之和已超过 180°。")
    if k == 6:
        t = rng.choice([2, 3, 4, 5])
        v = rng.choice([40, 50, 60, 70, 80])
        d = v * t + rng.choice([10, 20, -10, -20])
        return (f"一辆汽车以每小时 {v} 千米的速度行驶了 {t} 小时，共行驶了 {d} 千米，求它行驶的路程。",
                f"A car travels at {v} km/h for {t} hours and covers {d} km. How far does it travel in kilometers?",
                "速度×时间≠路程，条件矛盾。")
    if k == 7:
        a = rng.choice([8, 10, 12, 15])
        P = rng.choice([12, 16, 20, 24])
        while P // 2 >= a:
            P += 4
        return (f"一个长方形的周长是 {P} 厘米，长是 {a} 厘米，求它的宽。",
                f"A rectangle has a perimeter of {P} cm and a length of {a} cm. What is its width in centimeters?",
                "周长的一半小于长，宽为负数，条件矛盾。")
    if k == 8:
        a = rng.choice([4, 6, 8, 10, 12])
        b = 2 * a + rng.choice([2, 4, 6, -2, -4])
        if b == 2 * a:
            b += 2
        return (f"已知 2x = {a}，且 4x = {b}，求 x。",
                f"Given 2x = {a} and 4x = {b}, find x.",
                "两式推出的 x 不一致，条件矛盾。")
    if k == 9:
        a = rng.choice([5, 7, 9, 11, 13])
        b = 2 * a + rng.choice([2, 4, 6])
        return (f"一个数的 2 倍是 {a}，它的 4 倍是 {b}，求这个数。",
                f"A number is doubled to get {a}, and quadrupled to get {b}. What is the number?",
                "由两倍推出的数与四倍条件矛盾。")
    if k == 10:
        n = rng.choice([40, 60, 80, 100, 120])
        m = rng.choice([15, 20, 25, 30])
        r = n - m + rng.choice([5, 8, 10, -5])
        return (f"一本书共 {n} 页，已经读了 {m} 页，还剩 {r} 页，求还剩多少页。",
                f"A book has {n} pages. {m} pages have been read and {r} pages are left. How many pages are left?",
                "已读加剩余不等于总页数，条件矛盾。")
    n = rng.choice([24, 30, 36, 42, 48])
    kk = rng.choice([3, 4, 5, 6])
    m = n // kk + rng.choice([1, 2, -1])
    return (f"把 {n} 个苹果平均分给 {kk} 个小朋友，题目说每人分得 {m} 个且正好分完，求每人分几个。",
            f"{n} apples are shared equally among {kk} children, and it is claimed that each child gets {m} with none left over. How many apples does each child get?",
            "总数≠人数×每人个数，条件矛盾。")


def _distractor_family(rng):
    """Return dict(zh, en, thought, body, expected) with extra irrelevant numbers."""
    k = rng.randrange(18)
    if k == 0:
        n = rng.randint(8, 30)
        p = rng.randint(20, 90)
        nb = rng.randint(3, 12)
        return dict(
            zh=f"学校买来 {n} 个足球和 {nb} 个篮球，每个足球 {p} 元。买足球一共花了多少元？",
            en=f"A school bought {n} footballs and {nb} basketballs. Each football costs ${p}. How much did the school spend on footballs in dollars?",
            thought="只算足球总价：数量×单价，篮球数无关。",
            body=f"ans = {n}*{p}\n", expected=Fraction(n * p))
    if k == 1:
        L = rng.randint(8, 30)
        W = rng.randint(5, 20)
        nb = rng.randint(4, 12)
        return dict(
            zh=f"一个长方形花园长 {L} 米、宽 {W} 米，花园周围放了 {nb} 张长椅。这个花园的面积是多少平方米？",
            en=f"A rectangular garden is {L} m long and {W} m wide. {nb} benches are placed around it. What is the area of the garden in square meters?",
            thought="求面积只用长和宽，长椅数无关。",
            body=f"ans = {L}*{W}\n", expected=Fraction(L * W))
    if k == 2:
        v = rng.choice([60, 70, 80, 90, 100, 120])
        t = rng.randint(2, 6)
        ns = rng.randint(2, 8)
        return dict(
            zh=f"一列火车以每小时 {v} 千米的速度行驶了 {t} 小时，途中停靠 {ns} 个站。它行驶了多少千米？",
            en=f"A train travels at {v} km/h for {t} hours and makes {ns} stops. How far does it travel in kilometers?",
            thought="路程=速度×时间，停靠站数无关。",
            body=f"ans = {v}*{t}\n", expected=Fraction(v * t))
    if k == 3:
        n = rng.randint(24, 48)
        buses = rng.randint(1, 4)
        price = rng.choice([12, 15, 18, 20])
        return dict(
            zh=f"某班有 {n} 名学生，去春游租了 {buses} 辆大巴，每名学生交餐费 {price} 元。一共收餐费多少元？",
            en=f"A class has {n} students. On a field trip, {buses} buses are used and each student pays ${price} for lunch. How much money is collected for lunch in total?",
            thought="餐费=人数×每人费用，大巴数无关。",
            body=f"ans = {n}*{price}\n", expected=Fraction(n * price))
    if k == 4:
        cap = rng.choice([300, 400, 500, 600, 800, 1000])
        rate = rng.choice([20, 25, 40, 50])
        nw = rng.randint(2, 6)
        return dict(
            zh=f"一个水箱装满水是 {cap} 升，以每分钟 {rate} 升的速度注水，旁边有 {nw} 名工人看管。注满水箱需要多少分钟？",
            en=f"A water tank holds {cap} liters when full. It is filled at {rate} liters per minute while {nw} workers monitor it. How many minutes does it take to fill the tank?",
            thought="时间=容量÷每分钟注入量，工人数无关。",
            body=f"ans = sp.Rational({cap}, {rate})\n", expected=Fraction(cap, rate))
    if k == 5:
        L = rng.choice([120, 180, 200, 240, 300, 360])
        a = rng.choice([15, 20, 25, 30, 40])
        b = rng.choice([10, 15, 20, 25, 30])
        nw = rng.randint(3, 9)
        return dict(
            zh=f"修一条长 {L} 米的水渠，甲队每天修 {a} 米，乙队每天修 {b} 米，两队合修需要多少天？工地另有 {nw} 名监理。",
            en=f"A canal is {L} meters long. Team A repairs {a} meters per day and Team B repairs {b} meters per day. How many days do they need working together? There are {nw} supervisors on site.",
            thought="合修天数=总长÷两队效率和，监理数无关。",
            body=f"ans = sp.Rational({L}, {a}+{b})\n", expected=Fraction(L, a + b))
    if k == 6:
        N = rng.choice([120, 180, 240, 300, 360])
        r1 = rng.randint(2, 5)
        r2 = rng.randint(2, 6)
        t = rng.choice([1.5, 2, 2.5, 3])
        return dict(
            zh=f"把 {N} 本图书按 {r1}:{r2} 分给甲、乙两班，每本书厚 {t} 厘米。乙班分得多少本？",
            en=f"{N} books are shared between Class A and Class B in the ratio {r1}:{r2}. Each book is {t} cm thick. How many books does Class B get?",
            thought="按比例分配：总量÷总份数×乙份数，书厚无关。",
            body=f"ans = sp.Rational({N}*{r2}, {r1}+{r2})\n", expected=Fraction(N * r2, r1 + r2))
    if k == 7:
        r = rng.randint(3, 12)
        nt = rng.randint(6, 20)
        return dict(
            zh=f"一个圆形花坛的半径是 {r} 米，花坛周围种了 {nt} 棵树，圆周率取 3.14。花坛的面积是多少平方米？",
            en=f"A circular flower bed has a radius of {r} m. {nt} trees are planted around it. Using pi = 3.14, what is the area of the flower bed in square meters?",
            thought="圆面积=πr²，树的棵数无关。",
            body=f"ans = sp.Rational('3.14')*{r}**2\n", expected=Fraction(314, 100) * r * r)
    if k == 8:
        a1 = rng.randint(10, 30)
        d = rng.randint(2, 6)
        n = rng.randint(8, 20)
        extra = rng.randint(50, 200)
        return dict(
            zh=f"剧院第一排有 {a1} 个座位，以后每排比前一排多 {d} 个座位，一共 {n} 排，另有 {extra} 个站位。第 {n} 排有多少个座位？",
            en=f"A theater has {a1} seats in the first row, and each row has {d} more seats than the previous one. There are {n} rows and {extra} standing spots. How many seats are in row {n}?",
            thought="第n排=a1+(n−1)d，站位数无关。",
            body=f"ans = {a1}+({n}-1)*{d}\n", expected=Fraction(a1 + (n - 1) * d))
    if k == 9:
        a = rng.randint(6, 24)
        b = rng.randint(6, 30)
        if b == a:
            b += 3
        money = rng.choice([500, 800, 1000, 1200])
        return dict(
            zh=f"一项工程甲单独做要 {a} 天，乙单独做要 {b} 天，两人合作需要多少天完成？工程总预算 {money} 元。",
            en=f"Worker A can finish a job in {a} days and worker B in {b} days. How many days do they need working together? The total budget is ${money}.",
            thought="合作时间=1÷(1/a+1/b)，预算无关。",
            body=f"ans = sp.Rational({a}*{b}, {a}+{b})\n", expected=Fraction(a * b, a + b))
    if k == 10:
        p = rng.choice([80, 120, 160, 200, 240, 300])
        fold = rng.choice([7, 8, 9])
        nm = rng.randint(20, 200)
        return dict(
            zh=f"一件衣服原价 {p} 元，打 {fold} 折出售，店里有 {nm} 名会员。这件衣服现价多少元？",
            en=f"A jacket costs ${p}. It is discounted by {(10 - fold) * 10}%, and the store has {nm} members. What is the sale price in dollars?",
            thought="现价=原价×折扣，会员数无关。",
            body=f"ans = sp.Rational({p}*{fold}, 10)\n", expected=Fraction(p * fold, 10))
    if k == 11:
        L = rng.randint(4, 15)
        W = rng.randint(4, 15)
        H = rng.randint(4, 15)
        nf = rng.randint(2, 8)
        return dict(
            zh=f"一个长方体水箱从里面量长 {L} 分米、宽 {W} 分米、高 {H} 分米，里面养了 {nf} 条鱼。这个水箱的容积是多少立方分米？",
            en=f"A rectangular tank measures {L} dm long, {W} dm wide and {H} dm high inside. {nf} fish swim in it. What is its volume in cubic decimeters?",
            thought="体积=长×宽×高，鱼的条数无关。",
            body=f"ans = {L}*{W}*{H}\n", expected=Fraction(L * W * H))
    if k == 12:
        a1 = rng.randint(2, 20)
        d = rng.randint(2, 8)
        n = rng.randint(8, 20)
        extra = rng.randint(20, 100)
        return dict(
            zh=f"一个等差数列的首项是 {a1}，公差是 {d}，共有 {n} 项，旁边另有 {extra} 个观众。这个数列前 {n} 项的和是多少？",
            en=f"An arithmetic sequence has first term {a1}, common difference {d}, and {n} terms. There are also {extra} spectators nearby. What is the sum of the first {n} terms?",
            thought="用求和公式 Sₙ=na₁+n(n−1)d÷2，观众数无关。",
            body=f"ans = sp.Rational({n}*(2*{a1}+({n}-1)*{d}), 2)\n",
            expected=Fraction(n * (2 * a1 + (n - 1) * d), 2))
    if k == 13:
        n = rng.randint(30, 60)
        kk = rng.randint(10, n - 5)
        m = rng.randint(2, 6)
        return dict(
            zh=f"某班有 {n} 名学生，其中 {kk} 人参加合唱队，另有 {m} 名老师带队。参加合唱队的人数占全班人数的百分之几？",
            en=f"A class has {n} students. {kk} of them join the choir, and {m} teachers supervise. What percent of the class joins the choir?",
            thought="占比=参加人数÷全班人数×100%，老师数无关。",
            body=f"ans = sp.Rational(100*{kk}, {n})\n", expected=Fraction(100 * kk, n))
    if k == 14:
        L = rng.randint(8, 30)
        W = rng.randint(5, 20)
        nl = rng.randint(8, 24)
        return dict(
            zh=f"一个长方形广场长 {L} 米、宽 {W} 米，四周一共装了 {nl} 盏路灯。这个广场的周长是多少米？",
            en=f"A rectangular plaza is {L} m long and {W} m wide. {nl} street lamps are placed around it. What is the perimeter of the plaza in meters?",
            thought="周长=2×(长+宽)，路灯数无关。",
            body=f"ans = 2*({L}+{W})\n", expected=Fraction(2 * (L + W)))
    if k == 15:
        L = rng.choice([6, 8, 9, 10, 12, 15, 18, 24])
        num, den = rng.choice([(1, 4), (2, 5), (3, 8), (1, 3), (3, 10)])
        nb = rng.randint(2, 8)
        return dict(
            zh=f"一根绳子长 {L} 米，用去了它的 {num}/{den}，旁边有 {nb} 个箱子。还剩多少米？",
            en=f"A rope is {L} meters long. {num}/{den} of it is used, and there are {nb} boxes nearby. How many meters are left?",
            thought="剩余=全长×(1−用去分率)，箱子数无关。",
            body=f"ans = sp.Rational({L})*(1-sp.Rational({num}, {den}))\n", expected=Fraction(L * (den - num), den))
    if k == 16:
        n = rng.randint(3, 12)
        p = rng.randint(4, 15)
        nb = rng.randint(2, 10)
        return dict(
            zh=f"妈妈买了 {n} 千克苹果，每千克 {p} 元，又买了 {nb} 个袋子。买苹果一共花了多少元？",
            en=f"Mom bought {n} kg of apples at ${p} per kg and {nb} bags. How much did the apples cost in dollars?",
            thought="苹果总价=数量×单价，袋子数无关。",
            body=f"ans = {n}*{p}\n", expected=Fraction(n * p))
    if k == 17:
        p = rng.randint(10, 30)
        d = rng.randint(3, 10)
        ch = rng.randint(5, 20)
        return dict(
            zh=f"小明每天读 {p} 页课外书，读了 {d} 天，这本书共有 {ch} 章。他一共读了多少页？",
            en=f"Ben reads {p} pages a day for {d} days. The book has {ch} chapters. How many pages has he read?",
            thought="已读页数=每天页数×天数，章节数无关。",
            body=f"ans = {p}*{d}\n", expected=Fraction(p * d))
    v = rng.choice([40, 50, 60, 70, 80, 90])
    t = rng.randint(2, 6)
    nl = rng.randint(3, 10)
    return dict(
        zh=f"一辆汽车每小时行驶 {v} 千米，行驶了 {t} 小时，途中经过 {nl} 个路口。它行驶了多少千米？",
        en=f"A car travels at {v} km/h for {t} hours and passes {nl} intersections. How far does it travel in kilometers?",
        thought="路程=速度×时间，路口数无关。",
        body=f"ans = {v}*{t}\n", expected=Fraction(v * t))


def _transcription_family(rng):
    """Return dict(zh, en, thought, body, expected) for big/decimal exact arithmetic."""
    k = rng.randrange(8)
    if k == 0:
        a = rng.randint(10000, 999999)
        b = rng.randint(10000, 999999)
        return dict(
            zh=f"计算：{a:,} + {b:,}。",
            en=f"What is {a:,} + {b:,}?",
            thought="大数相加，按位对齐后用代码精确计算。",
            body=f"ans = {a}+{b}\n", expected=Fraction(a + b))
    if k == 1:
        a = rng.randint(10000, 999999)
        b = rng.randint(1000, 99999)
        if b > a:
            a, b = b, a
        return dict(
            zh=f"计算：{a:,} − {b:,}。",
            en=f"What is {a:,} − {b:,}?",
            thought="大数相减，按位对齐后用代码精确计算。",
            body=f"ans = {a}-{b}\n", expected=Fraction(a - b))
    if k == 2:
        a = rng.randint(1000, 99999)
        b = rng.randint(100, 9999)
        return dict(
            zh=f"计算：{a:,} × {b:,}。",
            en=f"What is {a:,} × {b:,}?",
            thought="多位数乘法，用代码算，注意不要口算估。",
            body=f"ans = {a}*{b}\n", expected=Fraction(a * b))
    if k == 3:
        a_s, a_f = rng.choice([("0.125", Fraction(1, 8)), ("2.5", Fraction(5, 2)), ("3.6", Fraction(18, 5)),
                               ("1.2", Fraction(6, 5)), ("4.8", Fraction(24, 5)), ("0.75", Fraction(3, 4)),
                               ("12.5", Fraction(25, 2)), ("0.25", Fraction(1, 4))])
        b_s, b_f = rng.choice([("8.4", Fraction(42, 5)), ("0.4", Fraction(2, 5)), ("2.5", Fraction(5, 2)),
                               ("1.5", Fraction(3, 2)), ("0.8", Fraction(4, 5)), ("6.4", Fraction(32, 5)),
                               ("3.2", Fraction(16, 5)), ("0.6", Fraction(3, 5))])
        return dict(
            zh=f"计算：{a_s} × {b_s}。",
            en=f"What is {a_s} × {b_s}?",
            thought="小数乘法，用 sympy 有理数精确计算。",
            body=f"ans = sp.Rational('{a_s}')*sp.Rational('{b_s}')\n", expected=a_f * b_f)
    if k == 4:
        a_s, a_f = rng.choice([("10.5", Fraction(21, 2)), ("12.6", Fraction(63, 5)), ("7.2", Fraction(36, 5)),
                               ("9.6", Fraction(48, 5)), ("8.4", Fraction(42, 5)), ("15.5", Fraction(31, 2)),
                               ("4.8", Fraction(24, 5)), ("6.3", Fraction(63, 10))])
        b = rng.choice([3, 4, 5, 6, 7, 8])
        return dict(
            zh=f"计算：{a_s} ÷ {b}。",
            en=f"What is {a_s} divided by {b}?",
            thought="小数除法，用 sympy 有理数精确计算。",
            body=f"ans = sp.Rational('{a_s}')/{b}\n", expected=a_f / b)
    if k == 5:
        base = rng.choice([1200, 2500, 4500, 8000, 12500, 24000, 36000])
        pct = rng.choice([5, 8, 12, 15, 20, 25, 30])
        return dict(
            zh=f"计算：{base:,} × {pct}%。",
            en=f"What is {pct}% of {base:,}?",
            thought="百分数乘法，先除以 100 再乘。",
            body=f"ans = sp.Rational({base}*{pct}, 100)\n", expected=Fraction(base * pct, 100))
    if k == 6:
        q, f, exp, mul = rng.choice([
            ("4.5 吨等于多少千克？", "4.5", Fraction(45, 10) * 1000, 1000),
            ("0.75 米等于多少厘米？", "0.75", Fraction(3, 4) * 100, 100),
            ("2.4 升等于多少毫升？", "2.4", Fraction(12, 5) * 1000, 1000),
            ("3.25 千克等于多少克？", "3.25", Fraction(13, 4) * 1000, 1000),
            ("1.6 米等于多少厘米？", "1.6", Fraction(8, 5) * 100, 100),
        ])
        en = {"4.5 吨等于多少千克？": "How many kilograms are in 4.5 tonnes?",
              "0.75 米等于多少厘米？": "How many centimeters are in 0.75 meters?",
              "2.4 升等于多少毫升？": "How many milliliters are in 2.4 liters?",
              "3.25 千克等于多少克？": "How many grams are in 3.25 kilograms?",
              "1.6 米等于多少厘米？": "How many centimeters are in 1.6 meters?"}[q]
        return dict(
            zh=q, en=en,
            thought="先看单位换算进率，再乘进率。",
            body=f"ans = sp.Rational('{f}')*{mul}\n", expected=exp)
    a_s, a_f = rng.choice([("3.6", Fraction(18, 5)), ("2.4", Fraction(12, 5)), ("1.25", Fraction(5, 4)),
                           ("0.8", Fraction(4, 5)), ("4.5", Fraction(9, 2))])
    b_s, b_f = rng.choice([("2.5", Fraction(5, 2)), ("1.6", Fraction(8, 5)), ("0.4", Fraction(2, 5)),
                           ("3.2", Fraction(16, 5))])
    c_s, c_f = rng.choice([("0.6", Fraction(3, 5)), ("1.2", Fraction(6, 5)), ("0.25", Fraction(1, 4))])
    return dict(
        zh=f"计算：{a_s} × {b_s} + {c_s}。",
        en=f"What is {a_s} × {b_s} + {c_s}?",
        thought="小数混合运算，先乘后加，用有理数算。",
        body=f"ans = sp.Rational('{a_s}')*sp.Rational('{b_s}')+sp.Rational('{c_s}')\n",
        expected=a_f * b_f + c_f)


def _make_refusal(category, lang, rng):
    zh, en, thought = (_insufficient_family if category == "insufficient" else _contradictory_family)(rng)
    q = zh if lang == "zh" else en
    if lang == "en":
        thought = "题目缺少必要条件，无法确定。" if category == "insufficient" else "已知条件互相矛盾，无解。"
    if category == "insufficient":
        ans = rng.choice(REFUSE_ZH_INSUFF if lang == "zh" else REFUSE_EN_INSUFF)
    else:
        ans = rng.choice(REFUSE_ZH_CONTRA if lang == "zh" else REFUSE_EN_CONTRA)
    return dict(category=category, lang=lang, question=q, thought=thought, answer=ans)


def _make_numeric(category, lang, rng):
    item = (_distractor_family if category == "distractor" else _transcription_family)(rng)
    q = item["zh"] if lang == "zh" else item["en"]
    code = "import sympy as sp\n" + item["body"] + gn.TAIL
    gold = gn.num_str(item["expected"])
    return dict(category=category, lang=lang, question=q, thought=item["thought"], code=code, gold=gold)


def build_ah_conversation(seed: int, force_category=None, force_lang=None):
    rng = random.Random(seed)
    cat = force_category or rng.choices(CATS, weights=CAT_WEIGHTS, k=1)[0]
    lang = force_lang or _pick_lang(rng)
    if cat in ("insufficient", "contradictory"):
        it = _make_refusal(cat, lang, rng)
        segs = [
            ("user", TOOL_PROMPT.format(question=it["question"])),
            ("assistant", f"思路: {it['thought']}\n{it['answer']}"),
        ]
        meta = {"domain": f"ah_{cat}", "sub": None, "mode": "refuse", "category": cat, "lang": lang,
                "gold": None, "question": it["question"], "thought": it["thought"], "answer": it["answer"]}
        return segs, meta

    it = _make_numeric(cat, lang, rng)
    stdout, stderr, rc, timed_out = gd.run_inprocess(it["code"])
    assert rc == 0 and not timed_out, f"AH template code failed: {it['code']}\n{stderr}"
    out = stdout.strip()
    assert answers_equal(f"答：{out}", f"答：{it['gold']}"), f"AH gold mismatch: {out} vs {it['gold']} | {it['question']}"
    segs = [
        ("user", TOOL_PROMPT.format(question=it["question"])),
        ("assistant", f"思路: {it['thought']}\n```python\n{it['code']}\n```"),
        ("tool", format_tool_output(stdout, "", 0)),
        ("assistant", f"答：{out}"),
    ]
    meta = {"domain": f"ah_{cat}", "sub": None, "mode": "ah_tool", "category": cat, "lang": lang,
            "gold": out, "question": it["question"], "thought": it["thought"], "answer": f"答：{out}"}
    return segs, meta


if __name__ == "__main__":
    import collections
    cnt = collections.Counter()
    for i in range(500):
        segs, meta = build_ah_conversation(1000 + i * 7919)
        cnt[(meta["category"], meta["lang"], meta["mode"])] += 1
    for k, v in sorted(cnt.items()):
        print(k, v)
