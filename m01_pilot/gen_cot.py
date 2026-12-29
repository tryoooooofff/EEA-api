"""CoT (short '思路:' + code) SFT data generator for NLA-M0.1-flash-preview.

Reuses the exact same procedural question generators and the v2 BPE tokenizer (so the
embedding table stays aligned with the pretrained checkpoint), and inserts a short
plan line before each assistant code block / direct answer.

Output format (tool mode):
  user: 题目: ... \n 模式: 工具。请先写一行简短思路（以“思路: ”开头，不超过 30 字），再编写 Python 代码...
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
from . import gen_new as gn
from .common import encode_conversation, answers_equal, format_tool_output, make_user_text

DATA_VERSION_COT = "m01-cot-v1"

TOOL_PROMPT = (
    "题目: {question}\n"
    "模式: 工具。请先写一行简短思路（以“思路: ”开头，不超过 30 字），再编写 Python 代码（可用 sympy）计算，"
    "用 print 打印最终结果；收到工具返回后把结果写为“答：数值”。若代码报错则修正后重试。"
)
DIRECT_PROMPT = (
    "题目: {question}\n"
    "模式: 直答。请先写一行简短思路（以“思路: ”开头，不超过 30 字），再直接心算给出最终数值，格式为“答：数值”。"
)

REPAIR_THOUGHTS = [
    "刚才代码报错，检查变量后重写。",
    "按报错修正代码再算一次。",
    "修正语法或变量名后重新计算。",
    "重新列式，确保输出正确结果。",
    "检查公式和括号，改写代码重试。",
]

# Thought templates.
#  * old domains (eq / quad / frac_* / enum_*): domain -> [thought variants]
#  * new domains (gen_new.py): domain -> {sub_type -> [thought variants]}, keyed by the exact
#    branch the generator took (recorded in gen_new.LAST_SUB), "_" is the fallback.
# Every thought is written to be mathematically true for that branch (no "ignore extra numbers").
THOUGHTS = {
    "eq": [
        "移项合并同类项，解出 x。",
        "先把常数移到右边再除以系数。",
        "整理方程后直接求解未知数。",
        "用 sympy 解这个一元一次方程。",
    ],
    "quad": [
        "整理成标准形后求两个根。",
        "用求根公式解二次方程。",
        "用 sympy 解出两个根。",
        "先化标准形，再按从小到大输出根。",
    ],
    "frac_work": [
        "先算效率和，再用工作量÷效率和。",
        "把工作量设为 r，除以两人效率和。",
        "合作时间=工作量÷效率和。",
    ],
    "frac_meet": [
        "相遇时间=总路程÷速度和。",
        "先求速度和，再用路程除以速度。",
        "相对而行，用路程÷(v1+v2)。",
    ],
    "frac_price": [
        "先算涨价后的价格，再按折扣算现价。",
        "原价×(1+涨价率)×折扣率。",
        "分两步：先涨价，再打折。",
    ],
    "enum_legs": [
        "设鸡 x 只、兔 y 只，按头腿数列方程。",
        "用头数和腿数列二元一次方程。",
        "假设全是鸡，用腿数差求兔。",
    ],
    "enum_div": [
        "枚举范围内满足整除条件的数并计数。",
        "找出所有符合条件的整数。",
        "用循环枚举并统计个数。",
    ],
    "enum_pairs": [
        "枚举整数对，检查和与积的条件。",
        "双循环枚举符合条件的整数对。",
        "按范围枚举并筛选整数对。",
    ],
    "circle": {
        "cr": ["圆周长=2πr。", "先找半径，再用 2×3.14×r 求周长。", "π取3.14，周长=2πr。"],
        "ca": ["圆面积=πr²，π取3.14。", "先找半径，再算 π×r²。", "用 3.14 乘半径平方求面积。"],
        "cd": ["圆周长=πd。", "用 3.14 乘直径求周长。", "直径乘 π 得周长。"],
        "cda": ["先由直径÷2 求半径，再算 π×r²。", "直径的一半是半径，再用圆面积公式。", "π取3.14，r=d÷2，面积=πr²。"],
        "from_c_area": ["先由周长÷π÷2 求半径，再算面积。", "周长÷(2π)得半径，再用 πr²。", "先反求半径，再算圆面积。"],
        "from_c_r": ["半径=周长÷π÷2。", "由 C=2πr 反解半径。", "用周长除以 2π 得半径。"],
        "ring": ["圆环面积=π(R²−r²)。", "分别算外圆和内圆面积再相减。", "π取3.14，套圆环面积公式。"],
        "_": ["先看清求周长、面积还是圆环，再套圆的公式。"],
    },
    "tri_area": {
        "fwd": ["三角形面积=底×高÷2。", "找底和对应高，相乘再除以 2。", "用底乘高的一半求面积。"],
        "legs": ["直角三角形面积=两直角边乘积÷2。", "两条直角边就是底和高，相乘除以 2。", "用两条直角边相乘再除以 2。"],
        "inv_h": ["高=面积×2÷底。", "由面积公式反推：2S÷底=高。", "先算 2S，再除以底。"],
        "inv_b": ["底=面积×2÷高。", "由面积公式反推：2S÷高=底。", "先算 2S，再除以高。"],
        "three": ["从三边中找已知高的那条底，用底×高÷2。", "三边中只有一条底给出对应高，用底×高÷2。", "底取与已知高对应的那条边，相乘再除以 2。"],
        "_": ["三角形面积=底×高÷2，先看清已知和所求。"],
    },
    "trap_area": {
        "fwd": ["梯形面积=(上底+下底)×高÷2。", "先加上下底，乘高再除以 2。", "套梯形面积公式计算。"],
        "inv_h": ["高=面积×2÷(上底+下底)。", "由梯形面积公式反推高。", "先算 2S，再除以上下底之和。"],
        "inv_a": ["上底=面积×2÷高−下底。", "先算 2S÷高 得上下底之和，再减下底。", "由面积公式反推上底。"],
        "inv_b": ["下底=面积×2÷高−上底。", "先算 2S÷高 得上下底之和，再减上底。", "由面积公式反推下底。"],
        "_": ["梯形面积=(上底+下底)×高÷2，先看清已知和所求。"],
    },
    "cuboid": {
        "vol": ["长方体体积=长×宽×高。", "三个棱长相乘求体积。", "V=长×宽×高。"],
        "surf": ["表面积=2×(长×宽+长×高+宽×高)。", "算三组对面面积再乘 2。", "套长方体表面积公式。"],
        "open": ["无盖表面积=长×宽+2×(长×高+宽×高)。", "少算一个底面，再求表面积。", "底面只算一次，四周算两次。"],
        "cube_v": ["正方体体积=a³。", "棱长的立方是体积。", "用棱长乘棱长再乘棱长。"],
        "cube_s": ["正方体表面积=6a²。", "棱长平方再乘 6。", "6 个正方形面的面积和。"],
        "cube_a": ["棱长=体积开立方。", "由 V=a³ 反解棱长。", "对体积开三次方。"],
        "inv_h": ["高=体积÷(长×宽)。", "用体积除以底面积求高。", "先算长×宽，再用体积除以它。"],
        "base": ["底面积=长×宽。", "占地面积就是长乘宽。", "底面是长方形，长×宽。"],
        "_": ["先看清求体积、表面积还是底面积，再套公式。"],
    },
    "rect_sq_para": {
        "ra": ["长方形面积=长×宽。", "长乘宽求面积。", "面积=长×宽。"],
        "rs": ["另一条边=面积÷已知边。", "用面积除以已知的边长。", "长方形面积÷一边=另一边。"],
        "rp": ["长方形周长=(长+宽)×2。", "先求长加宽，再乘 2。", "周长=2×(长+宽)。"],
        "rpsa": ["先由周长÷2−一边求另一边，再算面积。", "周长的一半减去已知边得另一边，再相乘。", "先求另一边，再长×宽。"],
        "rpsb": ["另一边=周长÷2−已知边。", "先算周长的一半，再减去已知边。", "用 P÷2−a 求另一边。"],
        "sp": ["正方形周长=4×边长。", "边长乘 4 得周长。", "正方形四边相等，周长=4a。"],
        "sa": ["正方形面积=边长×边长。", "边长平方是面积。", "面积=a²。"],
        "spa": ["先由周长÷4 求边长，再算边长²。", "周长除以 4 得边长，再平方。", "先求边长，再算正方形面积。"],
        "sas": ["边长=面积开平方。", "由 S=a² 反解边长。", "对面积开平方求边长。"],
        "pa": ["平行四边形面积=底×高。", "底乘对应的高。", "面积=底×高。"],
        "ph": ["高=面积÷底。", "用面积除以底求高。", "由 S=底×高 反解高。"],
        "_": ["先看清图形和所求，再套周长或面积公式。"],
    },
    "seq_nth": {
        "inc": ["通项 aₙ=a₁+(n−1)d。", "先确认首项和公差，再算第 n 项。", "公差为正，用 a₁+(n−1)d。"],
        "dec": ["公差为负，aₙ=a₁−(n−1)d。", "每次减少 d，第 n 项=a₁−(n−1)d。", "先确认递减公差，再算第 n 项。"],
        "diff": ["公差=(a_q−a_p)÷(q−p)。", "两项之差除以项数差求公差。", "用两项差÷项数差。"],
        "first": ["先由两项求公差，再反推首项 a₁=a_p−(p−1)d。", "先求公差，再用 aₚ 减去前面的公差。", "由通项公式反推首项。"],
        "idx": ["由 aₙ=a₁+(n−1)d 反解项数 n。", "先算超出首项多少，再除以公差。", "用 (aₙ−a₁)÷d+1 求第几项。"],
        "from_p": ["先由已知项和公差求首项，再算目标项。", "aₙ=a_p+(n−p)d。", "用第 p 项加 (n−p) 个公差。"],
        "_": ["通项 aₙ=a₁+(n−1)d，注意公差正负。"],
    },
    "seq_sum": {
        "fl": ["等差数列和=(首项+末项)×项数÷2。", "用首项末项平均数乘项数。", "套 Sₙ=(a₁+aₙ)n÷2。"],
        "fd": ["Sₙ=n×a₁+n(n−1)d÷2。", "先求末项，再用求和公式。", "已知首项公差，用 Sₙ=n×a₁+n(n−1)d÷2。"],
        "fn": ["项数=2S÷(首项+末项)。", "由 Sₙ=(a₁+aₙ)n÷2 反解项数。", "先求首末项之和，再反解 n。"],
        "_": ["先找首项、末项、项数，再用求和公式。"],
    },
    "seq_other": {
        "pnth": ["先求相邻两项的差，再算第 n 个数。", "看出是等差数列，用通项公式。", "公差固定，第 n 个=a₁+(n−1)d。"],
        "pnext": ["先看相邻两项的差，再推下一个数。", "相邻两项差固定，继续加公差。", "找出等差规律，写出下一个数。"],
        "pnext_dec": ["相邻两项依次减少，继续减公差。", "先看相邻两项的差，再推下一个数。", "找出递减规律，写出下一个数。"],
        "gnth": ["等比数列通项 aₙ=a₁×qⁿ⁻¹。", "先求公比，再算第 n 项。", "每项乘公比 q，第 n 项=a₁qⁿ⁻¹。"],
        "gnext": ["后一项是前一项的固定倍数，按公比推算。", "观察相邻两项的倍数关系。", "先求公比，再乘一次得下一个数。"],
        "_": ["观察相邻两项的差或比，找出规律。"],
    },
    "work_eng": {
        "w1": ["每天完成的比例=1÷天数。", "把全长看作 1，除以天数。", "用 1÷天数求每天完成几分之几。"],
        "w2": ["天数=1÷每天完成的比例。", "把全长看作 1，除以每天的分率。", "用 1 除以每天完成几分之几。"],
        "w3": ["合作时间=1÷(1/a+1/b)。", "先算两队效率和，再用 1÷效率和。", "把工程看作 1，效率和为 1/a+1/b。"],
        "w4": ["先算甲做的 t/a，剩下 1−t/a 由乙按效率完成。", "先算剩余工作量，再除以乙的效率。", "总时间=t+剩余工作量÷乙效率。"],
        "w5": ["先算甲先做的部分，剩下的用效率和求时间。", "剩余工作量=1−t/a，再除以 1/a+1/b。", "先算剩余量，再算合作时间。"],
        "w6": ["完成比例=t×(1/a+1/b)。", "合作效率×天数=完成的比例。", "用合做天数乘效率和。"],
        "w7": ["先算工作总量=计划每天×天数，再除以实际效率。", "总量不变，实际天数=总量÷实际每天。", "先求总量，再按新效率求天数。"],
        "w7b": ["提前天数=原计划天数−实际天数。", "先算总量，再除以实际效率得实际天数。", "总量÷实际每天=实际天数，再求差。"],
        "w7c": ["实际每天=总量÷实际天数。", "先算总量=计划每天×计划天数，再除以实际天数。", "总量不变，除以提前后的天数。"],
        "w8": ["先算总工作量=人数×天数，再除以新人数。", "工作量不变，天数=总工日÷人数。", "先求总工日，再按新人数分配。"],
        "w9": ["平均每天=(总长−剩余)÷天数。", "先算已修长度，再除以天数。", "用已修部分除以已修天数。"],
        "w10": ["先找单位 1，看清已知部分还是整体。", "部分÷对应百分率=整体，整体×百分率=部分。", "百分数问题先找单位 1，再列式。"],
        "w11": ["剩下的=(已修+少的量)÷倍数。", "由已修=倍数×剩下−少的量，反解剩下。", "先加回少的量，再除以倍数。"],
        "w12": ["乙的效率=甲的效率×p%，时间与效率成反比。", "先算乙效率，再用总量÷乙效率。", "乙独做时间=a×100÷p。"],
        "w13": ["合作时间=总长÷(甲每天+乙每天)。", "先求两队每天共修多少，再用总长除以它。", "总长÷效率和=天数。"],
        "w14": ["平均每人每天=总量÷人数÷天数。", "先算总工日，再用总量除以总工日。", "总量÷(人数×天数)。"],
        "w16": ["先算已修=每天×天数，再除以分率。", "全长=已修量÷已修分率。", "先求已修长度，再按分率反推全长。"],
        "_": ["工程问题先理清工作总量、效率和天数，再列式。"],
    },
    "alloc_ratio": {
        "r1": ["先算总份数，再按比例求对应份数。", "所求=总量×份数÷总份数。", "按比例分配：总量÷总份数×份数。"],
        "r2": ["差值÷分率差=全长。", "先求两队分率差，再用多的部分除以它。", "多修的量÷(甲分率−乙分率)=总量。"],
        "r3": ["剩余分率=1−甲−乙，全长=剩余量÷剩余分率。", "先算剩下占全长的几分之几，再反推全长。", "总量=剩下的米数÷剩下的分率。"],
        "r4": ["差÷份数差=每份，再乘对应份数。", "先算每份多少，再求电费或水费。", "差值÷比例差=一份，再按比求。"],
        "r5": ["时间比 a:b 则效率比 b:a，按效率分配总量。", "先转化为效率比，再由多做的部分求总量。", "合作时工作量按效率比分，差值÷份数差求总量。"],
        "r6": ["先算总份数，再按比例求对应量。", "所求=总量×份数÷总份数。", "按比例分配：总量÷总份数×份数。"],
        "_": ["先算总份数，再按比例求对应量。"],
    },
    "func_symbol": {
        "chain": ["按等式链从已知符号逐个代入求值。", "先由已知等式求中间量，再求目标量。", "按依赖顺序逐个求出符号的值。"],
        "twoeq": ["由已知等式先求出一个符号，再代入求另一个。", "先算能直接求出的符号，再求目标。", "联立两式，逐步求出目标符号。"],
        "op": ["把数值代入新定义的运算式。", "按新运算的定义代入计算。", "先算括号里的新运算，再算外层。"],
        "_": ["把图形换成 x、y，按等式逐个代入求值。"],
    },
    "func_blank": {
        "div": ["把图形换成 x，列方程 a/(x+b)=c 求解。", "设图形为 x，解方程求值。"],
        "lin": ["把图形换成 x，列方程求解。", "设图形为 x，解方程求值。"],
        "lin_frac": ["设图形为 x，合并同类项后解方程。", "把图形设为 x，解一元一次方程。"],
        "quad": ["解一元二次方程，取正数根。", "用求根公式解方程，取正根。"],
        "shape": ["把图形换成 x，列方程求解。", "设图形为 x，解方程求值。"],
        "_": ["设未知数为 x，列方程求解。"],
    },
    "func_piecewise": {
        "taxi2": ["分段计费：起步价+超出部分×单价。", "按阈值分段计算后相加。", "先判断是否超过阈值，再分段算。"],
        "taxi3": ["分两段计费：起步价+第一段×单价+第二段×单价。", "按两个阈值分段计算后相加。", "先判断落在哪一段，再分段算。"],
        "water": ["分段计费：基础水费+超出部分×单价。", "按阈值分段计算后相加。", "先判断是否超过阈值，再分段算。"],
        "park": ["分段计费：基础停车费+超出小时×单价。", "按阈值分段计算后相加。", "先判断是否超过免费/基础时长，再算。"],
        "tax": ["应纳税额=(工资−起征点)×税率。", "先算超出起征点的部分，再乘税率。"],
        "tax_after": ["应纳税额=(工资−起征点)×税率，实领=工资−税。", "先算超出起征点的部分乘税率，再从工资里减去。"],
        "phone": ["首分钟单独计费，剩余秒数按每 6 秒单价算。", "分段计费：首分钟+超出秒数÷6×单价。"],
        "elec": ["分段计费：基础电费+超出部分×单价。", "按阈值分段计算后相加。", "先判断是否超过阈值，再分段算。"],
        "elec_inv": ["先减去基础电量的电费，再除以超出部分单价。", "由总电费反推超出度数，再加基础度数。", "分段反推用电量。"],
        "two_city": ["分别列出两城费用，令它们相等解方程。", "先写出两种收费表达式，再解相等时的路程。", "设行驶 x 千米，列方程求两城费用相等点。"],
        "taxi2_inv": ["先减去起步价，再除以超出部分单价求路程。", "总费用−起步价=超出部分费用，再除以单价。", "由总费用反推超出量，再加基础里程。"],
        "taxi3_inv": ["先判断落在哪一段，再由总费用反推路程。", "总费用减去前段费用，再除以该段单价。", "分段反推：先扣前段费用，再求超出量。"],
        "water_inv": ["先减去基础水量的水费，再除以超出部分单价。", "由总费用反推超出吨数，再加基础吨数。", "分段反推用水量。"],
        "park_inv": ["先减去基础停车费，再除以每小时单价求时长。", "总费用−基础费=超出费用，再除以单价加 2 小时。", "分段反推停车时长。"],
        "_": ["先判断落在哪一段，再按分段规则列式。"],
    },
    "func_eval": {
        "lin": ["把 x 值代入函数式求值。", "先化简解析式，再代入计算。", "用 sympy 代入 x 求 f(x)。"],
        "quad": ["把 x 值代入函数式求值。", "先化简解析式，再代入计算。", "用 sympy 代入 x 求 f(x)。"],
        "lin_inv": ["由 f(x)=值 反解 x。", "代入已知函数值，解方程求 x。", "列方程 a*x+b=值，解出 x。"],
        "direct": ["正比例 y=kx，先求 k 再代入。", "先由一组对应值求比例系数。", "y 与 x 成正比例，y/x 为定值。"],
        "inverse": ["反比例 y=k/x，先求 k 再代入。", "先由一组对应值求比例系数 k=xy。", "x 与 y 的乘积为定值。"],
        "tile": ["先求每平方米用砖数，再乘面积。", "归一问题：块数÷面积=每平方米块数。", "用比例关系：块数/面积 不变。"],
        "shift": ["积的变化规律：一个因数乘或除以几，积也乘或除以几。", "先看因数怎么变，再推算积。"],
        "_": ["先看清函数关系，再代入或解方程。"],
    },
    "word_basic": {
        "dist": ["路程=速度×时间。", "用速度乘时间求路程。", "先找速度和时间，再相乘。"],
        "price": ["先求单价=总价÷数量，再乘新数量。", "归一问题：先求一份的价钱。", "单价=总价÷数量。"],
        "remain_avg": ["先算剩余量，再除以天数或份数。", "剩余=总数−卖出，再平均分。", "用总数减去用掉的，再除。"],
        "frac_mul": ["求一个数的几分之几：总量×分率。", "用总量乘对应分率。", "部分=整体×分率。"],
        "frac_mul2": ["连续求一个数的几分之几，连乘两个分率。", "先求第一层部分，再乘第二个分率。", "总量×分率1×分率2。"],
        "frac_whole": ["整体=部分÷(1−剩余分率)。", "先算部分占整体的几分之几，再反推整体。", "已知部分和剩余分率，用除法求整体。"],
        "percent_of": ["求总量的百分之几：总量×百分率。", "部分=总量×p%。", "用总量乘对应百分数。"],
        "percent_whole": ["整体=部分÷百分率。", "已知一个数的 p% 是多少，求这个数用除法。", "部分÷对应百分率=整体。"],
        "score": ["设答对 x 题，按得分列方程。", "设答对 x 题，答错 n−x 题，列方程。", "用假设法或方程求答对题数。"],
        "ratio_mix": ["先算总份数，再按比例求对应量。", "所求=总量×份数÷总份数。", "按比例分配：总量÷总份数×份数。"],
        "seq_ops": ["按事情顺序连续加减。", "原有−卖出+新增=现在。", "先减后加，按顺序计算。"],
        "unit_conv": ["先算总千克数，再除以 1000 换算成吨。", "总重=每份×数量，再换算单位。", "1 吨=1000 千克，算完总千克再换算。"],
        "meet": ["相遇时间=总路程÷速度和。", "先求速度和，再用路程除以它。", "相向而行：路程÷(v1+v2)。"],
        "norm": ["归一问题：先求每天做多少，再算所需天数。", "天数=目标量÷每天做的量。", "先求单一量，再求总量对应天数。"],
        "total_work": ["先算总量=每天×天数，再除以新天数。", "总量不变，用总量÷新天数。", "先求总页数或总长度，再平均分。"],
        "sum_diff": ["较少量=较大量−差。", "用大数减去相差的数。", "求比一个数少几的数，用减法。"],
        "frac_expr": ["先分别算两数的和与差，再相乘。", "列式：(a+b)×(a−b)。", "按题意先求和与差，再求积。"],
        "mult_chain": ["总价=盒数×每盒支数×单价。", "先算总支数，再乘单价。", "连乘求总价。"],
        "_": ["先找数量关系，再列式计算。"],
    },
}


def make_thought(question: str, domain: str, rng: random.Random, sub=None) -> str:
    rules = THOUGHTS.get(domain)
    if isinstance(rules, dict):
        variants = rules.get(sub) or rules.get("_")
    else:
        variants = rules
    if not variants:
        return "先找数量关系，再列式计算。"
    return rng.choice(variants)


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
    sub = gn.LAST_SUB.get(domain)
    thought = make_thought(question, domain, rng, sub)
    ans_txt = f"答：{stdout_clean}"

    if not use_tool:
        user_txt = DIRECT_PROMPT.format(question=question)
        segs = [("user", user_txt), ("assistant", f"思路: {thought}\n{ans_txt}")]
        return segs, {"domain": domain, "sub": sub, "mode": "direct", "gold": gold, "question": question, "thought": thought}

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
            return segs, {"domain": domain, "sub": sub, "mode": "repair", "gold": gold, "question": question, "thought": thought}

    fb_ok = format_tool_output(stdout, "", 0)
    segs = [
        ("user", user_txt),
        ("assistant", f"思路: {thought}\n{code_block}"),
        ("tool", fb_ok),
        ("assistant", ans_txt),
    ]
    return segs, {"domain": domain, "sub": sub, "mode": "tool", "gold": gold, "question": question, "thought": thought}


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
        samples.append({"id": f"cot-{j}", "domain": meta["domain"], "sub": meta.get("sub"), "mode": meta["mode"],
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
