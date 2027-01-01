# M15.16.2.10 Benchmark Card — `CompMath340` (Complements `MathGround680`)

- **Total Examples:** `340` (`Train additions = 120`, `Dev = 60`, `Sealed = 80`, `Blind OOD = 80`)

- **SymPy & Formal DAG Validation:** `340 / 340` (`100%` valid DAG acyclicity + exact rational execution)

- **Leakage Audit (`0` overlap):** `exact_text=0`, `blind_signature_vs_train=0`, `blind_signature_vs_dev=0`, `template_overlap=0`, disjoint entities/items/numerical bands.


## 1. Depth & Language Breakdown

| Split | Total | Depth 1 | Depth 2 | Depth 3 | Depth 4 | Depth 5 | `en / zh / mixed` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | 120 | 64 | 32 | 24 | 0 | 0 | `40 / 40 / 40` |
| `dev` | 60 | 20 | 16 | 12 | 8 | 4 | `22 / 21 / 17` |
| `sealed` | 80 | 30 | 20 | 15 | 15 | 0 | `27 / 26 / 27` |
| `blind_ood` | 80 | 0 | 28 | 21 | 19 | 12 | `27 / 27 / 26` |

## 2. Blind OOD Strictly Held-Out Composition Signatures (`0` in Train or Dev)

- `D2|OPS:ADD>MUL|TOPO:L(2)-J(1,q1)|PRIMS:P_ADD,P_MUL`
- `D2|OPS:PCT_SUB>MUL|TOPO:L(2)-J(1,q1)|PRIMS:P_MUL,P_PCT`
- `D2|OPS:RATIO_PART>ADD|TOPO:L(3)-J(1,q1)|PRIMS:P_ADD,P_RATIO`
- `D2|OPS:SUB>ADD|TOPO:L(2)-J(1,q1)|PRIMS:P_ADD,P_SUB`
- `D3|OPS:ADD>SUB>DIV|TOPO:L(2)-J(1,q1)-J(1,q1)|PRIMS:P_ADD,P_DIV,P_SUB`
- `D3|OPS:MUL>SUB>PCT_ADD|TOPO:L(2)-J(1,q1)-J(1,q1)|PRIMS:P_MUL,P_PCT,P_SUB`
- `D3|OPS:SUB>MUL>ADD|TOPO:L(2)-L(1)-J(1,q1)|PRIMS:P_ADD,P_MUL,P_SUB`
- `D4|OPS:ADD>SUB>MUL>ADD|TOPO:L(2)-J(1,q1)-J(1,q1)-J(1,q1)|PRIMS:P_ADD,P_MUL,P_SUB`
- `D4|OPS:MUL>MUL>ADD>SUB|TOPO:L(2)-L(2)-J(1+2,q0)-J(1,q1)|PRIMS:P_ADD,P_MUL,P_SUB`
- `D4|OPS:SUB>SUB>ADD>SUB|TOPO:L(2)-J(1,q1)-L(2)-J(1+2,q0)|PRIMS:P_ADD,P_SUB`
- `D5|OPS:MUL>MUL>ADD>DIV>ADD|TOPO:L(2)-L(2)-J(1+2,q0)-J(1,q1)-J(1,q1)|PRIMS:P_ADD,P_DIV,P_MUL`
- `D5|OPS:SUB>ADD>MUL>SUB>ADD|TOPO:L(2)-J(1,q1)-J(1,q1)-J(1,q1)-J(1,q1)|PRIMS:P_ADD,P_MUL,P_SUB`
