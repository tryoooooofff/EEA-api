# M1.2 datasets: what is committed and how to regenerate the rest

Only `data-final/` (the dataset behind the reported numbers) is committed. Everything else is
regenerable byte-for-byte from the frozen generator; every produced file's sha256 is pinned in the
matching `audit*/pre-evaluation-freeze.json`, so a regeneration can be verified rather than trusted.

| dataset | command | freeze |
|---|---|---|
| `data-final/` (committed) | `python training/nla/m12/scripts/m12_dataset.py --slice-rotation 2 --out-dir training/nla/m12/data-final --audit-dir training/nla/m12/audit-final` | `audit-final/pre-evaluation-freeze.json` (`4092f23b…`) |
| `data/` (development, v1 slice) | same command with `--slice-rotation 0 --out-dir training/nla/m12/data --audit-dir training/nla/m12/audit` | `audit/` |
| `data-v2/` (development, second slice) | `--slice-rotation 2 --out-dir training/nla/m12/data-v2 --audit-dir training/nla/m12/audit-v2` | `audit-v2/` |
| `data-ablations/confounded/` | add `--style confounded` | `audit-ablations/confounded/` |

The generator is deterministic for a given `--seed` (default 20261201) and `--slice-rotation`; the
audit rejects a split that leaks, that lets a lexical cue predict the direction, or that hides the
held-out combination (`m12_dataset.py` exits non-zero when `verdict.passed` is false).
