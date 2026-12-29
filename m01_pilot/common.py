"""Shared constants, prompt/chat encoding (with loss masks), and grading helpers for NLA-M0.1 pilot."""
import ast
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from fractions import Fraction
from typing import List, Optional, Tuple

SPECIAL_TOKENS = ["<|pad|>", "<|end|>", "<|user|>", "<|assistant|>", "<|tool|>"]
PAD_ID = 0
END_ID = 1
USER_ID = 2
ASSISTANT_ID = 3
TOOL_ID = 4
DATA_VERSION = "m01-data-v1"

MODEL_DISPLAY_NAME = "NLA-M0.1-flash-preview"


def make_user_text(question: str, use_tool: bool) -> str:
    if use_tool:
        return (
            f"题目: {question}\n"
            "模式: 工具。请编写 Python 代码（可用 sympy）计算，用 print 打印最终结果；"
            "收到工具返回后把结果写为“答：数值”。若代码报错则修正后重试。"
        )
    return f"题目: {question}\n模式: 直答。不要使用代码，直接心算给出最终数值，格式为“答：数值”。"


def encode_conversation(tok, segments: List[Tuple[str, str]], max_len: int = 512):
    """segments: list of (role, text) with role in {'user','assistant','tool'}.
    Loss mask = 1 ONLY on assistant body tokens and their trailing <|end|>."""
    ids, mask = [], []
    for role, text in segments:
        if role == "user":
            c = tok.encode("<|user|>" + text + "<|end|>", add_special_tokens=False).ids
            ids.extend(c)
            mask.extend([0] * len(c))
        elif role == "tool":
            c = tok.encode("<|tool|>" + text + "<|end|>", add_special_tokens=False).ids
            ids.extend(c)
            mask.extend([0] * len(c))
        elif role == "assistant":
            pre = tok.encode("<|assistant|>", add_special_tokens=False).ids
            body = tok.encode(text, add_special_tokens=False).ids + [END_ID]
            ids.extend(pre + body)
            mask.extend([0] * len(pre) + [1] * len(body))
        else:
            raise ValueError(role)
    if len(ids) > max_len:
        return None
    return ids, mask


def format_tool_output(stdout: str, stderr: str, returncode: int, timed_out: bool = False) -> str:
    """Compact, identical tool feedback format used in BOTH training traces and eval sandbox."""
    if timed_out:
        return "执行超时，请检查死循环或改用简洁公式后重试。"
    out = (stdout or "").strip()
    if len(out) > 600:
        out = out[-600:]
    if returncode != 0:
        err_lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
        err_last = err_lines[-1][:180] if err_lines else "未知错误"
        return f"运行错误: {err_last}"
    return "输出: " + (out if out else "(无输出)")


_CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_python_block(text: str) -> Optional[str]:
    m = _CODE_RE.search(text)
    if m:
        return m.group(1).strip()
    # Fallback if model forgot closing fence: take after opening fence up to <|end|> or newline marker
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.DOTALL)
    if m2:
        snippet = m2.group(1).replace("<|end|>", "").strip()
        if snippet and ("print" in snippet or "import" in snippet):
            return snippet
    return None


def run_code_sandbox(code: str, timeout: float = 2.5) -> Tuple[str, bool, bool]:
    """Run model code in a separate session/process with CPU, file-size and wall-clock limits.
    Returns (tool_feedback_text, exec_ok, timed_out)."""
    stdout_fd, stdout_path = tempfile.mkstemp(prefix="m01_stdout_")
    stderr_fd, stderr_path = tempfile.mkstemp(prefix="m01_stderr_")
    os.close(stdout_fd)
    os.close(stderr_fd)
    proc = None
    timed_out = False

    def _limits():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
            resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
        except Exception:
            pass

    try:
        with open(stdout_path, "wb") as fout, open(stderr_path, "wb") as ferr:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", code],
                stdin=subprocess.DEVNULL,
                stdout=fout,
                stderr=ferr,
                cwd=tempfile.gettempdir(),
                start_new_session=True,
                preexec_fn=_limits,
                env={"PATH": os.environ.get("PATH", "")},
            )
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        with open(stdout_path, "rb") as f:
            out_b = f.read(65536)
        with open(stderr_path, "rb") as f:
            err_b = f.read(65536)
        out = out_b.decode("utf-8", errors="replace")
        err = err_b.decode("utf-8", errors="replace")
        rc = proc.returncode if proc is not None else -1
        feedback = format_tool_output(out, err, rc, timed_out=timed_out)
        ok = (rc == 0 and not timed_out)
        return feedback, ok, timed_out
    except Exception as e:
        return f"运行错误: {type(e).__name__}: {str(e)[:120]}", False, False
    finally:
        for p in (stdout_path, stderr_path):
            try:
                os.remove(p)
            except Exception:
                pass


_NUM_RE = re.compile(r"[-+]?\d+\s*/\s*[-+]?\d+|[-+]?(?:\d+\.\d+|\d+|\.\d+)")


def parse_numbers(text: str) -> List[Fraction]:
    vals = []
    for m in _NUM_RE.finditer(text or ""):
        s = re.sub(r"\s+", "", m.group(0))
        if len(s) > 40:  # guard against huge generated numerals (CPU/overflow safety)
            continue
        try:
            vals.append(Fraction(s))
        except Exception:
            pass
    return vals


def extract_final_answer_text(text: str) -> str:
    t = (text or "").replace("<|end|>", " ").strip()
    # Prefer text after the last “答：” marker
    for marker in ("答：", "答:", "答案：", "答案:"):
        idx = t.rfind(marker)
        if idx >= 0:
            rest = [ln.strip() for ln in t[idx + len(marker):].splitlines() if ln.strip()]
            return rest[0] if rest else ""
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def answers_equal(pred_text: str, gold_str: str) -> bool:
    gold_vals = parse_numbers(gold_str)
    if not gold_vals:
        return False
    ans_region = extract_final_answer_text(pred_text)
    pred_vals = parse_numbers(ans_region)
    if len(pred_vals) < len(gold_vals):
        # fallback: search whole response if “答：” region was empty/numberless
        pred_vals = parse_numbers(pred_text)
    if len(pred_vals) < len(gold_vals):
        return False
    tail = pred_vals[-len(gold_vals):]
    tol = Fraction(1, 10000)
    for p, g in zip(tail, gold_vals):
        if abs(p - g) > tol * max(Fraction(1), abs(g)):
            return False
    return True


def last_stdout_numbers(feedback: str) -> List[Fraction]:
    if feedback.startswith("输出: "):
        return parse_numbers(feedback[len("输出: "):])
    return []


def foreign_number_ratio(code: str, question: str) -> float:
    try:
        tree = ast.parse(code)
    except Exception:
        return 0.0
    q_nums = [abs(float(x)) for x in parse_numbers(question)]
    consts = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            v = abs(float(node.value))
            if v <= 2.0:  # loop indices / basic structural constants
                continue
            consts.append(v)
    if not consts:
        return 0.0
    foreign = sum(1 for v in consts if not any(abs(v - q) < 1e-9 for q in q_nums))
    return foreign / len(consts)
