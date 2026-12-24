"""EEA Studio Web UI (streaming thinking/tool steps) + ONNX API with per-user keys.

Routes:
  GET  / or /ui            -> EEA Studio web UI (live thinking + tool calls)
  GET  /health             -> health + rss
  POST /v1/stream          -> SSE stream (thinking/delta/fields/tool_call/tool_result/final)
  POST /v1/solve           -> non-streaming inference
  POST /ui/keys            -> generate user API key
  POST /ui/keys/list       -> list keys metadata (admin)
  POST /ui/keys/revoke     -> revoke key by prefix (admin)
"""
import ast
import hashlib
import json
import operator
import os
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

PORT = int(os.environ.get("PORT", "3000"))
ADMIN_KEY = os.environ.get("API_KEY", "")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(HERE, "model.onnx"))
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", os.path.join(HERE, "spm.model"))
MODEL_URL = os.environ.get("MODEL_URL", "https://github.com/tryoooooofff/EEA-api/releases/download/v95m-repair/model95m.onnx")
KEYS_PATH = os.environ.get("KEYS_PATH", os.path.join(HERE, "keys.json"))
MAX_KEYS = int(os.environ.get("MAX_USER_KEYS", "100"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))
CTX_LEN = int(os.environ.get("CTX_LEN", "512"))
BOS_ID = int(os.environ.get("BOS_ID", "3"))
EOS_ID = int(os.environ.get("EOS_ID", "4"))

INSTRUCTION = (" Read the problem. On separate lines write Known, Goal, Plan, and Expression. "
               "Use +, -, *, / and parentheses for Expression.")
_Bin = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

_lock = threading.Lock()
_session = None
_sp = None
_last_issue = 0.0


class ClientGone(Exception):
    pass


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_keys() -> dict:
    try:
        with open(KEYS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def save_keys(d: dict) -> None:
    tmp = KEYS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, KEYS_PATH)


def issue_key(note: str = "") -> str:
    global _last_issue
    with _lock:
        now = time.time()
        if now - _last_issue < 3:
            raise RuntimeError("please wait a few seconds before generating another key")
        keys = load_keys()
        if len(keys) >= MAX_KEYS:
            raise RuntimeError("key limit reached; ask admin to revoke unused keys")
        key = "sk-eea-" + secrets.token_hex(18)
        keys[sha(key)] = {"prefix": key[:14] + "...", "note": note[:60], "created_at": int(now), "calls": 0, "last_used": 0}
        save_keys(keys)
        _last_issue = now
        return key


def valid_key(key: str) -> bool:
    if ADMIN_KEY and key == ADMIN_KEY:
        return True
    if not key.startswith("sk-eea-"):
        return False
    h = sha(key)
    keys = load_keys()
    if h not in keys:
        return False
    keys[h]["calls"] = int(keys[h].get("calls", 0)) + 1
    keys[h]["last_used"] = int(time.time())
    if keys[h]["calls"] % 5 == 0:
        save_keys(keys)
    return True


def safe_calc(expr: str):
    tree = ast.parse(expr, mode="eval").body

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _Bin:
            return _Bin[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        raise ValueError("unsupported expression")

    val = ev(tree)
    return int(val) if isinstance(val, float) and val.is_integer() else val


def build_prompt(question: str, mode: str):
    zh = bool(re.search(r"[\u4e00-\u9fff]", question))
    if mode == "raw":
        return f"用户：{question}\n助手：" if zh else f"User: {question}\nAssistant:"
    return f"用户：{question}{INSTRUCTION}\n助手：" if zh else f"User: {question}{INSTRUCTION}\nAssistant:"


def parse_fields(raw: str) -> dict:
    fields = {}
    for line in raw.splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        if k in ("Known", "Goal", "Plan", "Expression") and v.strip() and k not in fields:
            fields[k] = v.strip()
    return fields


def ensure_model():
    import urllib.request
    marker = MODEL_PATH + ".source"
    prev = ""
    try:
        prev = open(marker).read().strip()
    except OSError:
        pass
    if os.path.exists(MODEL_PATH) and prev == MODEL_URL:
        return
    tmp = MODEL_PATH + ".tmp"
    print("downloading model from", MODEL_URL, flush=True)
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, MODEL_PATH)
    with open(marker, "w") as f:
        f.write(MODEL_URL)
    print("model downloaded:", os.path.getsize(MODEL_PATH), "bytes", flush=True)


def init():
    global _session, _sp
    ensure_model()
    if not os.path.exists(TOKENIZER_PATH):
        raise RuntimeError("tokenizer not found: " + TOKENIZER_PATH)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    _session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
    _sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)
    print("model loaded:", MODEL_PATH, "inputs:", [i.name for i in _session.get_inputs()], flush=True)


def run_inference(prompt: str, mode: str = "tool", emit=None, max_tokens: int | None = None):
    """Run inference; call emit(event_dict) progressively when provided."""
    mode = mode if mode in ("tool", "raw") else "tool"

    def say(ev):
        if emit is not None:
            emit(ev)

    t_start = time.time()
    say({"type": "stage", "stage": "thinking", "label": "Thinking · 模型正在理解题意…"})
    q_clean = prompt.strip().rstrip("？?").replace("=", "").replace("＝", "").strip()
    if re.fullmatch(r"[0-9\s+\-*/().]+", q_clean) and re.search(r"[+\-*/]", q_clean):
        say({"type": "delta", "text": "识别为纯算术表达式，直接调用计算器。"})
        say({"type": "stage", "stage": "fetching_tool", "label": "Fetching tool · calculator"})
        say({"type": "tool_call", "tool": "calculator", "expression": q_clean})
        t_tool = time.time()
        try:
            res = safe_calc(q_clean)
            ok, err = True, None
        except Exception as e:
            res, ok, err = None, False, str(e)[:120]
        say({"type": "tool_result", "ok": ok, "result": res, "error": err, "ms": int((time.time()-t_tool)*1000)})
        elapsed = int((time.time()-t_start)*1000)
        say({"type": "final", "answer": str(res) if ok else err,
             "trace": {"fields": {}, "expression": q_clean, "tool_result": res, "tool_error": err},
             "usage": {"promptTokens": 0, "generatedTokens": 0, "elapsedMs": elapsed, "tokensPerSec": 0, "mode": "arithmetic"}})
        return
    full_prompt = build_prompt(prompt, mode)
    prompt_ids = list(_sp.encode(full_prompt))
    ids = [BOS_ID] + prompt_ids
    input_name = _session.get_inputs()[0].name
    limit = max_tokens or MAX_NEW_TOKENS
    if mode == "tool":
        limit = min(limit, 64)
    limit = min(limit, max(1, CTX_LEN - len(ids)))

    prev_text = ""
    gen_count = 0
    for _ in range(limit):
        arr = np.array([ids], dtype=np.int64)
        out = _session.run(None, {input_name: arr})[0]
        best = int(np.argmax(out[0, -1, :]))
        if best == EOS_ID:
            break
        ids.append(best)
        gen_count += 1
        cur = _sp.decode_ids(ids[len(prompt_ids) + 1:])
        piece = cur[len(prev_text):]
        prev_text = cur
        if piece:
            say({"type": "delta", "text": piece})
        # stop early once 4-field block is complete and closed by newline
        if mode == "tool" and fields_complete(cur):
            break

    raw = prev_text
    fields = parse_fields(raw)
    trace = None
    if mode == "tool":
        expr = fields.get("Expression")
        if expr:
            say({"type": "stage", "stage": "fetching_tool", "label": "Fetching tool · calculator"})
            say({"type": "tool_call", "tool": "calculator", "expression": expr})
            t_tool = time.time()
            tool_ok, tool_res, tool_err = True, None, None
            try:
                tool_res = safe_calc(expr)
            except Exception as e:
                tool_ok = False
                tool_err = str(e)[:120]
            tool_ms = int((time.time() - t_tool) * 1000)
            say({"type": "tool_result", "ok": tool_ok, "result": tool_res, "error": tool_err, "ms": tool_ms})
            answer = str(tool_res) if tool_ok else raw.strip()[:300]
            trace = {"fields": fields, "expression": expr, "tool_result": tool_res, "tool_error": tool_err}
        else:
            trace = {"fields": fields, "expression": None}
            answer = raw.strip()[:400] or "(no answer extracted)"
    else:
        answer = raw

    elapsed = int((time.time() - t_start) * 1000)
    usage = {
        "promptTokens": len(prompt_ids),
        "generatedTokens": gen_count,
        "elapsedMs": elapsed,
        "tokensPerSec": round(gen_count / max(elapsed / 1000, 1e-6), 2),
        "mode": mode,
    }
    say({"type": "final", "answer": answer, "trace": trace, "usage": usage})


def fields_complete(text: str) -> bool:
    f = parse_fields(text)
    return all(k in f for k in ("Known", "Goal", "Plan", "Expression")) and ("\n" in text.split("Expression:", 1)[-1] or len(text.splitlines()) > 4)


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None
HTML_PAGE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EAA Studio</title>
<style>
:root{color-scheme:dark;--bg:#0a0d14;--sb:#0e131d;--panel:#121826;--border:#222b3d;--text:#e8edf7;--muted:#8b97ab;--acc:#4f7cff;--acc2:#7c5cff;--ok:#34d399;--err:#f87171;--warn:#fbbf24}
*{box-sizing:border-box}
body{margin:0;font-family:Inter,system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--text);display:flex;height:100vh;overflow:hidden}
aside{width:236px;background:var(--sb);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:18px 14px}
.brand{font-weight:800;font-size:16px;letter-spacing:.3px;background:linear-gradient(90deg,#9bb8ff,#d5c3ff);-webkit-background-clip:text;color:transparent}
.sub{font-size:11px;color:var(--muted);margin:4px 0 18px}
button{font-family:inherit;cursor:pointer}
.btn{background:linear-gradient(135deg,#3f6bff,#6c4dff);color:#fff;border:0;border-radius:9px;padding:9px 16px;font-size:13px;font-weight:600}
.btn:disabled{opacity:.5;cursor:not-allowed}
.btn.ghost{background:#1a2233;color:#cfd9ec;border:1px solid var(--border);font-weight:500}
.btn.sm{padding:5px 11px;font-size:12px}
.sess{padding:9px 11px;border-radius:8px;font-size:12.5px;color:#b7c3d8;cursor:pointer;margin-top:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sess:hover{background:#161e2e}.sess.active{background:#1c2842;color:#fff}
.sess-empty{font-size:12px;color:#556078;margin-top:8px}
.side-foot{margin-top:auto;padding-top:12px;border-top:1px solid var(--border)}
.key-pill{font-size:12px;color:#9fb3d9;word-break:break-all}
main{flex:1;display:flex;flex-direction:column;min-width:0}
header{display:flex;align-items:center;gap:10px;padding:14px 24px;border-bottom:1px solid var(--border);background:rgba(12,16,25,.8)}
header h1{font-size:15px;margin:0;font-weight:700}
.badge{font-size:11px;padding:3px 9px;border-radius:999px;background:#182236;color:#9bb8ff;border:1px solid #24324d}
.spacer{flex:1}
select,input{background:#0e1420;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:8px 11px;font-size:13px;outline:none}
#chat{flex:1;overflow-y:auto;padding:24px}
.wrap{max-width:820px;margin:0 auto}
.hero{text-align:center;padding:42px 16px 26px}
.hero h2{font-size:24px;margin:0 0 8px}
.hero p{color:var(--muted);font-size:14px;margin:0 0 22px}
.ex-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;max-width:640px;margin:0 auto}
.ex{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:13px 15px;text-align:left;font-size:13px;color:#c7d4ea;transition:.15s}
.ex:hover{border-color:#3b568c;background:#172035}
.ex b{display:block;font-size:11px;color:var(--muted);font-weight:600;margin-bottom:5px}
.msg{margin-bottom:20px}
.msg.user{display:flex;justify-content:flex-end}
.msg.user .bubble{background:linear-gradient(135deg,#2c52b8,#4438a8);color:#fff;padding:11px 15px;border-radius:14px 14px 3px 14px;max-width:75%;font-size:14px;line-height:1.55;white-space:pre-wrap}
.card{background:var(--panel);border:1px solid var(--border);border-radius:14px 14px 14px 4px;padding:14px 16px;max-width:92%}
.status-row{display:flex;align-items:center;gap:8px;font-size:12.5px;color:#a9b9d6;margin-bottom:10px}
.spin{width:14px;height:14px;border:2px solid #34415e;border-top-color:#7aa2ff;border-radius:50%;animation:sp .8s linear infinite;flex-shrink:0}
@keyframes sp{to{transform:rotate(360deg)}}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok);flex-shrink:0}
.dot.err{background:var(--err)}
details.think{border:1px solid var(--border);background:#0e141f;border-radius:10px;margin-bottom:10px;overflow:hidden}
details.think summary{cursor:pointer;padding:8px 12px;font-size:12.5px;color:#a9b9d6;font-weight:600;list-style:none;display:flex;align-items:center;gap:7px}
details.think summary::before{content:"▸";transition:.15s;color:#6f86ad}
details.think[open] summary::before{transform:rotate(90deg)}
.think-body{padding:0 12px 10px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;line-height:1.6;color:#b9c8e2;white-space:pre-wrap;word-break:break-word;max-height:260px;overflow-y:auto}
.tool-card{border:1px solid #283657;background:#101829;border-radius:10px;margin-bottom:10px;overflow:hidden}
.tool-head{display:flex;align-items:center;gap:8px;padding:8px 12px;font-size:12px;font-weight:600;color:#9fc0ff;border-bottom:1px solid #1d2a44}
.tool-badge{margin-left:auto;font-size:11px;padding:2px 8px;border-radius:99px;background:#23304d;color:#9fc0ff}
.tool-badge.done{background:rgba(52,211,153,.14);color:var(--ok)}
.tool-badge.err{background:rgba(248,113,113,.14);color:var(--err)}
.tool-body{padding:10px 12px;font-family:ui-monospace,Menlo,monospace;font-size:12.5px;color:#d5e2ff}
.tool-body .kv{display:flex;justify-content:space-between;padding:3px 0}
.tool-body .k{color:#7f8ea8}
.final{padding:12px 14px;border-radius:11px;background:#0f1b2e;border:1px solid #1f3559;font-size:16px;font-weight:600;color:#e8f1ff;word-break:break-word;white-space:pre-wrap}
.final-label{font-size:11px;color:#7f9bd1;font-weight:700;letter-spacing:.6px;margin-bottom:4px}
.meta{font-size:11.5px;color:var(--muted);margin-top:9px}
.typing::after{content:"▍";color:#6ea0ff;animation:blink 1s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
footer{padding:12px 24px 16px;background:linear-gradient(180deg,transparent,#0a0d14 30%)}
.composer{max-width:820px;margin:0 auto;background:var(--panel);border:1px solid var(--border);border-radius:16px;padding:12px;box-shadow:0 8px 30px rgba(0,0,0,.25)}
textarea{width:100%;background:transparent;border:0;color:var(--text);font-family:inherit;font-size:14px;resize:none;min-height:44px;max-height:160px;outline:none;line-height:1.5}
.c-row{display:flex;align-items:center;gap:8px;margin-top:8px}
.hint{font-size:11px;color:var(--muted)}
.modal-mask{position:fixed;inset:0;background:rgba(4,7,12,.7);display:none;align-items:center;justify-content:center;z-index:50;padding:20px}
.modal-mask.show{display:flex}
.modal{width:min(440px,100%);background:var(--panel);border:1px solid var(--border);border-radius:16px;padding:22px}
.modal h3{margin:0 0 8px;font-size:16px}
.modal p{font-size:12.5px;color:var(--muted);margin:0 0 14px;line-height:1.6}
.modal input{width:100%;margin-bottom:10px}
.klist{margin-top:10px;font-size:12px;color:#b8c4d8;max-height:160px;overflow:auto}
</style></head><body>
<aside>
  <div class="brand">EAA Studio</div>
  <div class="sub">Experience-Adaptive Agent</div>
  <button class="btn ghost" id="newChat" style="width:100%">＋ 新建会话</button>
  <div style="margin-top:14px;font-size:11px;color:var(--muted);padding:0 4px">会话记录</div>
  <div id="sessList"></div>
  <div class="side-foot">
    <div style="font-size:11px;color:var(--muted);margin-bottom:6px">API Key</div>
    <div id="keyShort" class="key-pill">未设置</div>
    <div style="display:flex;gap:6px;margin-top:8px">
      <button class="btn ghost sm" id="openKeyModal" style="flex:1">管理 Key</button>
    </div>
  </div>
</aside>
<main>
  <header>
    <h1>Problem Solver</h1>
    <span class="badge">95M · repair-SFT · int8</span>
    <div class="spacer"></div>
    <select id="mode" title="推理模式">
      <option value="tool">Tool · 结构化+计算器</option>
      <option value="raw">Raw · 直接生成</option>
    </select>
    <button class="btn ghost sm" id="topKeyBtn">API Key</button>
  </header>
  <div id="chat"><div class="wrap" id="messages"></div></div>
  <footer>
    <div class="composer">
      <textarea id="input" placeholder="输入数学或推理问题…（Enter 发送，Shift+Enter 换行）"></textarea>
      <div class="c-row">
        <span class="hint">支持 Thinking 过程与 Calculator 工具调用实时展示</span>
        <div class="spacer"></div>
        <button class="btn ghost sm" id="stopBtn" style="display:none">停止</button>
        <button class="btn" id="sendBtn">发送</button>
      </div>
    </div>
  </footer>
</main>

<div class="modal-mask" id="keyModal">
  <div class="modal">
    <h3>API Key 管理</h3>
    <p>可以生成一个新 Key（<code>sk-eea-…</code>），或粘贴已有 Key。Key 仅保存在本浏览器 localStorage。</p>
    <input id="keyInput" type="text" placeholder="粘贴 Key 或点击生成">
    <div class="row" style="display:flex;gap:8px;flex-wrap:wrap">
      <button class="btn sm" id="genKeyBtn">生成我的 Key</button>
      <button class="btn ghost sm" id="saveKeyBtn">保存并关闭</button>
      <button class="btn ghost sm" id="closeKeyModal">关闭</button>
    </div>
    <div id="keyNote" style="font-size:12px;color:#fbbf24;margin-top:10px;line-height:1.5"></div>
    <div class="klist" id="adminKeys"></div>
    <div style="margin-top:10px"><button class="btn ghost sm" id="adminListBtn">管理员查看 Key 列表（用当前管理 Key）</button></div>
  </div>
</div>

<script>
const $=id=>document.getElementById(id);
let history=JSON.parse(localStorage.getItem("eea_sessions")||"[]");
let activeId=null, ctrl=null;

function saveSessions(){localStorage.setItem("eea_sessions",JSON.stringify(history.slice(-20)));}
function getKey(){return localStorage.getItem("eea_key")||"";}
function setKey(k){localStorage.setItem("eea_key",k); refreshKeyShort();}
function refreshKeyShort(){const k=getKey(); $("keyShort").textContent=k?(k.length>14?k.slice(0,7)+"…"+k.slice(-4):k):"未设置";}

function renderSess(){
  const box=$("sessList"); box.innerHTML="";
  if(!history.length){box.innerHTML='<div class="sess-empty">暂无会话</div>';return;}
  for(const s of history.slice().reverse()){
    const d=document.createElement("div"); d.className="sess"+(s.id===activeId?" active":"");
    d.textContent=s.title; d.title=s.title; d.onclick=()=>{activeId=s.id; renderSess(); renderChat();};
    box.appendChild(d);
  }
}

function renderChat(){
  const box=$("messages"); box.innerHTML="";
  const sess=history.find(s=>s.id===activeId);
  if(!sess||!sess.msgs.length){renderHero();return;}
  for(const m of sess.msgs){
    if(m.role==="user") addUserBubble(m.text);
    else addAssistantCard(m);
  }
  scrollBottom();
}

function renderHero(){
  const box=$("messages");
  box.innerHTML=`<div class="hero"><h2>EAA Studio · Problem Solver</h2>
  <p>实时展示模型思考（Thinking）与工具调用（Calculator Tool）过程</p>
  <div class="ex-grid">
    <button class="ex" data-q="Solve (24 * 7) + 18"><b>Arithmetic</b>Solve (24 * 7) + 18</button>
    <button class="ex" data-q="A shop has 116 apples. It receives 21 more and sells 12. How many remain?"><b>Word problem</b>商店有 116 个苹果，进 21 个又卖 12 个，剩多少？</button>
    <button class="ex" data-q="Solve 3x+5=20"><b>Algebra</b>Solve 3x+5=20</button>
    <button class="ex" data-q="What is 8 * 4 + 6?"><b>Arithmetic</b>What is 8 * 4 + 6?</button>
  </div></div>`;
  box.querySelectorAll(".ex").forEach(b=>b.onclick=()=>{$("input").value=b.dataset.q; send();});
}

function scrollBottom(){const c=$("chat"); c.scrollTop=c.scrollHeight;}

function addUserBubble(text){
  const wrap=document.createElement("div"); wrap.className="msg user";
  wrap.innerHTML='<div class="bubble"></div>'; wrap.querySelector(".bubble").textContent=text;
  $("messages").appendChild(wrap);
}

function addAssistantCard(m){
  if(!$("messages").querySelector(".msg.assistant") && m.livePlaceholder){
    const hero=$("messages").querySelector(".hero"); if(hero)hero.remove();
  }
  const msg=document.createElement("div"); msg.className="msg assistant";
  msg.innerHTML=`<div class="card">
    <div class="status-row"><span class="spin"></span><span class="st-text">Thinking · 模型正在思考…</span></div>
    <details class="think" open><summary>Thinking</summary><div class="think-body"></div></details>
    <div class="tool-slot"></div>
    <div class="final-wrap" style="display:none"><div class="final-label">ANSWER</div><div class="final"></div></div>
    <div class="meta" style="display:none"></div>
  </div>`;
  $("messages").appendChild(msg);
  const el={
    root:msg, spin:msg.querySelector(".spin"), st:msg.querySelector(".st-text"),
    think:msg.querySelector(".think"), thinkBody:msg.querySelector(".think-body"),
    toolSlot:msg.querySelector(".tool-slot"), fw:msg.querySelector(".final-wrap"), fin:msg.querySelector(".final"),
    meta:msg.querySelector(".meta")
  };
  let thinkText=m.think||"";
  let toolCard=null;
  el.thinkBody.textContent=thinkText||"…";
  if(m.answer!==undefined){showFinal(el,m.answer,m.usage);}

  return {
    el,
    onEvent(ev){
      if(ev.type==="stage"){
        el.st.textContent=ev.label;
        el.think.classList.add("typing");
      }else if(ev.type==="delta"){
        if(el.st.textContent.startsWith("Thinking")) el.st.textContent="Thinking · 正在生成推理过程…";
        thinkText+=ev.text;
        el.thinkBody.textContent=thinkText||"…";
        el.thinkBody.scrollTop=el.thinkBody.scrollHeight;
      }else if(ev.type==="tool_call"){
        el.think.classList.remove("typing");
        toolCard=document.createElement("div"); toolCard.className="tool-card";
        toolCard.innerHTML=`<div class="tool-head"><span>🔧 Fetching tool · calculator</span><span class="tool-badge">calling…</span></div>
          <div class="tool-body"><div class="kv"><span class="k">expression</span><span class="expr"></span></div><div class="res"></div></div>`;
        toolCard.querySelector(".expr").textContent=ev.expression;
        el.toolSlot.appendChild(toolCard);
        scrollBottom();
      }else if(ev.type==="tool_result" && toolCard){
        const b=toolCard.querySelector(".tool-badge");
        if(ev.ok){b.textContent="tool ok";b.className="tool-badge done";}else{b.textContent="tool error";b.className="tool-badge err";}
        const r=toolCard.querySelector(".res");
        r.innerHTML=`<div class="kv" style="margin-top:6px"><span class="k">result</span><b style="color:${ev.ok?'#34d399':'#f87171'}"></b></div>`;
        r.querySelector("b").textContent=ev.ok?String(ev.result):String(ev.error);
        scrollBottom();
      }else if(ev.type==="final"){
        el.think.classList.remove("typing");
        el.spin.style.display="none"; el.st.textContent="Completed";
        showFinal(el,ev.answer,ev.usage);
        if(m){m.think=thinkText;m.answer=ev.answer;m.usage=ev.usage;m.done=true;saveSessions();}
      }else if(ev.type==="error"){
        el.think.classList.remove("typing"); el.spin.style.display="none";
        el.st.textContent="Error"; el.st.style.color="#f87171"; el.thinkBody.textContent=ev.message||"error";
      }
      scrollBottom();
    }
  };
}

function showFinal(el,answer,usage){
  el.fw.style.display="block"; el.fin.textContent=answer;
  el.spin.style.display="none"; el.st.textContent="Completed";
  if(usage){
    el.meta.style.display="block";
    el.meta.textContent=`${usage.elapsedMs} ms · prompt ${usage.promptTokens} tok · 生成 ${usage.generatedTokens} tok · ${usage.tokensPerSec||"?"} tok/s · ${usage.mode}`;
  }
}

async function send(){
  const q=$("input").value.trim(), key=getKey();
  if(!key){openKey();$("keyNote").textContent="请先输入或生成一个 API Key。";return;}
  if(!q)return;
  if(ctrl){ctrl.abort();ctrl=null;}
  let sess=history.find(s=>s.id===activeId);
  if(!sess){sess={id:Date.now().toString(),title:q.slice(0,24),msgs:[]};history.push(sess);activeId=sess.id;}
  if(!sess.msgs.length && $("messages").querySelector(".hero")) renderChat();
  sess.msgs.push({role:"user",text:q});
  const msg={role:"assistant",think:"",answer:undefined,usage:null,livePlaceholder:true};
  sess.msgs.push(msg); saveSessions();
  $("input").value=""; renderSess(); renderChat();

  const card=addAssistantCard(msg);
  $("sendBtn").style.display="none"; $("stopBtn").style.display="inline-block";
  ctrl=new AbortController();
  try{
    const r=await fetch("/v1/stream",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+key},body:JSON.stringify({question:q,mode:$("mode").value}),signal:ctrl.signal});
    if(!r.ok){
      let d={}; try{d=await r.json();}catch(e){}
      card.onEvent({type:"error",message:d.error||("HTTP "+r.status+(r.status===401?"（API Key 无效）":""))});
      return;
    }
    const reader=r.body.getReader(), dec=new TextDecoder(); let buf="";
    while(true){
      const {value,done}=await reader.read(); if(done)break;
      buf+=dec.decode(value,{stream:true});
      let idx;
      while((idx=buf.indexOf("\n\n"))>=0){
        const chunk=buf.slice(0,idx); buf=buf.slice(idx+2);
        const line=chunk.split("\n").find(l=>l.startsWith("data: "));
        if(line){try{card.onEvent(JSON.parse(line.slice(6)));}catch(e){}}
      }
    }
  }catch(e){
    if(e.name!=="AbortError")card.onEvent({type:"error",message:String(e)});
    else{card.el.st.textContent="Stopped";card.el.spin.style.display="none";}
  }finally{
    $("sendBtn").style.display="inline-block"; $("stopBtn").style.display="none"; ctrl=null;
    renderChat();
  }
}

function openKey(){$("keyInput").value=getKey();$("keyModal").classList.add("show");}
$("openKeyModal").onclick=openKey; $("topKeyBtn").onclick=openKey;
$("closeKeyModal").onclick=()=>$("keyModal").classList.remove("show");
$("saveKeyBtn").onclick=()=>{setKey($("keyInput").value.trim());$("keyModal").classList.remove("show");};
$("genKeyBtn").onclick=async()=>{
  $("genKeyBtn").disabled=true;
  try{
    const r=await fetch("/ui/keys",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
    const d=await r.json();
    if(!r.ok){$("keyNote").textContent="生成失败："+(d.error||r.status);return;}
    $("keyInput").value=d.api_key; setKey(d.api_key);
    $("keyNote").textContent="已生成并填入：" + d.api_key + " （请复制备份，只显示这一次）";
  }catch(e){$("keyNote").textContent="生成失败："+e;}
  finally{$("genKeyBtn").disabled=false;}
};
$("adminListBtn").onclick=async()=>{
  const k=$("keyInput").value.trim()||getKey();
  const r=await fetch("/ui/keys/list",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+k},body:"{}"});
  const d=await r.json();
  const box=$("adminKeys"); box.innerHTML="";
  if(!r.ok){box.textContent=d.error||"仅管理员可查看";return;}
  for(const item of d.keys){
    const div=document.createElement("div"); div.style.margin="4px 0";
    div.textContent=item.prefix+" · calls "+item.calls+" ";
    const btn=document.createElement("button"); btn.className="btn ghost sm"; btn.textContent="吊销";
    btn.onclick=async()=>{
      await fetch("/ui/keys/revoke",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+k},body:JSON.stringify({prefix:item.prefix})});
      btn.onclick&&$("adminListBtn").click();
    };
    div.appendChild(btn); box.appendChild(div);
  }
  if(!d.keys.length)box.textContent="暂无用户 Key";
};
$("sendBtn").onclick=send;
$("stopBtn").onclick=()=>{if(ctrl)ctrl.abort();};
$("input").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send();}});
$("newChat").onclick=()=>{if(ctrl)ctrl.abort();activeId=null;renderSess();renderChat();};

refreshKeyShort(); renderSess(); renderChat();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(fmt % args, flush=True)

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 16384:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            return {}

    def _bearer(self) -> str:
        return self.headers.get("Authorization", "").replace("Bearer ", "")

    def _is_admin(self) -> bool:
        return bool(ADMIN_KEY) and self._bearer() == ADMIN_KEY

    def do_GET(self):
        if self.path in ("/", "/ui", "/index.html"):
            self._send_html(HTML_PAGE)
        elif self.path == "/health":
            self._send(200, {"ok": True, "rss_mb": rss_mb()})
        else:
            self._send(404, {"error": "not found"})

    def _sse(self, ev):
        raw = ("data: " + json.dumps(ev, ensure_ascii=False) + "\n\n").encode("utf-8")
        try:
            self.wfile.write(raw)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            raise ClientGone() from e

    def do_POST(self):
        if self.path == "/ui/keys":
            body = self._read_json()
            try:
                key = issue_key(body.get("note", "") if isinstance(body, dict) else "")
            except RuntimeError as e:
                self._send(429, {"error": str(e)})
                return
            self._send(200, {"api_key": key, "note": "save this key; it will not be shown again"})
            return

        if self.path == "/ui/keys/list":
            if not self._is_admin():
                self._send(403, {"error": "admin key required"})
                return
            keys = load_keys()
            self._send(200, {"keys": [
                {"prefix": v.get("prefix"), "note": v.get("note"), "created_at": v.get("created_at"), "calls": v.get("calls")}
                for v in sorted(keys.values(), key=lambda x: -x.get("created_at", 0))
            ]})
            return

        if self.path == "/ui/keys/revoke":
            if not self._is_admin():
                self._send(403, {"error": "admin key required"})
                return
            prefix = (self._read_json() or {}).get("prefix", "")
            keys = load_keys()
            hit = [k for k, v in keys.items() if v.get("prefix") == prefix]
            for k in hit:
                keys.pop(k, None)
            if hit:
                save_keys(keys)
            self._send(200, {"ok": bool(hit), "revoked": len(hit)})
            return

        if self.path == "/v1/stream":
            if not valid_key(self._bearer()):
                self._send(401, {"error": "unauthorized"})
                return
            body = self._read_json()
            prompt = body.get("question", "") if isinstance(body, dict) else ""
            mode = body.get("mode", "tool") if isinstance(body, dict) else "tool"
            if not isinstance(prompt, str) or not prompt.strip():
                self._send(400, {"error": "question required"})
                return
            self.protocol_version = "HTTP/1.0"
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                with _lock:
                    run_inference(prompt, mode, emit=self._sse)
            except ClientGone:
                print("client disconnected during stream", flush=True)
            except Exception as e:
                print("stream error:", repr(e), flush=True)
                try:
                    self._sse({"type": "error", "message": str(e)[:200]})
                except Exception:
                    pass
            return

        if self.path in ("/v1/solve", "/v1/chat/completions"):
            if not valid_key(self._bearer()):
                self._send(401, {"error": "unauthorized"})
                return
            body = self._read_json()
            prompt = body.get("question", "") if isinstance(body, dict) else ""
            mode = body.get("mode", "tool") if isinstance(body, dict) else "tool"
            if not isinstance(prompt, str) or not prompt.strip():
                self._send(400, {"error": "question required"})
                return
            final = {}
            def capture(ev):
                if ev.get("type") == "final":
                    final.update(ev)
            try:
                with _lock:
                    run_inference(prompt, mode, emit=capture)
            except Exception as e:
                print("error:", repr(e), flush=True)
                self._send(500, {"error": "inference failed"})
                return
            self._send(200, {"ok": True, "answer": final.get("answer"), "trace": final.get("trace"), "usage": final.get("usage")})
            return

        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    init()
    print("listening on", PORT, flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
