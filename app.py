"""EEA-lite web UI + ONNX inference API with per-user API keys.

Routes:
  GET  / or /ui          -> EEA Studio-style Problem Solver web UI
  GET  /health           -> health + rss
  POST /v1/solve         -> inference (Bearer user key or admin API_KEY)
  POST /ui/keys          -> generate a user API key (open, rate-limited & capped)
  POST /ui/keys/list     -> list keys metadata (admin API_KEY only)
  POST /ui/keys/revoke   -> revoke by key prefix (admin API_KEY only)
"""
import ast
import hashlib
import operator
import re
import json
import os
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
MODEL_URL = os.environ.get("MODEL_URL", "https://github.com/tryoooooofff/EEA-api/releases/download/v1/model.onnx")
KEYS_PATH = os.environ.get("KEYS_PATH", os.path.join(HERE, "keys.json"))
MAX_KEYS = int(os.environ.get("MAX_USER_KEYS", "100"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))
CTX_LEN = int(os.environ.get("CTX_LEN", "512"))
BOS_ID = int(os.environ.get("BOS_ID", "3"))
EOS_ID = int(os.environ.get("EOS_ID", "4"))

_lock = threading.Lock()
_session = None
_sp = None
_last_issue = 0.0

INSTRUCTION = (" Read the problem. On separate lines write Known, Goal, Plan, and Expression. "
               "Use +, -, *, / and parentheses for Expression.")
_Bin = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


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
    return (f"用户：{question}{INSTRUCTION}\n助手：" if zh else f"User: {question}{INSTRUCTION}\nAssistant:")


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
        keys[sha(key)] = {
            "prefix": key[:14] + "...",
            "note": note[:60],
            "created_at": int(now),
            "calls": 0,
            "last_used": 0,
        }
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


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    import urllib.request
    tmp = MODEL_PATH + ".tmp"
    print("downloading model from", MODEL_URL, flush=True)
    urllib.request.urlretrieve(MODEL_URL, tmp)
    os.replace(tmp, MODEL_PATH)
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


def generate(prompt: str, mode: str = "tool"):
    full_prompt = build_prompt(prompt, mode)
    prompt_ids = list(_sp.encode(full_prompt))
    ids = [BOS_ID] + prompt_ids
    if len(ids) <= 1:
        raise ValueError("empty prompt")
    input_name = _session.get_inputs()[0].name
    limit = MAX_NEW_TOKENS if mode == "raw" else min(MAX_NEW_TOKENS, 96)
    max_new = min(limit, max(1, CTX_LEN - len(ids)))
    t0 = time.time()
    for _ in range(max_new):
        arr = np.array([ids], dtype=np.int64)
        out = _session.run(None, {input_name: arr})[0]
        logits = out[0, -1, :]
        best = int(np.argmax(logits))
        if best == EOS_ID:
            break
        ids.append(best)
    gen_ids = ids[len(prompt_ids) + 1:]
    raw = _sp.decode_ids(gen_ids)
    elapsed_ms = int((time.time() - t0) * 1000)
    usage = {"promptTokens": len(prompt_ids), "generatedTokens": len(gen_ids), "elapsedMs": elapsed_ms, "mode": mode}

    if mode == "raw":
        return {"answer": raw, "raw": raw, "trace": None, "usage": usage}

    fields = {}
    for line in raw.splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        if k in ("Known", "Goal", "Plan", "Expression") and v.strip() and k not in fields:
            fields[k] = v.strip()
    expr = fields.get("Expression")
    tool_ok, tool_res, tool_err = False, None, None
    if expr:
        try:
            tool_ok = True
            tool_res = safe_calc(expr)
        except Exception as e:
            tool_err = str(e)[:120]
    if tool_ok:
        answer = str(tool_res)
    else:
        answer = raw.strip()[:300] or "(no output)"
    return {
        "answer": answer,
        "raw": raw,
        "trace": {"fields": fields, "expression": expr, "tool_result": tool_res, "tool_error": tool_err},
        "usage": usage,
    }


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


HTML_PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EAA Studio · Problem Solver</title>
<style>
:root{color-scheme:dark;--bg:#0b0e14;--panel:#131722;--border:#252c3b;--muted:#8b96a8;--accent:#3b82f6;--ok:#34d399;--err:#f87171}
*{box-sizing:border-box}
body{margin:0;font-family:Inter,system-ui,-apple-system,"PingFang SC",sans-serif;background:var(--bg);color:#e6eaf2;display:flex;min-height:100vh}
aside{width:220px;background:#0e121b;border-right:1px solid var(--border);padding:22px 16px;flex-shrink:0}
.brand{font-weight:700;font-size:16px;letter-spacing:.4px;margin-bottom:4px}
.sub{font-size:11px;color:var(--muted);margin-bottom:26px}
.nav{padding:9px 12px;border-radius:8px;font-size:13px;color:var(--muted);margin-bottom:4px}
.nav.active{background:#1d2842;color:#dbe7ff}
main{flex:1;padding:28px;max-width:980px;margin:0 auto;width:100%}
h1{font-size:20px;margin:0 0 6px}
.lead{color:var(--muted);font-size:13px;margin:0 0 20px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:18px;margin-bottom:16px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
select,input,textarea{background:#0d111a;color:#e6eaf2;border:1px solid var(--border);border-radius:8px;padding:10px 12px;font-size:14px;font-family:inherit;width:100%}
textarea{min-height:88px;resize:vertical}
label{display:block;font-size:12px;color:var(--muted);margin-bottom:6px}
button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:10px 18px;font-size:14px;font-weight:500;cursor:pointer}
button:disabled{opacity:.5;cursor:wait}
button.sec{background:#1e2535;color:#cdd6e4}
.chip{background:#192131;border:1px solid var(--border);color:#b9c6dc;border-radius:999px;padding:5px 11px;font-size:12px;cursor:pointer}
.status{font-size:12px;padding:3px 10px;border-radius:999px;background:#1b2636;color:#93c5fd}
.status.ok{color:var(--ok)}.status.err{color:var(--err)}
pre{background:#0c1018;border:1px solid var(--border);border-radius:8px;padding:12px;white-space:pre-wrap;word-break:break-word;font-size:13px;margin:10px 0 0}
.meta{font-size:12px;color:var(--muted);margin-top:8px}
.klist{font-size:12px;color:#b8c4d8;max-height:180px;overflow:auto}
</style></head><body>
<aside>
  <div class="brand">EAA Studio</div>
  <div class="sub">Experience-Adaptive Agent</div>
  <div class="nav active">Problem Solver</div>
  <div class="nav">API Keys</div>
</aside>
<main>
  <h1>Problem Solver</h1>
  <p class="lead">EEA ONNX Inference · 当前为 20M 冒烟模型 · 实验性界面</p>

  <div class="card">
    <label>你的 API Key</label>
    <div class="row">
      <input id="key" type="password" placeholder="输入 API Key，或点击生成一个" style="flex:1;min-width:220px">
      <button id="genBtn" class="sec">生成我的 Key</button>
    </div>
    <div id="keyMsg" class="meta">Key 会保存在此浏览器本地。生成的 Key 只显示一次，请复制保存。</div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:10px">
      <span class="status">Preset examples</span>
      <button class="chip" data-q="Solve (24 * 7) + 18">Arithmetic</button>
      <button class="chip" data-q="What is 12 + 7?">12 + 7</button>
      <button class="chip" data-q="Solve 3x+5=20">Algebra 3x+5=20</button>
      <button class="chip" data-q="A shop has 116 apples. It receives 21 more and sells 12. How many remain?">Word problem</button>
    </div>
    <label>Question</label>
    <textarea id="q">Solve (24 * 7) + 18</textarea>
    <div class="row" style="margin-top:10px"><label style="margin:0">Mode</label><select id="mode" style="width:auto"><option value="tool">Tool (结构化 + 计算器)</option><option value="raw">Raw (裸提示)</option></select></div>
    <div class="row" style="margin-top:12px">
      <button id="run">Run</button>
      <span id="status" class="status">idle</span>
    </div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between">
      <span style="font-size:13px;font-weight:600">Result</span>
      <span id="meta" class="meta"></span>
    </div>
    <div id="answer" style="font-size:16px;color:#dbe7ff;background:#101a2b;border:1px solid #22334f;padding:12px;border-radius:8px;margin-top:10px">—</div>
    <pre id="out">运行后显示完整 JSON</pre>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between">
      <span style="font-size:13px;font-weight:600">管理员：Key 管理（填入管理 API_KEY 后可查看/吊销）</span>
      <button id="listKeys" class="sec">刷新列表</button>
    </div>
    <div id="keyList" class="klist meta">—</div>
  </div>
</main>
<script>
const $=id=>document.getElementById(id);
$("key").value=localStorage.getItem("eea_user_key")||"";
$("key").addEventListener("change",()=>{localStorage.setItem("eea_user_key",$("key").value);});
document.querySelectorAll(".chip").forEach(b=>b.onclick=()=>{$("q").value=b.dataset.q;});

$("genBtn").onclick=async()=>{
  $("genBtn").disabled=true;
  try{
    const r=await fetch("/ui/keys",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
    const d=await r.json();
    if(!r.ok){$("keyMsg").textContent="生成失败："+(d.error||r.status);return;}
    $("key").value=d.api_key; localStorage.setItem("eea_user_key",d.api_key);
    $("keyMsg").textContent="已生成 Key（已填入上方并保存在本地浏览器）。请立即复制备份："+d.api_key;
  }catch(e){$("keyMsg").textContent="生成失败："+e;}
  finally{$("genBtn").disabled=false;}
};

$("run").onclick=async()=>{
  const key=$("key").value.trim(), q=$("q").value.trim();
  if(!key){$("status").textContent="需要 API Key";$("status").className="status err";return;}
  $("run").disabled=true; $("status").textContent="运行中…"; $("status").className="status";
  try{
    const r=await fetch("/v1/solve",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+key},body:JSON.stringify({question:q, mode:$("mode").value})});
    const d=await r.json();
    $("status").textContent="HTTP "+r.status; $("status").className="status "+(r.ok?"ok":"err");
    $("answer").textContent=r.ok?(d.answer||"(空)"):(d.error||"错误");
    $("out").textContent=JSON.stringify(d,null,2);
    const u=d.usage||{};
    $("meta").textContent=u.elapsedMs!==undefined?("耗时 "+u.elapsedMs+" ms · prompt "+u.promptTokens+" tok · 生成 "+u.generatedTokens+" tok"):"";
  }catch(e){$("status").textContent="网络错误";$("status").className="status err";$("out").textContent=String(e);}
  finally{$("run").disabled=false;}
};

$("listKeys").onclick=async()=>{
  const k=$("key").value.trim();
  const r=await fetch("/ui/keys/list",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+k},body:"{}"});
  const d=await r.json();
  $("keyList").innerHTML="";
  if(!r.ok){$("keyList").textContent=d.error||"仅管理员可查看";return;}
  for(const item of d.keys){
    const div=document.createElement("div"); div.style.margin="4px 0";
    div.textContent=item.prefix+" · calls "+item.calls+" · ";
    const btn=document.createElement("button");
    btn.className="sec"; btn.style.padding="2px 8px"; btn.style.fontSize="12px"; btn.textContent="Revoke";
    btn.onclick=async()=>{
      const rr=await fetch("/ui/keys/revoke",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+k},body:JSON.stringify({prefix:item.prefix})});
      const dd=await rr.json(); div.textContent+=dd.ok?"已吊销":"吊销失败";
    };
    div.appendChild(btn); $("keyList").appendChild(div);
  }
  if(d.keys.length===0)$("keyList").textContent="暂无用户生成的 Key";
};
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

    def do_GET(self):
        if self.path in ("/", "/ui", "/index.html"):
            self._send_html(HTML_PAGE)
        elif self.path == "/health":
            self._send(200, {"ok": True, "rss_mb": rss_mb()})
        else:
            self._send(404, {"error": "not found"})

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
            body = self._read_json()
            prefix = (body or {}).get("prefix", "")
            keys = load_keys()
            hit = [k for k, v in keys.items() if v.get("prefix") == prefix]
            for k in hit:
                keys.pop(k, None)
            if hit:
                save_keys(keys)
            self._send(200, {"ok": bool(hit), "revoked": len(hit)})
            return
        if self.path not in ("/v1/solve", "/v1/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        key = self.headers.get("Authorization", "").replace("Bearer ", "")
        if not valid_key(key):
            self._send(401, {"error": "unauthorized"})
            return
        try:
            body = self._read_json()
            if not isinstance(body, dict):
                raise ValueError("bad json")
            if isinstance(body.get("question"), str):
                prompt = body["question"]
            elif isinstance(body.get("messages"), list):
                prompt = "\n".join(f"{m.get('role','user')}: {m.get('content','')}" for m in body["messages"]) + "\nassistant:"
            else:
                self._send(400, {"error": "question or messages required"})
                return
            with _lock:
                mode = str(body.get("mode", "tool"))
            result = generate(prompt, mode if mode in ("tool", "raw") else "tool")
            self._send(200, {"ok": True, "answer": result["answer"], "trace": result["trace"], "raw": result["raw"], "usage": result["usage"]})
        except Exception as e:
            print("error:", repr(e), flush=True)
            self._send(500, {"error": "inference failed"})

    def _is_admin(self) -> bool:
        return bool(ADMIN_KEY) and self.headers.get("Authorization", "") == "Bearer " + ADMIN_KEY

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 16384:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            return {}


if __name__ == "__main__":
    init()
    print("listening on", PORT, flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
