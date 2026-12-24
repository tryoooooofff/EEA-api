"""Minimal Enzonic Python inference API for EEA ONNX models.

Endpoints: GET /health, POST /v1/solve (Authorization: Bearer API_KEY).
Env: PORT, API_KEY, MODEL_PATH, TOKENIZER_PATH, MAX_NEW_TOKENS, CTX_LEN, BOS_ID, EOS_ID
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

PORT = int(os.environ.get("PORT", "3000"))
API_KEY = os.environ.get("API_KEY", "")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(HERE, "model.onnx"))
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", os.path.join(HERE, "spm.model"))
MODEL_URL = os.environ.get("MODEL_URL", "https://github.com/tryoooooofff/EEA-api/releases/download/v1/model.onnx")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))
CTX_LEN = int(os.environ.get("CTX_LEN", "512"))
BOS_ID = int(os.environ.get("BOS_ID", "3"))
EOS_ID = int(os.environ.get("EOS_ID", "4"))

_lock = threading.Lock()
_session = None
_sp = None

HTML_PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EEA API Playground</title>
<style>
:root{color-scheme:dark}
body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:#0f1115;color:#e6e6e6;display:flex;justify-content:center;padding:32px 16px}
main{width:min(760px,100%)}
h1{font-size:20px;margin:0 0 4px}
p.sub{color:#8b93a1;margin:0 0 20px;font-size:13px}
label{display:block;font-size:13px;color:#aab2c0;margin:14px 0 6px}
input,textarea{width:100%;box-sizing:border-box;background:#171a21;color:#e6e6e6;border:1px solid #2a2f3a;border-radius:8px;padding:10px 12px;font-size:14px;font-family:inherit}
textarea{min-height:96px;resize:vertical}
.row{display:flex;gap:10px;align-items:center;margin-top:16px;flex-wrap:wrap}
button{background:#3b82f6;color:#fff;border:0;border-radius:8px;padding:10px 18px;font-size:14px;cursor:pointer}
button:disabled{opacity:.5;cursor:wait}
button.ghost{background:#222733;color:#cbd5e1}
pre{background:#12151b;border:1px solid #2a2f3a;border-radius:8px;padding:12px;white-space:pre-wrap;word-break:break-word;font-size:13px;min-height:60px;margin-top:16px}
.pill{font-size:12px;padding:3px 9px;border-radius:999px;background:#1b2330;color:#93c5fd}
.meta{color:#8b93a1;font-size:12px;margin-top:6px}
</style></head><body><main>
<h1>EEA API Playground</h1>
<p class="sub">调用 <code>POST /v1/solve</code> · 模型：EEA 20M int8 ONNX</p>
<label for="key">API Key</label>
<input id="key" type="password" placeholder="输入 API_KEY" autocomplete="off">
<label for="q">问题</label>
<textarea id="q" placeholder="例如：Solve 3x+5=20">Solve 3x+5=20</textarea>
<div class="row">
  <button id="send">发送</button>
  <button id="clear" class="ghost">清空结果</button>
  <span id="status" class="pill">未请求</span>
</div>
<pre id="out">结果会显示在这里</pre>
<div id="meta" class="meta"></div>
</main>
<script>
const $=id=>document.getElementById(id);
$("key").value=localStorage.getItem("eea_key")||"";
$("key").addEventListener("change",()=>localStorage.setItem("eea_key",$("key").value));
async function send(){
  const key=$("key").value.trim(), q=$("q").value.trim();
  if(!key){alert("请输入 API Key");return;}
  if(!q){alert("请输入问题");return;}
  $("send").disabled=true; $("status").textContent="请求中...";
  const t0=performance.now();
  try{
    const r=await fetch("/v1/solve",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+key},body:JSON.stringify({question:q})});
    const data=await r.json();
    const ms=Math.round(performance.now()-t0);
    $("status").textContent=r.ok?"HTTP "+r.status:"HTTP "+r.status+" 错误";
    $("out").textContent=JSON.stringify(data,null,2);
    $("meta").textContent="耗时 "+ms+" ms"+(data.usage?" · prompt "+data.usage.promptTokens+" tok · 生成 "+data.usage.generatedTokens+" tok":"");
  }catch(e){
    $("status").textContent="网络错误"; $("out").textContent=String(e);
  }finally{$("send").disabled=false;}
}
$("send").onclick=send;
$("clear").onclick=()=>{$("out").textContent="结果会显示在这里";$("meta").textContent="";$("status").textContent="未请求";};
$("q").addEventListener("keydown",e=>{if((e.metaKey||e.ctrlKey)&&e.key==="Enter")send();});
</script></body></html>"""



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
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError("model not found: " + MODEL_PATH)
    if not os.path.exists(TOKENIZER_PATH):
        raise RuntimeError("tokenizer not found: " + TOKENIZER_PATH)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    _session = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
    _sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)
    print("model loaded:", MODEL_PATH, "inputs:", [i.name for i in _session.get_inputs()], flush=True)


def generate(prompt: str):
    prompt_ids = list(_sp.encode(prompt))
    ids = [BOS_ID] + prompt_ids
    if len(ids) <= 1:
        raise ValueError("empty prompt")
    input_name = _session.get_inputs()[0].name
    max_new = min(MAX_NEW_TOKENS, max(1, CTX_LEN - len(ids)))
    for _ in range(max_new):
        arr = np.array([ids], dtype=np.int64)
        out = _session.run(None, {input_name: arr})[0]
        logits = out[0, -1, :]
        best = int(np.argmax(logits))
        if best == EOS_ID:
            break
        ids.append(best)
    gen_ids = ids[len(prompt_ids) + 1:]
    return {"text": _sp.decode_ids(gen_ids), "promptTokens": len(prompt_ids), "generatedTokens": len(gen_ids)}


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

    def do_GET(self):
        if self.path in ("/", "/ui", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            rss_mb = None
            try:
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            rss_mb = int(line.split()[1]) // 1024
                            break
            except OSError:
                pass
            self._send(200, {"ok": True, "rss_mb": rss_mb})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/solve", "/v1/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        if API_KEY and self.headers.get("Authorization", "") != "Bearer " + API_KEY:
            self._send(401, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 16384:
                raise ValueError("bad body")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if isinstance(body.get("question"), str):
                prompt = body["question"]
            elif isinstance(body.get("messages"), list):
                prompt = "\n".join(f"{m.get('role','user')}: {m.get('content','')}" for m in body["messages"]) + "\nassistant:"
            else:
                self._send(400, {"error": "question or messages required"})
                return
            with _lock:
                result = generate(prompt)
            self._send(200, {"ok": True, "answer": result["text"], "usage": result})
        except Exception as e:
            print("error:", repr(e), flush=True)
            self._send(500, {"error": "inference failed"})


if __name__ == "__main__":
    init()
    print("listening on", PORT, flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
