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
        if self.path == "/health":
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
