# EEA-api (deploy repo)

Public deploy repo for **NLA-v2.1-Pro** (95M v2 self-correcting math model, int8 ONNX) served by `app.py`.

## What is here
- `app.py` — Python HTTP server (`ThreadingHTTPServer`): EEA Studio web UI + SSE streaming + `/v1/solve` JSON API, user API keys (`sk-eea-...`, SHA256 hashed in `keys.json`), multi-model hot-switch manager.
- `requirements.txt` — `onnxruntime`, `sentencepiece`, `numpy` (CPU int8 inference).
- `spm.model` — SentencePiece tokenizer (32k vocab).
- Release `v95m-v2` (`model95m.onnx`, 173.4 MB) — **NLA-v2.1-Pro** (95M) int8 weights, cached via `model95m_v2.onnx.source`.
- Release `v30m-flash` (`model30m.onnx`, 70.0 MB) — **NLA-Flash-1.0** (30M distilled student) int8 weights, cached via `model30m.onnx.source`.
- Switch models at runtime via the UI dropdown or `POST /v1/models/select`; switching unloads the old ONNX session (GC + `malloc_trim`) before loading the new one.

## Runtime settings (Enzonic)
- Language/runtime: Python 3.11
- Build / Install: `pip install -r requirements.txt`
- Start: `python app.py` (or `python /app/app.py` — always runs latest `app.py` pulled from this repo)
- Port: `PORT` (default `3000`)
- Memory budget: 512 MB RAM (95M int8 RSS ~410 MB; 30M future model lower)
- Required env:
  - `API_KEY` — **set to a strong admin secret** (do not leave `CHANGE_ME`).
- Optional env:
  - `MODEL_URL` — default `https://github.com/tryoooooofff/EEA-api/releases/download/v95m-v2/model95m.onnx`. **If `MODEL_URL` is set in the Enzonic panel, make sure it points to `v95m-v2` (or unset it to use the default).**
  - `DEFAULT_MODEL_ID` — default `95m-v2`.
  - `MODEL_SWITCH_ADMIN_ONLY` — set `1` to restrict model switching to the admin key.

## API
- `GET /` — Studio UI (select model `NLA-v2.1-Pro`, generate `sk-eea-` user key, stream attempts + calculator verification)
- `GET /health` — `{"ok": true, "rss_mb": ..., "active_model": "95m-v2"}`
- `GET /v1/models` — list registered models and which one is active
- `POST /v1/models/select` — `{"model_id": "95m-v2"}`; drains running inference, unloads old ONNX session, calls GC + `malloc_trim(0)` to release RAM, then loads the new model (auto-rollback on failure)
- `POST /v1/solve` — `{"question": "...", "mode": "v2"}` (`Authorization: Bearer <key>`); optional `model_id` switches before inference

### Inference policy (v2)
Answer is computed by the **calculator from `Expression`** (`safe_calc`), ignoring the model's weaker mental-arithmetic `Answer:` line. If Round 1 produces no computable `Expression`, the server automatically runs Round 2 with tool feedback. Pure arithmetic like `1+2=?` goes straight to the calculator.

## L-series (in training prep)

[`l_series/`](l_series/README.md) contains step-1 pretraining for **L0.2B-v1**, a ~200M pure-language (dialogue-oriented) model: 18B-token mixed corpus prep (Chinese Wikipedia + OpenCSG Chinese FineWeb-Edu / Kaggle FineWeb-Edu GPT-2 shards / Stack-Edu code) and a Kaggle 2×T4 training script with periodic `.pt` checkpointing and exact resume. It is **not** wired into `app.py` serving yet; integration follows once a first checkpoint is trained and exported to ONNX.
