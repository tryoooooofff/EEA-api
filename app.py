"""EEA Studio Web UI (v2 post-train: condition extraction + tool verify + self-correction) + ONNX API.

Routes:
  GET  / or /ui            -> EEA Studio web UI (multi-attempt + verify visualization)
  GET  /health             -> health + rss
  POST /v1/stream          -> SSE stream (stage/round_start/delta/verify/tool_result/final)
  POST /v1/solve           -> non-streaming inference (also /v1/chat/completions)
  POST /ui/keys            -> generate user API key (sk-eea-...)
  POST /ui/keys/list       -> list keys metadata (admin)
  POST /ui/keys/revoke     -> revoke key by prefix (admin)
"""
import ast
import atexit
import copy
import ctypes
import gc
import importlib
import itertools
import hashlib
import json
import operator
import os
import re
import secrets
import select
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

def _load_dotenv(path: str) -> None:
    """Load KEY=VALUE lines from local .env (never overrides real env vars, never logs values)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].lstrip()
                k, _, v = line.partition("=")
                k, v = k.strip(), v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                if k and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass


_load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

PORT = int(os.environ.get("PORT", "3000"))
ADMIN_KEY = os.environ.get("API_KEY", "")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", HERE)
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", os.path.join(HERE, "spm.model"))
MODEL_PATH = os.path.join(MODEL_DIR, os.environ.get("MODEL_FILE", "95m-s5.onnx"))
MODEL_URL = os.environ.get("MODEL_URL", "https://github.com/tryoooooofff/EEA-api/releases/download/v95m-s5/model95m.onnx")
KEYS_PATH = os.environ.get("KEYS_PATH", os.path.join(HERE, "keys.json"))
STATS_PATH = os.environ.get("USAGE_STATS_PATH", os.path.join(HERE, "user_stats.json"))
MAX_KEYS = int(os.environ.get("MAX_USER_KEYS", "100"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))
MAX_NEW_TOKENS_CAP = int(os.environ.get("MAX_NEW_TOKENS_CAP", "128"))
CTX_LEN = int(os.environ.get("CTX_LEN", "512"))
BOS_ID = int(os.environ.get("BOS_ID", "3"))
EOS_ID = int(os.environ.get("EOS_ID", "4"))
MODEL_CATALOG_PATH = os.environ.get("MODEL_CATALOG_PATH", os.path.join(HERE, "models.json"))
ALLOW_MODEL_SWITCH = os.environ.get("ALLOW_MODEL_SWITCH", "1") == "1"
MODEL_SWITCH_ADMIN_ONLY = os.environ.get("MODEL_SWITCH_ADMIN_ONLY", "0") == "1"
MODEL_SWITCH_COOLDOWN = float(os.environ.get("MODEL_SWITCH_COOLDOWN", "3"))

# Built-in model registry. Old Flash models removed; active default is Python+SymPy M0.1 pilot.
DEFAULT_MODEL_CATALOG = {
    "m01-pilot": {
        "label": "NLA-M0.1-flash-preview (20M)",
        "url": "https://github.com/tryoooooofff/EEA-api/releases/download/nla-m01-pilot-ah/m01_model_int8.onnx",
        "file": "m01_ah_model_int8.onnx",
        "tokenizer_url": "https://github.com/tryoooooofff/EEA-api/releases/download/nla-m01-pilot-ah/tokenizer.json",
        "tokenizer_file": "m01_tokenizer.json",
        "profile": "m01",
        "m01_prompt_mode": os.environ.get("M01_TOOL_PROMPT_MODE", "tool"),
        "max_new_tokens": 192,
        "ctx_len": 512,
    },
    "m01-interleave": {
        "label": "NLA-M0.1-Interleave (20M)",
        "url": "https://github.com/tryoooooofff/EEA-api/releases/download/nla-m01-pilot-interleave-cot/m01_model_int8.onnx",
        "file": "m01_interleave_model_int8.onnx",
        "tokenizer_url": "https://github.com/tryoooooofff/EEA-api/releases/download/nla-m01-pilot-interleave-cot/tokenizer.json",
        "tokenizer_file": "m01_interleave_tokenizer.json",
        "profile": "m01",
        "m01_prompt_mode": "interleave",
        "m01_ctx_tokens": 1024,
        "m01_step_max_new": 224,
        "m01_max_tool_calls": 6,
        "max_new_tokens": 224,
        "ctx_len": 1024,
    },
    "95m-v2": {
        "label": "NLA-v2.3-Pro (95M)",
        "url": "https://github.com/tryoooooofff/EEA-api/releases/download/v95m-s5/model95m.onnx",
        "file": "95m-s5.onnx",
        "profile": "v2",
        "max_new_tokens": 224,
        "ctx_len": 640,
    },
    "95m-s9": {
        "label": "NLA-v2.4-Pro (95M)",
        "url": "https://github.com/tryoooooofff/EEA-api/releases/download/v95m-s9/model95m.onnx",
        "file": "95m-s9.onnx",
        "profile": "v2",
        "max_new_tokens": 224,
        "ctx_len": 640,
    },
}

# Retired Flash slots redirect to M0.1 so stale DEFAULT_MODEL_ID / client requests never load Flash.
LEGACY_FLASH_TO_M01 = {"95m-s7": "m01-pilot", "30m-flash": "m01-pilot"}

_lock = threading.Lock()  # serializes inference AND model switches -> never two models in RAM at once
_session = None
_sp = None
_active_model_id = os.environ.get("DEFAULT_MODEL_ID", "m01-pilot")
if _active_model_id in LEGACY_FLASH_TO_M01:
    _active_model_id = LEGACY_FLASH_TO_M01[_active_model_id]
_loaded_model_id = None
_last_switch_ts = 0.0
_last_issue = 0.0
_stats_lock = threading.Lock()

# ---------------- MariaDB persistence (Enzonic Databases) ----------------
# Credentials come ONLY from environment variables or a local .env file (never committed).
def _db_config():
    cfg = {
        "host": os.environ.get("DB_HOST") or os.environ.get("MYSQL_HOST") or "us.cloud.enzonic.com",
        "port": int(os.environ.get("DB_PORT") or os.environ.get("MYSQL_PORT") or "25726"),
        "user": os.environ.get("DB_USER") or os.environ.get("DB_USERNAME") or os.environ.get("MYSQL_USER") or "",
        "password": os.environ.get("DB_PASSWORD") or os.environ.get("MYSQL_PASSWORD") or "",
        "database": os.environ.get("DB_NAME") or os.environ.get("DB_DATABASE") or os.environ.get("MYSQL_DATABASE") or "",
    }
    url = os.environ.get("DATABASE_URL") or ""
    if url.startswith(("mysql://", "mariadb://")):
        try:
            from urllib.parse import urlsplit, unquote
            u = urlsplit(url)
            cfg["host"] = u.hostname or cfg["host"]
            cfg["port"] = u.port or 3306
            cfg["user"] = unquote(u.username or "") or cfg["user"]
            cfg["password"] = unquote(u.password or "") or cfg["password"]
            cfg["database"] = (u.path or "").lstrip("/") or cfg["database"]
        except Exception:
            pass
    return cfg


DB_CFG = _db_config()
DB_ENABLED = (os.environ.get("DB_ENABLED", "1") != "0") and bool(
    DB_CFG["user"] and DB_CFG["password"] and DB_CFG["database"]
)

_DB_TLS = threading.local()
_DB_STATE = {"ready": False, "init_started": False, "disabled_until": 0.0, "last_error": None,
             "migrated_keys": 0, "migrated_stats": 0, "connected_at": None}
_pymysql = None
_pymysql_lock = threading.Lock()


def _get_pymysql():
    global _pymysql
    if _pymysql is not None:
        return _pymysql
    with _pymysql_lock:
        if _pymysql is not None:
            return _pymysql
        try:
            import pymysql as _pm
        except ImportError:
            import subprocess, sys
            print("PyMySQL not found, installing into runtime...", flush=True)
            for extra in ([], ["--user"], ["--break-system-packages"]):
                try:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "PyMySQL"] + extra,
                                          timeout=180)
                    break
                except Exception as e:
                    print("pip PyMySQL attempt failed:", repr(e)[:120], flush=True)
            import importlib, site
            importlib.invalidate_caches()
            try:
                site.main()
            except Exception:
                pass
            import pymysql as _pm
        _pymysql = _pm
        return _pm


DB_DDL = [
    """CREATE TABLE IF NOT EXISTS users (
        id INT AUTO_INCREMENT PRIMARY KEY,
        username VARCHAR(64) NOT NULL UNIQUE,
        password_hash VARCHAR(200) NOT NULL,
        created_at INT NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS sessions (
        token_hash CHAR(64) PRIMARY KEY,
        user_id INT NOT NULL,
        created_at INT NOT NULL,
        expires_at INT NOT NULL,
        KEY idx_sessions_user (user_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS user_settings (
        owner_key VARCHAR(80) PRIMARY KEY,
        settings_json MEDIUMTEXT NOT NULL,
        updated_at INT NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS api_keys (
        key_hash CHAR(64) PRIMARY KEY,
        user_id INT NULL,
        prefix VARCHAR(40) NOT NULL,
        note VARCHAR(120) NOT NULL DEFAULT '',
        created_at INT NOT NULL,
        calls INT NOT NULL DEFAULT 0,
        last_used INT NOT NULL DEFAULT 0,
        revoked TINYINT NOT NULL DEFAULT 0,
        KEY idx_api_keys_user (user_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS usage_stats (
        key_hash CHAR(64) PRIMARY KEY,
        model_calls BIGINT NOT NULL DEFAULT 0,
        total_tokens BIGINT NOT NULL DEFAULT 0,
        completed_tasks BIGINT NOT NULL DEFAULT 0,
        created_at INT NOT NULL DEFAULT 0,
        last_used INT NOT NULL DEFAULT 0
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
    """CREATE TABLE IF NOT EXISTS _eea_meta (
        k VARCHAR(64) PRIMARY KEY,
        v VARCHAR(255) NOT NULL DEFAULT ''
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
]


class DbUnavailable(Exception):
    pass


def _db_conn(force_new=False):
    pm = _get_pymysql()
    now = time.time()
    if not force_new and time.time() < _DB_STATE["disabled_until"]:
        raise DbUnavailable("circuit breaker open")
    c = getattr(_DB_TLS, "conn", None) if not force_new else None
    if c is not None:
        try:
            c.ping(reconnect=True)
            return c
        except Exception:
            try:
                c.close()
            except Exception:
                pass
            _DB_TLS.conn = None
    try:
        c = pm.connect(host=DB_CFG["host"], port=DB_CFG["port"], user=DB_CFG["user"],
                       password=DB_CFG["password"], database=DB_CFG["database"],
                       charset="utf8mb4", autocommit=True, connect_timeout=4,
                       read_timeout=6, write_timeout=6, cursorclass=pm.cursors.DictCursor)
        _DB_TLS.conn = c
        _DB_STATE["disabled_until"] = 0.0
        return c
    except Exception as e:
        _DB_STATE["last_error"] = (type(e).__name__ + ": " + str(e)[:120])[:140]
        raise


def _db_run(sql, args=(), fetch=None, many=None):
    """Run one SQL statement. IntegrityError propagates without tripping breaker."""
    pm = _get_pymysql()
    last_err = None
    for attempt in (0, 1):
        try:
            c = _db_conn(force_new=(attempt == 1))
            cur = c.cursor()
            try:
                if many is not None:
                    cur.executemany(sql, many)
                    return cur.rowcount
                cur.execute(sql, args)
                if fetch == "one":
                    return cur.fetchone()
                if fetch == "all":
                    return cur.fetchall()
                return cur.rowcount
            finally:
                cur.close()
        except Exception as e:
            last_err = e
            is_integrity = isinstance(e, getattr(getattr(pm, "err", None), "IntegrityError", ()))
            try:
                if getattr(_DB_TLS, "conn", None) is not None:
                    _DB_TLS.conn.close()
            except Exception:
                pass
            _DB_TLS.conn = None
            if is_integrity:
                raise
            _DB_STATE["last_error"] = (type(e).__name__ + ": " + str(e)[:120])[:140]
            if attempt == 1:
                _DB_STATE["disabled_until"] = time.time() + 20
                raise DbUnavailable(str(e)[:140]) from e
    raise DbUnavailable(str(last_err)[:140])


def db_ready() -> bool:
    return bool(DB_ENABLED and _DB_STATE["ready"] and time.time() >= _DB_STATE["disabled_until"])


def db_health() -> dict:
    return {"enabled": DB_ENABLED, "connected": db_ready(),
            "host": DB_CFG["host"] if DB_ENABLED else None,
            "port": DB_CFG["port"] if DB_ENABLED else None,
            "migrated_keys": _DB_STATE["migrated_keys"],
            "migrated_stats": _DB_STATE["migrated_stats"],
            "last_error": None if db_ready() else _DB_STATE["last_error"]}


def migrate_local_to_db() -> tuple:
    """Idempotently push local keys.json and user_stats.json into MariaDB.

    Uses GREATEST() on numeric counters and never overwrites revoked flags, so running
    on every startup/redeploy NEVER double-counts usage and NEVER un-revokes a key.
    """
    nk = ns = 0
    keys = load_keys()
    rows = []
    now = int(time.time())
    for kh, v in keys.items():
        if not isinstance(v, dict) or not kh:
            continue
        rows.append((kh[:64], None, str(v.get("prefix") or kh[:12])[:40], str(v.get("note") or "")[:120],
                     int(v.get("created_at") or now), int(v.get("calls") or 0), int(v.get("last_used") or 0)))
    for i in range(0, len(rows), 200):
        chunk = rows[i:i + 200]
        _db_run("""INSERT INTO api_keys (key_hash, user_id, prefix, note, created_at, calls, last_used, revoked)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,0)
                   ON DUPLICATE KEY UPDATE calls=GREATEST(calls, VALUES(calls)),
                       last_used=GREATEST(last_used, VALUES(last_used))""", many=chunk)
        nk += len(chunk)
    stats = load_stats()
    srows = []
    for kh, r in stats.items():
        if not isinstance(r, dict) or not kh:
            continue
        srows.append((kh[:64], int(r.get("model_calls") or 0), int(r.get("total_tokens") or 0),
                      int(r.get("completed_tasks") or 0), int(r.get("created_at") or now),
                      int(r.get("last_used") or 0)))
    for i in range(0, len(srows), 200):
        chunk = srows[i:i + 200]
        _db_run("""INSERT INTO usage_stats (key_hash, model_calls, total_tokens, completed_tasks, created_at, last_used)
                   VALUES (%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE model_calls=GREATEST(model_calls, VALUES(model_calls)),
                       total_tokens=GREATEST(total_tokens, VALUES(total_tokens)),
                       completed_tasks=GREATEST(completed_tasks, VALUES(completed_tasks)),
                       last_used=GREATEST(last_used, VALUES(last_used))""", many=srows)
        ns += len(srows)
    _DB_STATE["migrated_keys"] = nk
    _DB_STATE["migrated_stats"] = ns
    _DB_STATE["last_local_import"] = now
    return nk, ns


def ensure_db() -> bool:
    if not DB_ENABLED:
        return False
    try:
        for ddl in DB_DDL:
            _db_run(ddl)
        nk, ns = migrate_local_to_db()
        _DB_STATE["ready"] = True
        _DB_STATE["connected_at"] = time.time()
        _DB_STATE["disabled_until"] = 0.0
        _DB_STATE["last_error"] = None
        print(f"[DB] MariaDB connected {DB_CFG['host']}:{DB_CFG['port']}/{DB_CFG['database']} "
              f"(tables ok, synced local keys={nk} stats={ns})", flush=True)
        return True
    except Exception as e:
        _DB_STATE["ready"] = False
        _DB_STATE["last_error"] = (type(e).__name__ + ": " + str(e)[:120])[:140]
        print("[DB] unavailable, using local JSON fallback:", _DB_STATE["last_error"], flush=True)
        return False


def ensure_db_async(force=False):
    if not DB_ENABLED:
        if not getattr(_DB_STATE, "disabled_logged", False):
            _DB_STATE["disabled_logged"] = True
            missing = [k for k in ("DB_USER", "DB_PASSWORD", "DB_NAME") if not DB_CFG[{"DB_USER":"user","DB_PASSWORD":"password","DB_NAME":"database"}[k]]]
            print(f"[DB] cloud DB inactive (missing {missing} in .env / env); using local keys.json & user_stats.json", flush=True)
        return
    if force or not _DB_STATE["init_started"]:
        _DB_STATE["init_started"] = True
        threading.Thread(target=ensure_db, name="eea-db-init", daemon=True).start()
    elif not db_ready() and time.time() >= _DB_STATE["disabled_until"]:
        # periodic background heal (at most every ~20s per process via last_attempt)
        last = _DB_STATE.get("heal_attempt", 0)
        if time.time() - last > 20:
            _DB_STATE["heal_attempt"] = time.time()
            threading.Thread(target=ensure_db, name="eea-db-heal", daemon=True).start()


def _hash_password(pw: str) -> str:
    salt = secrets.token_hex(16)
    h = hashlib.scrypt(pw.encode("utf-8"), salt=salt.encode("ascii"), n=16384, r=8, p=1, dklen=32).hex()
    return f"{salt}${h}"


def _verify_password(pw: str, stored: str) -> bool:
    try:
        salt, h = stored.split("$", 1)
        cand = hashlib.scrypt(pw.encode("utf-8"), salt=salt.encode("ascii"), n=16384, r=8, p=1, dklen=32).hex()
        return secrets.compare_digest(cand, h)
    except Exception:
        return False


_AUTH_FAILS = {}


def _auth_rate_ok(ip: str) -> bool:
    now = time.time()
    lst = [t for t in _AUTH_FAILS.get(ip, []) if now - t < 60]
    _AUTH_FAILS[ip] = lst
    return len(lst) < 12


def _auth_rate_fail(ip: str) -> None:
    _AUTH_FAILS.setdefault(ip, []).append(time.time())


def _clean_settings(d) -> dict:
    if not isinstance(d, dict):
        return {}
    out = {}
    if d.get("theme") in ("dark", "light", "auto"):
        out["theme"] = d["theme"]
    if d.get("lang") in ("auto", "zh", "en"):
        out["lang"] = d["lang"]
    if "think_open" in d:
        v = d["think_open"]
        out["think_open"] = "1" if v is True or str(v) == "1" else "0"
    if isinstance(d.get("username"), str):
        out["username"] = d["username"].strip()[:24]
    if isinstance(d.get("model_id"), str) and re.fullmatch(r"[A-Za-z0-9._-]{1,32}", d["model_id"]):
        out["model_id"] = d["model_id"]
    return out


def _get_settings_row(owner_key: str) -> dict:
    r = _db_run("SELECT settings_json FROM user_settings WHERE owner_key=%s", (owner_key,), fetch="one")
    if not r:
        return {}
    try:
        return json.loads(r["settings_json"])
    except Exception:
        return {}


def _save_settings_row(owner_key: str, s: dict) -> None:
    _db_run("""INSERT INTO user_settings (owner_key, settings_json, updated_at) VALUES (%s,%s,%s)
               ON DUPLICATE KEY UPDATE settings_json=VALUES(settings_json), updated_at=VALUES(updated_at)""",
            (owner_key, json.dumps(s, ensure_ascii=False), int(time.time())))


def _session_user_from_cookie(cookie_header: str):
    if not cookie_header or not db_ready():
        return None
    tok = ""
    for part in cookie_header.split(";"):
        k, _, v = part.strip().partition("=")
        if k == "eea_session":
            tok = v.strip()
            break
    if not tok:
        return None
    r = _db_run("""SELECT u.id, u.username FROM sessions s JOIN users u ON u.id=s.user_id
                   WHERE s.token_hash=%s AND s.expires_at>%s""",
                (sha(tok), int(time.time())), fetch="one")
    return dict(r) if r else None


def _new_session_row(user_id: int) -> str:
    tok = secrets.token_urlsafe(32)
    now = int(time.time())
    _db_run("INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (%s,%s,%s,%s)",
            (sha(tok), user_id, now, now + 30 * 86400))
    return tok


def _session_cookie_header(tok: str, max_age=2592000, secure=False) -> str:
    c = f"eea_session={tok}; Path=/; HttpOnly; SameSite=Lax; Max-Age={max_age}"
    if secure:
        c += "; Secure"
    return ("Set-Cookie", c)


def _create_bound_key(user_id=None, note=""):
    """Create a sk-eea key without touching inference lock; mirror to local JSON."""
    key = "sk-eea-" + secrets.token_hex(18)
    kh = sha(key)
    rec = {"prefix": key[:14] + "...", "note": (note or "")[:60], "created_at": int(time.time()),
           "calls": 0, "last_used": 0}
    with _stats_lock:
        try:
            ks = load_keys()
            ks[kh] = rec
            save_keys(ks)
        except Exception:
            pass
    if db_ready():
        _db_run("""INSERT INTO api_keys (key_hash, user_id, prefix, note, created_at, calls, last_used, revoked)
                   VALUES (%s,%s,%s,%s,%s,0,0,0)
                   ON DUPLICATE KEY UPDATE user_id=COALESCE(user_id, VALUES(user_id)), revoked=0""",
                (kh, user_id, rec["prefix"], rec["note"], rec["created_at"]))
    return key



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
    if db_ready():
        try:
            _db_run("""INSERT INTO api_keys (key_hash, user_id, prefix, note, created_at, calls, last_used, revoked)
                       VALUES (%s,NULL,%s,%s,%s,0,0,0)
                       ON DUPLICATE KEY UPDATE note=VALUES(note)""",
                    (sha(key), key[:14] + "...", note[:120], int(time.time())))
        except Exception as e:
            print("[DB] issue_key mirror failed:", repr(e)[:100], flush=True)
    return key


def valid_key(key: str) -> bool:
    if ADMIN_KEY and key == ADMIN_KEY:
        return True
    if not key.startswith("sk-eea-"):
        return False
    h = sha(key)
    if db_ready():
        try:
            row = _db_run("SELECT revoked FROM api_keys WHERE key_hash=%s", (h,), fetch="one")
            if row is not None:
                if int(row.get("revoked") or 0):
                    return False
                _db_run("UPDATE api_keys SET calls=calls+1, last_used=%s WHERE key_hash=%s", (int(time.time()), h))
                return True
            if h in load_keys():
                try:
                    _db_run("""INSERT IGNORE INTO api_keys (key_hash, prefix, note, created_at, calls, last_used, revoked)
                               VALUES (%s,%s,'',%s,0,0,0)""", (h, key[:14] + "...", int(time.time())))
                except Exception:
                    pass
                return True
            return False
        except Exception as e:
            print("[DB] valid_key fallback to local:", repr(e)[:90], flush=True)
    keys = load_keys()
    if h not in keys:
        return False
    keys[h]["calls"] = int(keys[h].get("calls", 0)) + 1
    keys[h]["last_used"] = int(time.time())
    if keys[h]["calls"] % 5 == 0:
        save_keys(keys)
    return True


def is_known_key(key: str) -> bool:
    """Non-mutating key check (does not bump the legacy 'calls' counter on read-only endpoints)."""
    if not key:
        return False
    if ADMIN_KEY and key == ADMIN_KEY:
        return True
    if not key.startswith("sk-eea-"):
        return False
    h = sha(key)
    if db_ready():
        try:
            row = _db_run("SELECT revoked FROM api_keys WHERE key_hash=%s", (h,), fetch="one")
            if row is not None:
                return not int(row.get("revoked") or 0)
            return h in load_keys()
        except Exception:
            pass
    return h in load_keys()


def load_stats() -> dict:
    try:
        with open(STATS_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
            return d if isinstance(d, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_stats(d: dict) -> None:
    tmp = STATS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, STATS_PATH)


def record_usage(key: str, final) -> None:
    """Record one inference request (model_calls / total_tokens / completed_tasks) by sha256(key)."""
    if not key:
        return
    h = sha(key)
    u = (final or {}).get("usage") or {}
    tok_delta = int(u.get("promptTokens", 0) or 0) + int(u.get("generatedTokens", 0) or 0)
    task_delta = 1 if final else 0
    now_i = int(time.time())
    with _stats_lock:
        try:
            d = load_stats()
            rec = d.get(h) or {"model_calls": 0, "total_tokens": 0, "completed_tasks": 0, "created_at": now_i}
            rec["model_calls"] = int(rec.get("model_calls", 0)) + 1
            rec["total_tokens"] = int(rec.get("total_tokens", 0)) + tok_delta
            rec["completed_tasks"] = int(rec.get("completed_tasks", 0)) + task_delta
            rec["last_used"] = now_i
            d[h] = rec
            _save_stats(d)
        except Exception as e:
            print("[usage] local stats write skipped:", repr(e)[:90], flush=True)
    if db_ready():
        try:
            _db_run("""INSERT INTO usage_stats (key_hash, model_calls, total_tokens, completed_tasks, created_at, last_used)
                       VALUES (%s,1,%s,%s,%s,%s)
                       ON DUPLICATE KEY UPDATE model_calls=model_calls+1,
                           total_tokens=total_tokens+VALUES(total_tokens),
                           completed_tasks=completed_tasks+VALUES(completed_tasks),
                           last_used=VALUES(last_used)""",
                    (h, tok_delta, task_delta, now_i, now_i))
        except Exception as e:
            print("[DB] record_usage failed (local saved):", repr(e)[:90], flush=True)


def account_info(key: str) -> dict:
    h = sha(key)
    rec = {}
    if db_ready():
        try:
            r = _db_run("SELECT model_calls, total_tokens, completed_tasks, last_used FROM usage_stats WHERE key_hash=%s",
                        (h,), fetch="one")
            rec = dict(r) if r else {}
        except Exception:
            rec = {}
    if not rec:
        with _stats_lock:
            rec = load_stats().get(h) or {}
    is_adm = bool(ADMIN_KEY and key == ADMIN_KEY)
    prefix = "admin-key" if is_adm else (key[:10] + "…" + key[-4:] if len(key) > 16 else key)
    return {
        "ok": True, "is_admin": is_adm, "key_prefix": prefix,
        "model_calls": int(rec.get("model_calls", 0)),
        "total_tokens": int(rec.get("total_tokens", 0)),
        "completed_tasks": int(rec.get("completed_tasks", 0)),
        "last_used": rec.get("last_used") or 0,
    }


"""Shared exact calculator + structured-attempt verifier (train / eval / deploy identical)."""
import ast
import operator
import re
from fractions import Fraction

Bin = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}
# Universal unit-conversion and formula structural constants allowed in expressions (not problem conditions).
# 0.5/2: halving (triangle/series area-sum), 1: unit index offset (n-1), 3/4/6: geometric face/side multiplicities.
EXPR_CONSTANTS = {0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 60.0, 100.0, 1000.0}

# Explicit stage switch in the training / eval / deploy protocol.
STAGE_SOLVE = "SOLVE"
STAGE_REPAIR = "REPAIR"

IDENT_MARKERS = (
    "编号", "号", "批次", "订单", "单号", "发货单", "code", "ref", "id",
    "order", "batch", "lot", "invoice", "log",
)


def safe_calc(expr):
    """Exact rational AST calculator. Returns a fractions.Fraction."""
    tree = ast.parse(str(expr).strip(), mode="eval").body

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return Fraction(str(n.value))
        if isinstance(n, ast.BinOp) and type(n.op) in Bin:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Div):
                if r == 0:
                    raise ValueError("division by zero")
                return l / r
            if isinstance(n.op, ast.Pow):
                if r.denominator != 1 or abs(r) > 10:
                    raise ValueError("power out of range")
                return l ** int(r)
            return Bin[type(n.op)](l, r)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        raise ValueError("unsupported token")

    return ev(tree)


def _json_default(o):
    if isinstance(o, Fraction):
        return float(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def num_str(v):
    f = float(v)
    if abs(f - round(f)) < 1e-9:
        return str(int(round(f)))
    s = f"{f:.6f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def parse_float(s):
    m = re.search(r"-?\d+(?:\.\d+)?", str(s or ""))
    return float(m.group(0)) if m else None


def strip_subq_markers(text):
    text = re.sub(r"（\s*[1-9]\s*）", " ", text)
    text = re.sub(r"(?<![\d*])\(\s*[1-9]\s*\)", " ", text)
    return text


def split_subquestions(question):
    """Return (stem, [part1, part2, ...]) for (1)/(2) or （1）（2） multi-part problems."""
    q = question.strip()
    matches = [m for m in re.finditer(r"[（(]\s*([1-9])\s*[）)]", q)
               if not (m.group(0).startswith("(") and q[max(0, m.start() - 1):m.start()].isdigit())]
    seq = []
    for m in matches:
        n = int(m.group(1))
        if not seq and n == 1:
            seq.append(m)
        elif seq and n == int(seq[-1].group(1)) + 1 and len(seq) < 6:
            seq.append(m)
    if len(seq) < 2:
        return q, []
    stem = q[:seq[0].start()].strip()
    stem = re.sub(r"(?:问|问题|请回答)\s*[:：]\s*$", "", stem).strip()
    parts = []
    for i, m in enumerate(seq):
        end = seq[i + 1].start() if i + 1 < len(seq) else len(q)
        p = q[m.end():end].strip().lstrip("：:").strip()
        if p:
            parts.append(p)
    return (stem, parts) if len(parts) >= 2 else (q, [])


def percent_numbers(text):
    return [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*[%％]", text)]


def _near(v, vals, tol=1e-6):
    return any(abs(float(v) - float(x)) <= tol for x in vals)


def condition_numbers(text):
    """Quantity numbers in a problem (excluding identifiers and sub-question labels)."""
    t = strip_subq_markers(text)
    out = []
    for m in re.finditer(r"\d+(?:\.\d+)?", t):
        before = t[:m.start()].rstrip()
        if before.endswith("#"):
            continue
        if before and before[-1].isascii() and before[-1].isalpha():
            continue  # e.g. C1 in "C1..Cn", part1 labels
        ctx = t[max(0, m.start() - 10):m.start()].lower()
        if any(mk in ctx for mk in IDENT_MARKERS):
            continue
        out.append(float(m.group(0)))
    return out


def numbers_in(text):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]


def parse_attempt(text):
    fields, conds, n_lines = {}, [], 0
    for raw in str(text or "").strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^C(\d+)\s*:\s*(.+)$", line)
        if m:
            body = m.group(2)
            kv = re.findall(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?)", body)
            ignored = "ignored" in body.lower() or m.group(1) == "0"
            if not ignored:
                n_lines += 1
            for name, val in kv:
                conds.append((name, float(val), ignored))
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            if k in ("Stage", "Fix", "Patch", "Count", "Goal", "Plan", "Expression", "Verify", "Type", "Answer"):
                fields[k] = v.strip()
    return fields, conds, n_lines


# Deterministic Keyword decoding (det_expr): online single source of truth for the Keyword line.
# Uses only question text and the model's own Expression; never modifies Expression/Verify/Answer.
KW_DET_LEXICON = {
    "-": ["余下", "剩下", "还剩", "借出", "拿走", "送走", "带走", "用去", "花掉", "卖出",
          "吃掉", "喝掉", "去掉", "减少", "少了", "减去", "剩余", "损失", "消耗"],
    "+": ["又来", "带来", "送来", "收到", "加入", "放入", "增加"],
    "*": ["面积", "长方体", "正方体", "乘以"],
    "/": ["每份", "效率", "分成", "均分", "速度", "平均", "除以"],
}


def _kw_dedup_top2(pairs):
    picked = []
    for w, op in pairs:
        if any(w in p[0] or p[0] in w for p in picked):
            continue
        picked.append((w, op))
        if len(picked) >= 2:
            break
    picked.sort(key=lambda x: -len(x[0]))
    return picked


def _kw_format(pairs):
    if not pairs:
        return "none"
    return "; ".join(f"{w}→{op}" for w, op in pairs[:2])


def det_keyword_label(question, model_output):
    q = str(question or "")
    m = re.search(r"(?m)^Expression:\s*(.+)$", str(model_output or ""))
    expr = m.group(1).strip() if m else ""
    ops = set(re.findall(r"[+\-*/]", expr))
    if expr:
        hits = [(w, op) for op, ws in KW_DET_LEXICON.items() if op in ops for w in ws if w in q]
        hits.sort(key=lambda x: (-len(x[0]), x[0]))
        return _kw_format(_kw_dedup_top2(hits))
    return _kw_format(_kw_dedup_top2([(w, op) for op, ws in KW_DET_LEXICON.items() for w in ws if w in q]))


def apply_det_keyword(question, model_output):
    label = det_keyword_label(question, model_output)
    s = str(model_output or "")
    if re.search(r"(?m)^\s*Keyword\s*:.*$", s):
        return re.sub(r"(?m)^(\s*)Keyword\s*:.*$", lambda m: f"{m.group(1)}Keyword: {label}", s, count=1)
    m = re.search(r"(?m)^Expression:[^\n]*$", s)
    if m:
        return s[:m.end()] + f"\nKeyword: {label}" + s[m.end():]
    return s.rstrip("\n") + f"\nKeyword: {label}"


def _expr_tree(expr):
    try:
        return ast.parse(str(expr or "").strip(), mode="eval").body
    except Exception:
        return None


def _subtree_value(node):
    try:
        return float(safe_calc(ast.unparse(node)))
    except Exception:
        return None


def _expr_features(expr):
    """Structural features used by formula-invariant and targeted-repair hard rules."""
    tree = _expr_tree(expr)
    if tree is None:
        return None
    ops = [type(n.op).__name__ for n in ast.walk(tree) if isinstance(n, ast.BinOp)]
    consts = [float(n.value) for n in ast.walk(tree)
              if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]
    divs = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)]
    pows = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)]
    has_half = any(_subtree_value(d.right) == 2.0 for d in divs) or any(abs(c - 0.5) <= 1e-6 for c in consts)
    return {
        "tree": tree, "ops": ops, "consts": consts, "n_ops": len(ops),
        "has_add": "Add" in ops, "has_sub": "Sub" in ops,
        "has_mul": "Mult" in ops, "has_div": "Div" in ops,
        "has_half": has_half,
        "has_two": any(abs(c - 2.0) <= 1e-6 for c in consts),
        "has_six": any(abs(c - 6.0) <= 1e-6 for c in consts),
        "has_one": any(abs(c - 1.0) <= 1e-6 for c in consts),
        "has_pi": any(abs(c - 3.14) <= 0.01 for c in consts),
        "has_pow2": any(_subtree_value(p.right) == 2.0 for p in pows),
        "has_pow3": any(_subtree_value(p.right) == 3.0 for p in pows),
    }


def formula_structure_violation(question, expr):
    """Hard Rule 1: required structural skeleton of a recognized formula family.

    Only high-confidence Chinese question cues are checked; violations are genuine
    structural omissions (e.g. triangle area missing /2, cuboid volume as a+b+h),
    not alternative valid algebraic forms.
    """
    f = _expr_features(expr)
    if f is None:
        return None  # calc_error already reported
    q = str(question or "")
    ops = f["ops"]
    n_mul = ops.count("Mult")
    # triangle area (direct forward only; inverse / scaling / parallelogram questions excluded)
    inv_tri = any(k in q for k in ("高是多少", "求对应的高", "它的高", "底是多少", "求这个三角形的高",
                                   "扩大", "等底等高", "平行四边形", "增加"))
    if ("三角形" in q and "面积" in q and "周长" not in q and "高" in q
            and "底" in q and not inv_tri):
        if not f["has_half"]:
            return "triangle_area_missing_half"
    # trapezoid area (direct forward only; inverse / scaling / extension questions excluded)
    inv_trap = any(k in q for k in ("高是多少", "求这个梯形的高", "下底是多少", "上底是多少",
                                    "扩大", "上底延长", "组成"))
    if ("梯形" in q and "面积是多少" in q and "上底" in q and "下底" in q and "高" in q
            and "的和" not in q and "三角形" not in q and not inv_trap):
        if not (f["has_half"] and f["has_add"]):
            return "trapezoid_area_missing_half_or_sum"
    # circle circumference: 2*pi*r
    if "圆" in q and ("周长" in q or "铁丝" in q or "围栏" in q) and "面积" not in q and ("3.14" in q or "π" in q):
        if not (f["has_two"] and f["has_pi"]):
            return "circle_perim_missing_2pi"
    # circle area: pi*r*r (or pi*(d/2)^2)
    if "圆" in q and "面积" in q and ("3.14" in q or "π" in q):
        if not (f["has_pi"] and (f["has_pow2"] or f["has_half"] or n_mul >= 2)):
            return "circle_area_missing_pi_or_square"
    # cuboid volume: a*b*h (direct 3-dimension product, no +/-)
    vol_direct = ("长方体" in q and ("体积" in q or "容积" in q) and "表面积" not in q
                  and ("长、宽、高" in q or "长是" in q)
                  and not any(k in q for k in ("剪去", "容积是", "底面是", "扩大", "水箱的容积")))
    if vol_direct:
        if not (n_mul >= 2 and "Add" not in ops and "Sub" not in ops):
            return "cuboid_volume_missing_triple_product"
    # cuboid surface: 2*(ab+ah+bh)
    surf_direct = ("长方体" in q and "表面积是多少" in q and "长" in q and "宽" in q and "高" in q
                   and "剪去" not in q)
    if surf_direct:
        if not (f["has_two"] and f["has_add"] and n_mul >= 3):
            return "cuboid_surface_missing_2ab_ah_bh"
    # cube volume: a^3 or a*a*a
    if "正方体" in q and "体积" in q and "棱长" in q:
        if not (f["has_pow3"] or n_mul >= 2):
            return "cube_volume_missing_cube"
    # cube surface: 6*a*a
    if "正方体" in q and "表面积" in q and "棱长" in q:
        if not (f["has_six"] and f["has_mul"]):
            return "cube_surface_missing_6a2"
    # arithmetic sequence sum: .../2
    if ("等差数列" in q or ("首项" in q and "末项" in q)) and "和" in q and ("前" in q or "项的和" in q):
        if not (f["has_half"] and f["has_mul"]):
            return "arith_sum_missing_half"
    # arithmetic sequence nth (forward only): a1+(n-1)*d -> needs the -1 index offset
    fwd_nth = ("项是多少" in q or "个数是多少" in q) and (
        ("首项" in q and "公差" in q) or
        ("第1个数" in q and ("比前一个数大" in q or "比前一个数少" in q))
    )
    if fwd_nth and "和" not in q:
        if not (f["has_one"] and (f["has_mul"] or f["has_div"])):
            return "arith_nth_missing_n_minus_1"
    return None


def repair_target_violation(repair_text, prev_attempt, question):
    """Hard Rule 2: a Stage: REPAIR attempt must be a targeted completion, not a rewrite.

    All valid problem numbers used in the failed first attempt must be preserved,
    and the repaired expression must strictly augment structure (more operators or
    more condition numbers) without shrinking the expression.
    """
    rf, _, _ = parse_attempt(repair_text)
    pf, _, _ = parse_attempt(prev_attempt)
    re_, pe_ = rf.get("Expression", ""), pf.get("Expression", "")
    if not re_ or not pe_:
        return "repair_missing_expression"
    rf_f, pf_f = _expr_features(re_), _expr_features(pe_)
    if rf_f is None or pf_f is None:
        return "repair_expr_syntax"
    q_nums = numbers_in(strip_subq_markers(question))
    r_nums = [x for x in numbers_in(re_) if not _near(x, EXPR_CONSTANTS, 1e-5)]
    p_nums = [x for x in numbers_in(pe_) if not _near(x, EXPR_CONSTANTS, 1e-5)]
    p_valid = [x for x in p_nums if _near(x, q_nums, 1e-5)]
    dropped = [num_str(x) for x in p_valid if not _near(x, r_nums, 1e-5)]
    if dropped:
        return "repair_dropped_conditions:" + ",".join(dropped)
    if rf_f["n_ops"] < pf_f["n_ops"]:
        return "repair_fewer_operators"
    if len(re_.replace(" ", "")) < len(pe_.replace(" ", "")):
        return "repair_shrank_expression"
    if rf_f["n_ops"] == pf_f["n_ops"] and len(r_nums) == len(p_nums):
        return "repair_not_augmented"
    return None


def verify_attempt(text, question, strict_missing=True, extra_allowed=None,
                   expect_stage=None, prev_attempt=None, strict_stage=False):
    fields, conds, n_lines = parse_attempt(text)
    non_dist = [c for c in conds if not c[2]]
    all_vals = {c[1] for c in conds}
    non_dist_vals = {c[1] for c in non_dist}
    extra = [float(x) for x in (extra_allowed or []) if x is not None]
    q_allowed_extra = non_dist_vals | set(extra)
    issues = []

    expr = fields.get("Expression", "")
    expr_val_frac = None
    expr_value = None
    calc_kind = None
    if expr:
        raw_e = expr.strip()
        try:
            expr_val_frac = safe_calc(raw_e)
            expr_value = float(expr_val_frac)
        except Exception as e:
            msg = str(e).lower()
            if "division by zero" in msg or isinstance(e, ZeroDivisionError):
                calc_kind = "div_zero"
            elif re.search(r"[+\-*/]\s*$", raw_e) or re.search(r"\(\s*\)", raw_e):
                calc_kind = "missing_operand"
            else:
                calc_kind = "expr_syntax"
            issues.append("calc_error")
    else:
        calc_kind = "missing_operand"
        issues.append("no_expression")

    # Symbolic Verify: inverse | <answer>... | rhs  (exact rational substitution)
    verify_ok = None
    ver = fields.get("Verify", "")
    if ver and expr_val_frac is not None:
        parts = [p.strip() for p in ver.split("|")]
        if len(parts) == 3 and parts[0].lower() in ("inverse", "substitute"):
            sub = f"({expr_val_frac.numerator}/{expr_val_frac.denominator})"
            lhs = parts[1].replace("<answer>", sub)
            rhs = parts[2].replace("<answer>", sub)
            try:
                verify_ok = safe_calc(lhs) == safe_calc(rhs)
            except Exception:
                verify_ok = False
            if not verify_ok:
                issues.append("verify_fail")
        else:
            verify_ok = False
            issues.append("verify_fail")
    elif expr_value is not None and not ver:
        issues.append("no_verify")

    # Answer consistency with calculator value (allow trailing units / 6-decimal rounding)
    ans_field = fields.get("Answer")
    if ans_field is not None and expr_value is not None:
        av = parse_float(ans_field)
        if av is None or abs(av - expr_value) > max(1e-5, abs(expr_value) * 1e-5):
            issues.append("answer_mismatch")

    # Type
    type_ok = True
    t = fields.get("Type", "integer")
    if expr_value is not None and t.lower().startswith("integer"):
        if abs(expr_value - round(expr_value)) > 1e-6:
            type_ok = False
            issues.append("not_integer")

    # Count vs Ci lines
    count_val = fields.get("Count")
    count_ok = True
    if count_val is not None and re.fullmatch(r"\d+", count_val.strip()):
        if int(count_val) != n_lines:
            count_ok = False
            issues.append("count_mismatch")
    else:
        count_ok = False
        issues.append("count_missing")

    # Expression numbers must come from Ci (allow percent p -> p/100, unit-rate 1/..., constants)
    pcts = percent_numbers(question)
    pct_equiv = set()
    for p in pcts:
        if _near(p, non_dist_vals):
            pct_equiv.add(p / 100.0)
        if _near(p / 100.0, non_dist_vals):
            pct_equiv.add(p)
    if ("半" in question or "half" in question.lower()):
        pct_equiv.add(0.5)
    expr_clean = re.sub(r"(?<![\d.])1(?:\.0+)?\s*/", " RATE ", expr) if expr else ""
    expr_nums = numbers_in(expr_clean) if expr_clean else []
    allowed_expr_vals = set(non_dist_vals) | EXPR_CONSTANTS | pct_equiv
    expr_not_from_ci = sorted({num_str(n) for n in expr_nums if not _near(n, allowed_expr_vals, 1e-5)},
                              key=lambda s: float(s))
    if expr_not_from_ci and (non_dist or expr_nums):
        issues.append("expr_not_from_conditions")

    # Extracted non-distractor conditions that never appear in Expression (e.g. 1/8 ignoring 12)
    unused_vals = []
    if expr_clean and non_dist_vals:
        for v in sorted(non_dist_vals):
            if _near(v, expr_nums, 1e-5):
                continue
            if _near(v * 100.0, expr_nums, 1e-5) or _near(v / 100.0, expr_nums, 1e-5):
                continue
            if _near(v, list(EXPR_CONSTANTS), 1e-5):
                continue
            unused_vals.append(num_str(v))
    if unused_vals and not expr_not_from_ci:
        issues.append("unused_condition")

    # Ci values must come from question numbers (or percent fraction / 半=0.5 / prior-part results)
    q_nums = numbers_in(strip_subq_markers(question))
    q_ok_vals = list(q_nums) + [p / 100.0 for p in pcts] + extra
    if ("半" in question or "half" in question.lower()):
        q_ok_vals.append(0.5)
    outside = [num_str(v) for v in non_dist_vals if not _near(v, q_ok_vals, 1e-6)]
    if outside:
        issues.append("cond_not_in_problem")

    # Missing problem numbers (C0 ignored distractors count as acknowledged)
    known_vals = all_vals | set(extra)
    missing_vals = []
    for x in condition_numbers(question):
        is_pct = _near(x, pcts, 1e-6) and abs(x) < 1e9
        if is_pct:
            if not (_near(x, known_vals, 1e-6) or _near(x / 100.0, known_vals, 1e-6)):
                missing_vals.append(x)
        else:
            if not _near(x, known_vals, 1e-6):
                missing_vals.append(x)
    missing = sorted({num_str(x) for x in missing_vals}, key=lambda s: float(s))
    if missing and strict_missing:
        issues.append("missing_condition")

    # Duplicate condition value: extracted into more Ci lines than it appears in question
    non_dist_list = [c[1] for c in non_dist]
    dup_vals = []
    for v in sorted(non_dist_vals):
        c_cnt = sum(1 for x in non_dist_list if abs(x - v) < 1e-6)
        q_cnt = sum(1 for x in (list(q_nums) + [pp / 100.0 for pp in pcts]) if abs(x - v) < 1e-6)
        if c_cnt > max(q_cnt, 1):
            dup_vals.append(num_str(v))
    if dup_vals:
        issues.append("duplicate_condition_value")

    # Repeated operand in Expression: soft hint only (compound formulas can legitimately reuse numbers)
    repeat_vals = []
    if expr_clean:
        for v in sorted(non_dist_vals):
            if _near(v, list(EXPR_CONSTANTS)):
                continue
            c_cnt = sum(1 for x in non_dist_list if abs(x - v) < 1e-6)
            e_cnt = sum(1 for x in expr_nums if abs(x - v) < 1e-6)
            if c_cnt > 0 and e_cnt > c_cnt:
                repeat_vals.append(num_str(v))

    # Explicit stage-switch check (Hard Rule 2, part A)
    stage_val = fields.get("Stage")
    if expect_stage and stage_val and stage_val.upper() != expect_stage.upper():
        issues.append("stage_mismatch")
    elif strict_stage and expect_stage and not stage_val:
        issues.append("stage_mismatch")

    # Hard Rule 1: formula structural skeleton
    fv = None
    if expr_value is not None:
        fv = formula_structure_violation(question, expr)
        if fv:
            issues.append("formula_structure_fail")

    # Hard Rule 2, part B: targeted completion on Stage: REPAIR
    repair_reason = None
    if expect_stage == STAGE_REPAIR and prev_attempt:
        repair_reason = repair_target_violation(text, prev_attempt, question)
        if repair_reason:
            issues.append("repair_not_targeted")

    verdict = "PASS" if not issues else "FAIL"
    if "calc_error" in issues or "no_expression" in issues:
        issue = "calc_error"
    elif "stage_mismatch" in issues:
        issue = "stage_mismatch"
    elif "formula_structure_fail" in issues:
        issue = "formula_structure_fail"
    elif "repair_not_targeted" in issues:
        issue = "repair_not_targeted"
    elif "cond_not_in_problem" in issues:
        issue = "cond_not_in_problem"
    elif dup_vals:
        issue = "duplicate_condition_value"
    elif "expr_not_from_conditions" in issues:
        issue = "expr_not_from_conditions"
    elif not count_ok:
        issue = "count_mismatch"
    elif missing and strict_missing:
        issue = "missing_condition"
    elif unused_vals:
        issue = "unused_condition"
    elif "answer_mismatch" in issues:
        issue = "answer_mismatch"
    elif "verify_fail" in issues or "no_verify" in issues:
        issue = "verify_fail"
    elif "not_integer" in issues:
        issue = "type_error"
    else:
        issue = "none"

    feedback = (
        f"Tool: expr_value={num_str(expr_value) if expr_value is not None else 'error'}; "
        f"verify={'pass' if verify_ok else ('fail' if verify_ok is False else 'none')}; "
        f"type={'ok' if type_ok else 'fail'}; "
        f"missing_numbers=[{', '.join(missing)}]; "
        f"outside_conditions=[{', '.join(outside)}]; "
        f"not_in_conditions=[{', '.join(expr_not_from_ci)}]; "
        f"duplicate_conditions=[{', '.join(dup_vals)}]; "
        f"repeated_operands=[{', '.join(repeat_vals)}]; "
        f"unused_conditions=[{', '.join(unused_vals)}]; "
        f"formula_structure={'FAIL:' + str(fv) if expr_value is not None and fv else 'ok'}; "
        f"repair_target={'FAIL:' + str(repair_reason) if repair_reason else 'ok'}; "
        f"issues=[{', '.join(issues)}]; verdict={verdict}; issue={issue}"
    )
    return {
        "verdict": verdict, "feedback": feedback, "expr_value": expr_value,
        "issues": issues, "issue": issue, "fields": fields, "conds": conds,
        "formula_structure_fail": fv, "repair_target_fail": repair_reason,
        "missing": missing, "dup_vals": dup_vals, "repeat_vals": repeat_vals,
        "type_ok": type_ok, "verify_ok": verify_ok, "count_ok": count_ok,
        "strict_missing": strict_missing, "calc_kind": calc_kind,
        "expr_not_from_ci": expr_not_from_ci, "outside": outside, "unused": unused_vals,
    }


_CAND_OPS = ("+", "-", "*", "/")
_CAND_AST_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_CAND_OP_NODES = {o: ast.parse("1" + o + "1", mode="eval").body.op for o in _CAND_OPS}


def _cand_binops(tree):
    out = []
    def w(n):
        if isinstance(n, ast.BinOp) and type(n.op) in _CAND_AST_OPS:
            out.append(n)
        for c in ast.iter_child_nodes(n):
            w(c)
    w(tree)
    return out


def _gen_expr_candidates(base_exprs, cond_vals, max_c=450):
    """Bounded symbolic variants of a model expression (operator swaps, operand order, parens, missing term)."""
    cands, seen = [], set()

    def add(s):
        if s and len(s) <= 90 and s not in seen and len(cands) < max_c:
            seen.add(s)
            cands.append(s)

    cond_vals = [v for v in dict.fromkeys(round(float(x), 8) for x in cond_vals) if abs(v) < 1e7][:8]
    # Work/rate reciprocal templates (e.g. 甲 12 天、乙 8 天合作 -> 1/(1/12+1/8) or 12*8/(12+8))
    rvals = [v for v in cond_vals if abs(v) > 1e-9]
    if len(rvals) >= 2:
        for a, b in itertools.permutations(rvals[:5], 2):
            A, B = num_str(a), num_str(b)
            add(f"1/(1/{A}+1/{B})")
            add(f"1/(1/{A}-1/{B})")
            add(f"{A}*{B}/({A}+{B})")
            add(f"{A}*{B}/({B}-{A})")
            add(f"1/{A}+1/{B}")
            add(f"1/({A}+{B})")
    if len(rvals) >= 3:
        for a, b, c in itertools.permutations(rvals[:4], 3):
            A, B, C = num_str(a), num_str(b), num_str(c)
            add(f"1/(1/{A}+1/{B}+1/{C})")
            add(f"1/(1/{A}+1/{B}-1/{C})")
            add(f"{A}*{B}*{C}/({A}*{B}+{A}*{C}+{B}*{C})")
    for E in base_exprs:
        E = (E or "").strip()
        if not E:
            continue
        add(E)
        try:
            tree = ast.parse(E, mode="eval")
        except Exception:
            continue
        nodes = _cand_binops(tree)
        for i in range(len(nodes)):
            cur = _CAND_AST_OPS[type(nodes[i].op)]
            for o in _CAND_OPS:
                if o != cur:
                    t2 = copy.deepcopy(tree)
                    _cand_binops(t2)[i].op = _CAND_OP_NODES[o]
                    add(ast.unparse(t2))
        if 2 <= len(nodes) <= 4:
            for i, j in itertools.combinations(range(len(nodes)), 2):
                oi = _CAND_AST_OPS[type(nodes[i].op)]
                oj = _CAND_AST_OPS[type(nodes[j].op)]
                for a in _CAND_OPS:
                    if a == oi:
                        continue
                    for b in _CAND_OPS:
                        if b == oj:
                            continue
                        t2 = copy.deepcopy(tree)
                        n2 = _cand_binops(t2)
                        n2[i].op = _CAND_OP_NODES[a]
                        n2[j].op = _CAND_OP_NODES[b]
                        add(ast.unparse(t2))
        leaves = [n.value for n in ast.walk(tree)
                  if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]
        if 2 <= len(leaves) <= 4:
            for perm in itertools.permutations(leaves):
                if list(perm) == leaves:
                    continue
                t2 = copy.deepcopy(tree)
                idx = 0
                for n in ast.walk(t2):
                    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
                        n.value = perm[idx]
                        idx += 1
                add(ast.unparse(t2))
        if len(leaves) == 3 and len(nodes) == 2:
            for p in itertools.permutations(leaves):
                a, b, c = (num_str(x) for x in p)
                for o1 in _CAND_OPS:
                    for o2 in _CAND_OPS:
                        add(f"({a}{o1}{b}){o2}{c}")
                        add(f"{a}{o1}({b}{o2}{c})")
    if cond_vals and len(cands) < max_c:
        for head in [e for e in base_exprs if e and re.search(r"[+\-*/]\s*$", e.strip())][:2]:
            h = head.strip()
            for n in cond_vals:
                add(h + num_str(n))
                for op in _CAND_OPS:
                    add(h[:-1].rstrip() + op + num_str(n))
            for n in cond_vals[:6]:
                for m in cond_vals[:6]:
                    for op in _CAND_OPS:
                        add(h + num_str(n) + op + num_str(m))
        if len(cond_vals) >= 3 and len(cands) < max_c:
            for a, b, c in itertools.permutations(cond_vals[:5], 3):
                if len(cands) >= max_c:
                    break
                for o1 in _CAND_OPS:
                    for o2 in _CAND_OPS:
                        add(f"{num_str(a)}{o1}{num_str(b)}{o2}{num_str(c)}")
                        add(f"({num_str(a)}{o1}{num_str(b)}){o2}{num_str(c)}")
    return cands


def _expr_cand_score(v):
    if v.get("expr_value") is None:
        return -1000.0
    iss = set(v["issues"])
    s = 0.0
    if v["verdict"] == "PASS":
        s += 1000
    if "answer_mismatch" not in iss and v["fields"].get("Answer") is not None:
        s += 80
    if v.get("verify_ok") is True:
        s += 10
    if not v.get("expr_not_from_ci"):
        s += 50
    if not v.get("dup_vals") and not v.get("outside"):
        s += 40
    if v.get("type_ok"):
        s += 15
    if "cond_not_in_problem" in iss:
        s -= 25
    if "unused_condition" in iss:
        s -= 40
    return s


def improve_attempt_expression(text, question, strict_missing=True, extra_allowed=None,
                               prev_text=None, expect_stage=None, prev_attempt=None):
    """Pure-CPU candidate-expression reranking: keep model's Expression unless a variant scores clearly better."""
    v0 = verify_attempt(text, question, strict_missing=strict_missing, extra_allowed=extra_allowed,
                        expect_stage=expect_stage, prev_attempt=prev_attempt)
    if v0["verdict"] == "PASS":
        return text, v0, None
    fields0, conds0, _ = parse_attempt(text)
    cond_vals = [c[1] for c in conds0 if not c[2]]
    prev_expr = ""
    if prev_text:
        pf, _, _ = parse_attempt(prev_text)
        prev_expr = pf.get("Expression", "")
    orig_expr = fields0.get("Expression", "")
    cands = _gen_expr_candidates([orig_expr, prev_expr], cond_vals)
    best_s, best_t, best_v = _expr_cand_score(v0), None, None
    has_expr_line = bool(re.search(r"(?m)^\s*Expression\s*:", text))
    for c in cands:
        if c == orig_expr.strip():
            continue
        if has_expr_line:
            t2 = re.sub(r"(?m)^(\s*Expression\s*:\s*).*$", lambda m: m.group(1) + c, text, count=1)
        else:
            t2 = text.rstrip() + f"\nExpression: {c}"
        # Drop stale Verify line from the replaced expression so verification checks the new one cleanly
        t2 = re.sub(r"(?m)^\s*Verify\s*:.*$\n?", "", t2).rstrip()
        v = verify_attempt(t2, question, strict_missing=strict_missing, extra_allowed=extra_allowed,
                           expect_stage=expect_stage, prev_attempt=prev_attempt)
        sc = _expr_cand_score(v)
        if sc > best_s + 10:
            best_s, best_t, best_v = sc, t2, v
    if best_t is not None:
        return best_t, best_v, (orig_expr, best_v["fields"].get("Expression", ""))
    return text, v0, None
def round1_prompt(question, extra_context=None):
    ctx = f" {extra_context}" if extra_context else ""
    return (f"User: {question}{ctx} [Stage: SOLVE] Read the problem. List every numeric condition as C1..Cn, then Goal, Plan, "
            "Expression and Verify. Start with Stage: SOLVE.\nAssistant:")


def round2_prompt(question, attempt_text, feedback, extra_context=None):
    ctx = f" {extra_context}" if extra_context else ""
    return (f"User: {question}{ctx}\nAssistant-attempt: {attempt_text}\n{feedback}\n"
            "User: [Stage: REPAIR] Fix the attempt using the tool feedback. Rewrite all conditions and the expression. "
            "Start with Stage: REPAIR and preserve valid numbers from the first attempt.\nAssistant:")


def confirm_target():
    return "Confirm: answer unchanged"


def strip_stage(text: str) -> str:
    return re.sub(r"(?m)^\s*Stage\s*:\s*\S+\s*\n", "", str(text or ""), count=1).lstrip("\n")


def build_r2_target(v_gold_text: str, v1: dict, patch: str = None) -> str:
    """Round-2 training target: explicit Stage: REPAIR + classified failure + targeted patch."""
    if v1["verdict"] == "PASS":
        return confirm_target()
    lines = [f"Stage: {STAGE_REPAIR}", f"Fix: {classify_error(v1)}"]
    if patch:
        lines.append(f"Patch: {patch}")
    lines.append(strip_stage(v_gold_text))
    return "\n".join(lines)


# ---------------- model inference + v2 orchestration ----------------

# ---------------- NLA-M0.1 Python + SymPy engine (self-contained in app.py) ----------------

_M01_DEPS_DIR = os.environ.get("M01_DEPS_DIR", os.path.join(MODEL_DIR, "_m01_pydeps"))
_m01_worker = None
_m01_worker_lock = threading.Lock()


def _m01_add_deps_to_syspath() -> None:
    if os.path.isdir(_M01_DEPS_DIR) and _M01_DEPS_DIR not in sys.path:
        sys.path.insert(0, _M01_DEPS_DIR)
        importlib.invalidate_caches()


def _ensure_m01_python_deps(force: bool = False) -> None:
    """Ensure tokenizers + sympy exist even if the host skipped `pip install -r requirements.txt`."""
    _m01_add_deps_to_syspath()
    import importlib.util
    need_tok = importlib.util.find_spec("tokenizers") is None
    need_sym = importlib.util.find_spec("sympy") is None
    if not (force or need_tok or need_sym):
        return
    pkgs = []
    if need_tok or force:
        if importlib.util.find_spec("tokenizers") is None:
            pkgs.append("tokenizers==0.21.4")
    if need_sym or force:
        if importlib.util.find_spec("sympy") is None:
            pkgs.append("sympy==1.13.1")
    if not pkgs:
        pkgs = ["tokenizers==0.21.4", "sympy==1.13.1"]
    os.makedirs(_M01_DEPS_DIR, exist_ok=True)
    print(f"[m01] auto-installing python deps into {_M01_DEPS_DIR}: {pkgs}", flush=True)
    p = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--target", _M01_DEPS_DIR, "--upgrade"] + pkgs,
        capture_output=True, text=True, timeout=360,
    )
    if p.returncode != 0:
        raise RuntimeError("failed to install M0.1 python deps: " + (p.stderr or p.stdout)[-240:])
    _m01_add_deps_to_syspath()
    importlib.invalidate_caches()


def _ensure_url_file(url: str, path: str, min_size: int = 1000) -> str:
    """Download a URL into path atomically, caching with a .source URL marker."""
    import urllib.request
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    marker = path + ".source"
    prev = ""
    try:
        prev = open(marker, encoding="utf-8").read().strip()
    except OSError:
        pass
    if os.path.exists(path) and os.path.getsize(path) >= min_size and prev == url:
        return path
    tmp = path + ".tmp"
    print("downloading asset from", url, flush=True)
    import shutil as _shutil
    last_err = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
                _shutil.copyfileobj(resp, out)
            if os.path.getsize(tmp) < min_size:
                raise RuntimeError("downloaded file smaller than expected")
            os.replace(tmp, path)
            last_err = None
            break
        except BaseException as e:
            last_err = e
            print(f"download attempt {attempt}/3 failed: {e!r}", flush=True)
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            time.sleep(2)
    if last_err is not None:
        raise last_err
    with open(marker, "w", encoding="utf-8") as f:
        f.write(url)
    print("asset downloaded:", path, os.path.getsize(path), "bytes", flush=True)
    return path


_M01_INTERLEAVE_TOOL_PROMPT = (
    "题目: {question}\n"
    "模式: 分步工具。请按需分步计算：每一步先写一行以“思路: ”开头的简短说明（结合本题或上一步结果的数字，不超过 40 字），"
    "再写 Python 代码（可用 sympy）计算当前这一步并用 print 打印结果；收到工具返回后，若还需计算就继续写下一段思路和代码，"
    "全部算完后再写“答：数值”（多个小问的答案用英文逗号分隔，与最后一次 print 一致）。若代码报错则修正后重试。"
)

M01_MAX_TOOL_CALLS = int(os.environ.get("M01_MAX_TOOL_CALLS", "6"))
M01_STEP_MAX_NEW = int(os.environ.get("M01_STEP_MAX_NEW", "224"))
M01_CTX_TOKENS = int(os.environ.get("M01_CTX_TOKENS", "1024"))


def _m01_user_text(question: str, mode: str = "tool") -> str:
    if mode == "interleave":
        return _M01_INTERLEAVE_TOOL_PROMPT.format(question=question)
    return (
        f"题目: {question}\n"
        "模式: 工具。请先写一行简短思路（以“思路: ”开头，不超过 30 字），再编写 Python 代码（可用 sympy）计算，"
        "用 print 打印最终结果；收到工具返回后把结果写为“答：数值”。若代码报错则修正后重试。"
    )


class _M01ThoughtSplitter:
    """Stream a generation into two strictly separate channels: thought line vs code text.

    Training format is `思路: ...\n```python\n...````. Emits thought_start / thought_delta /
    thought_end for the leading thought line and on_code only for text after that line.
    Model context is untouched: callers keep raw generated token ids in ctx.
    """
    def __init__(self, on_thought_start, on_thought_delta, on_thought_end, on_code):
        self.on_thought_start = on_thought_start
        self.on_thought_delta = on_thought_delta
        self.on_thought_end = on_thought_end
        self.on_code = on_code
        self.buf = ""
        self.state = "head"  # head -> thought -> code
        self.thought_active = False
        self._thought_chars = 0

    def _start_thought(self):
        if not self.thought_active:
            self.thought_active = True
            self._thought_chars = 0
            self.on_thought_start()

    def _finish_thought(self):
        if self.thought_active:
            self.thought_active = False
            self.on_thought_end()

    def feed(self, piece):
        if not piece:
            return
        self.buf += piece
        if self.state == "code":
            out, self.buf = self.buf, ""
            self.on_code(out)
            return
        if self.state == "thought":
            self._drain_thought()
            return
        # state == "head": decide whether a leading 思路:/思考: line exists
        s = self.buf.lstrip()
        if not s:
            return
        if len(s) <= 2 and ("思路".startswith(s) or "思考".startswith(s)):
            return  # partial "思" / "思路" before colon
        if re.fullmatch(r"(?:思路|思考)\s*", s):
            return  # waiting for colon
        m = re.match(r"^(?:思路|思考)\s*[:：]\s*", s)
        if m:
            self.state = "thought"
            self.buf = s[m.end():]
            self._start_thought()
            self._drain_thought()
        else:
            self.state = "code"
            out, self.buf = self.buf, ""
            self.on_code(out)

    def _drain_thought(self):
        idx = self.buf.find("\n")
        if idx >= 0:
            t = self.buf[:idx]
            t = (t.lstrip() if self._thought_chars == 0 else t).rstrip()
            self._thought_chars += len(t)
            if t:
                self.on_thought_delta(t)
            self.buf = self.buf[idx + 1:]
            self._finish_thought()
            self.state = "code"
            out, self.buf = self.buf, ""
            if out:
                self.on_code(out)
        elif self.buf:
            t, self.buf = self.buf, ""
            if self._thought_chars == 0:
                t = t.lstrip()
            if t:
                self._thought_chars += len(t)
                self.on_thought_delta(t)

    def flush(self):
        if self.state == "thought":
            if self.buf:
                t, self.buf = self.buf, ""
                self.on_thought_delta(t)
            self._finish_thought()
            self.state = "code"
        if self.buf:
            if self.state == "head":
                m = re.match(r"^\s*(?:思路|思考)\s*[:：]\s*(.*)$", self.buf, re.S)
                if m:
                    txt = m.group(1).strip()
                    self.state = "thought"
                    self._start_thought()
                    if txt:
                        self.on_thought_delta(txt)
                    self._finish_thought()
                    self.buf = ""
                    self.state = "code"
            if self.buf:
                out, self.buf = self.buf, ""
                if self.state == "code":
                    self.on_code(out)
        self._finish_thought()


class _M01StepStreamParser:
    """Stream ONE assistant segment into thought, code, or final-answer channels.

    Training formats handled:
      - `思路: ...\n```python\n...\n```` (normal step)
      - `思路: ...\n答：...` and `答：...` (closing segment -> NEVER opens a Python card)
      - bare code without leading 思路 line -> code channel
    """

    def __init__(self, on_thought_start, on_thought_delta, on_thought_end, on_code):
        self.on_thought_start = on_thought_start
        self.on_thought_delta = on_thought_delta
        self.on_thought_end = on_thought_end
        self.on_code = on_code
        self.buf = ""
        self.state = "head"  # head -> thought -> after_thought -> (code | answer)
        self.thought_active = False
        self._thought_chars = 0
        self.thought_parts = []
        self.answer_parts = []
        self._flushed = False

    def thought_text(self) -> str:
        return "".join(self.thought_parts).strip()

    def _start_thought(self):
        if not self.thought_active:
            self.thought_active = True
            self._thought_chars = 0
            self.on_thought_start()

    def _finish_thought(self):
        if self.thought_active:
            self.thought_active = False
            self.on_thought_end()

    def _emit_thought(self, t: str):
        if t:
            self._thought_chars += len(t)
            self.thought_parts.append(t)
            self.on_thought_delta(t)

    def _is_answer_start(self, ls: str) -> bool:
        return ls.startswith("答：") or ls.startswith("答:")

    def feed(self, piece):
        if self._flushed or not piece:
            return
        self.buf += piece
        self._drain(final=False)

    def _drain(self, final: bool):
        for _ in range(20):
            if self.state == "code":
                if self.buf:
                    out, self.buf = self.buf, ""
                    self.on_code(out)
                return
            if self.state == "answer":
                if self.buf:
                    self.answer_parts.append(self.buf)
                    self.buf = ""
                return
            if self.state == "thought":
                idx = self.buf.find("\n")
                if idx >= 0:
                    t = self.buf[:idx]
                    self.buf = self.buf[idx + 1:]
                    if self._thought_chars == 0:
                        t = t.lstrip()
                    self._emit_thought(t.rstrip())
                    self._finish_thought()
                    self.state = "after_thought"
                    continue
                if self.buf:
                    t, self.buf = self.buf, ""
                    if self._thought_chars == 0:
                        t = t.lstrip()
                    self._emit_thought(t)
                if final:
                    self._finish_thought()
                    self.state = "after_thought"
                return
            if self.state == "after_thought":
                ls = self.buf.lstrip()
                if not ls:
                    if final and self.buf:
                        # Only trailing newlines after thought: nothing left to stream.
                        self.buf = ""
                    return
                if ls == "答" and not final:
                    return  # wait for colon after 答
                if self._is_answer_start(ls):
                    lead = len(self.buf) - len(ls)
                    self.buf = self.buf[lead + 2:]
                    self.state = "answer"
                    continue
                if ls.startswith("答") and not final:
                    # Could be "答 :..." or malformed answer marker: hold briefly
                    if len(ls) <= 2:
                        return
                self.state = "code"
                continue

            # state == "head"
            s = self.buf
            ls = s.lstrip()
            if not ls:
                if final:
                    self.buf = ""
                return
            if not final:
                if len(ls) <= 2 and ("思路".startswith(ls) or "思考".startswith(ls)):
                    return
                if re.fullmatch(r"(?:思路|思考)\s*", ls):
                    return
                if ls == "答":
                    return
            m = re.match(r"^(?:思路|思考)\s*[:：]\s*", ls)
            if m:
                lead = len(s) - len(ls)
                self.buf = s[lead + m.end():]
                self.state = "thought"
                self._start_thought()
                continue
            if ls.startswith("答"):
                if len(ls) == 1 and not final:
                    return
                if self._is_answer_start(ls) or final:
                    self.state = "answer"
                    self.buf = ""
                    return
            self.state = "code"

    def flush(self):
        if self._flushed:
            return
        self._drain(final=True)
        if self.state == "head" and self.buf.strip():
            m = re.match(r"^\s*(?:思路|思考)\s*[:：]\s*(.*)$", self.buf, re.S)
            if m:
                self.state = "thought"
                self._start_thought()
                self._emit_thought(m.group(1).strip())
                self._finish_thought()
                self.state = "after_thought"
                self.buf = ""
            elif self.buf.lstrip().startswith("答"):
                self.state = "answer"
                self.buf = ""
            else:
                out, self.buf = self.buf, ""
                self.on_code(out)
        if self.buf:
            if self.state == "code":
                out, self.buf = self.buf, ""
                self.on_code(out)
            else:
                self.answer_parts.append(self.buf)
                self.buf = ""
        self._finish_thought()
        self._flushed = True


def _m01_emit_thought_text(say, round_no, line_text):
    """Emit a complete thought line via the structured thought_* event stream."""
    t = (line_text or "").strip()
    say({"type": "thought_start", "round": round_no, "source": "python_sympy"})
    if t:
        say({"type": "thought_delta", "round": round_no, "source": "python_sympy", "text": t})
    say({"type": "thought_end", "round": round_no, "source": "python_sympy"})


_M01_TOKEN_BYTES_CACHE = {}


def _m01_token_bytes_table(tok):
    """Per-token-id raw UTF-8 bytes for byte-level BPE (avoids U+FFFD when 3-byte CJK chars split across tokens)."""
    key = id(tok)
    if key in _M01_TOKEN_BYTES_CACHE:
        return _M01_TOKEN_BYTES_CACHE[key]
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_map = {chr(c): bytes([b]) for b, c in zip(bs, cs)}
    table = {}
    for tid in range(tok.get_vocab_size()):
        s = tok.id_to_token(tid)
        if s is not None and all(ch in byte_map for ch in s):
            table[tid] = b"".join(byte_map[ch] for ch in s)
        else:
            table[tid] = (s or "").encode("utf-8")
    _M01_TOKEN_BYTES_CACHE[key] = table
    return table


def _m01_extract_code(text: str):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.DOTALL)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)", text or "", re.DOTALL)
    if m2:
        snippet = m2.group(1).replace("<|end|>", "").strip()
        if snippet and ("print" in snippet or "import" in snippet):
            return snippet
    return None


_M01_NUM_TOKEN = r"-?\d+(?:\.\d+)?(?:/-?\d+)?"
_M01_NUM_ANS_RE = re.compile(rf"^\s*{_M01_NUM_TOKEN}(?:\s*[,，]\s*{_M01_NUM_TOKEN})*\s*\.?\s*$")
_M01_REFUSE_RE = re.compile(
    r"(无法|不能|难以|没法|不好|无从)(确定|计算|求出|判断|得出|解答|回答|算出|求得|求|解)"
    r"|(条件|信息|数据|已知|题目)(不足|不够|不全|缺失|不充分|缺少|未给出|没有给出)"
    r"|(缺少|缺乏|少了|没有给出|未给出)(条件|信息|数据|时间|速度|距离|高度|高|宽|长|面积|条件)"
    r"|无解|不存在|没有实数|不成立|不能构成|无法构成|构不成|不确定|无法判断|无实数"
    r"|cannot be (determined|calculated|found|solved|computed|answered)"
    r"|can't be (determined|calculated|found|solved|computed|answered)"
    r"|cannot (determine|calculate|find|solve|compute|answer)"
    r"|not enough information|insufficient (information|data)|indeterminate|undetermined"
    r"|impossible|no (real )?solution|no such|does not exist|not possible"
    r"|more information (is )?(needed|required)|need more information|missing (information|data)",
    re.IGNORECASE,
)


def _m01_valid_numeric_answer(ans) -> bool:
    if not ans or not isinstance(ans, str):
        return False
    s = ans.strip().replace("，", ",")
    if len(s) > 60 or not _M01_NUM_ANS_RE.match(s):
        return False
    try:
        for part in s.rstrip(".").split(","):
            p = part.strip()
            if "/" in p:
                a, b = p.split("/", 1)
                float(a) / float(b)  # ZeroDivision guard
            else:
                float(p)
        return True
    except Exception:
        return False


def _m01_extract_answer(final_text: str) -> str:
    t = (final_text or "").replace("<|end|>", " ").strip()
    for marker in ("答：", "答:"):
        idx = t.rfind(marker)
        if idx >= 0:
            rest = [ln.strip() for ln in t[idx + len(marker):].splitlines() if ln.strip()]
            if rest:
                cand = rest[0]
                if _m01_valid_numeric_answer(cand):
                    return cand
                # salvage leading numeric token after 答： (e.g. "答：10 元")
                m = re.match(rf"^({_M01_NUM_TOKEN}(?:\s*[,，]\s*{_M01_NUM_TOKEN})*)", cand)
                if m and _m01_valid_numeric_answer(m.group(1)):
                    return m.group(1)
                return ""
    # Never treat arbitrary code lines as an answer: only accept a bare numeric-only text/last line
    if _m01_valid_numeric_answer(t):
        return t.strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip() and "```" not in ln]
    if lines and _m01_valid_numeric_answer(lines[-1]):
        return lines[-1]
    return ""


def _m01_format_tool_output(out: str, err: str, returncode: int, timed_out: bool = False) -> str:
    if timed_out:
        return "执行超时，请检查死循环或改用简洁公式后重试。"
    out = (out or "").strip()
    if len(out) > 600:
        out = out[-600:]
    if returncode != 0:
        err_lines = [ln.strip() for ln in (err or "").splitlines() if ln.strip()]
        err_last = err_lines[-1][:180] if err_lines else "未知错误"
        return f"运行错误: {err_last}"
    return "输出: " + (out if out else "(无输出)")


_M01_WORKER_SRC = r'''
import sys, os, json, io, signal, contextlib, resource, ast

_REAL_STDOUT_FD = 1
for _limit_name, _val in (("RLIMIT_FSIZE", 65536),):
    if hasattr(resource, _limit_name):
        try:
            resource.setrlimit(getattr(resource, _limit_name), (_val, _val))
        except Exception:
            pass

try:
    import sympy as sp
    import sympy
    from fractions import Fraction
except Exception as _e:
    sys.stderr.write("sympy import failed: " + repr(_e) + "\n")
    sys.stderr.flush()
    os._exit(3)

class _ExecTimeout(Exception):
    pass

def _on_alarm(signum, frame):
    raise _ExecTimeout("execution timed out")

signal.signal(signal.SIGALRM, _on_alarm)

_BANNED_MODS = {"os", "sys", "subprocess", "shutil", "socket", "pathlib", "urllib", "requests",
                "builtins", "ctypes", "signal", "multiprocessing", "tempfile", "glob", "importlib",
                "pickle", "io", "http", "ftplib", "telnetlib"}
_BANNED_NAMES = {"open", "exec", "eval", "__import__", "compile", "input", "exit", "quit",
                 "globals", "locals", "setattr", "delattr", "vars"}

def _check_ast(code):
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = (a.name or "").split(".")[0]
                if top in _BANNED_MODS:
                    raise ValueError("banned import " + top)
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in _BANNED_MODS or node.level:
                raise ValueError("banned import from " + (node.module or ""))
        elif isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
            raise ValueError("banned name " + node.id)
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("banned private attr")

def _send(obj):
    raw = ("__M01_PROTO__" + json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
    view = memoryview(raw)
    while view:
        n = os.write(_REAL_STDOUT_FD, view)
        view = view[n:]

_send({"ready": True})

while True:
    line = sys.stdin.readline()
    if not line:
        break
    try:
        req = json.loads(line)
    except Exception:
        continue
    rid = req.get("id", 0)
    code = str(req.get("code") or "")[:12000]
    timeout = max(0.5, min(8.0, float(req.get("timeout", 4.0))))
    out_buf, err_buf = io.StringIO(), io.StringIO()
    signal.setitimer(signal.ITIMER_REAL, timeout)
    rc = 0
    timed_out = False
    try:
        _check_ast(code)
        g = {"__builtins__": __builtins__, "sp": sp, "sympy": sp, "Fraction": Fraction}
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            exec(compile(code, "<model_code>", "exec"), g, g)
    except _ExecTimeout:
        timed_out = True
        rc = -9
    except SyntaxError as e:
        err_buf.write("SyntaxError: " + str(e))
        rc = 1
    except ValueError as e:
        err_buf.write("ValueError: " + str(e))
        rc = 1
    except BaseException as e:
        err_buf.write(type(e).__name__ + ": " + str(e))
        rc = 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    _send({"id": rid, "out": out_buf.getvalue()[:4000], "err": err_buf.getvalue()[-1200:],
           "rc": rc, "timed_out": timed_out})
'''


class _M01SymPyWorker:
    """Single warm Python+SymPy subprocess. Never forked from web threads (spawned via Popen)."""

    def __init__(self):
        self.proc = None
        self.rbuf = b""
        self.req_id = 0
        self.pid = None

    def _spawn_once(self):
        env = dict(os.environ)
        pydeps = _M01_DEPS_DIR if os.path.isdir(_M01_DEPS_DIR) else ""
        env["PYTHONPATH"] = pydeps + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") and pydeps else env.get("PYTHONPATH", ""))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        self.rbuf = b""
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-c", _M01_WORKER_SRC],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, bufsize=0, env=env,
        )
        self.pid = self.proc.pid
        deadline = time.time() + 45.0
        fd = self.proc.stdout.fileno()
        while time.time() < deadline:
            rem = max(0.05, deadline - time.time())
            r, _, _ = select.select([fd], [], [], rem)
            if not r:
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            self.rbuf += chunk
            while b"\n" in self.rbuf:
                line, self.rbuf = self.rbuf.split(b"\n", 1)
                s = line.decode("utf-8", errors="replace")
                if s.startswith("__M01_PROTO__"):
                    obj = json.loads(s[len("__M01_PROTO__"):])
                    if obj.get("ready"):
                        return True
        self._kill()
        return False

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        for attempt in range(2):
            if self._spawn_once():
                return
            _ensure_m01_python_deps(force=True)
        raise RuntimeError("M0.1 SymPy sandbox worker failed to start (sympy unavailable?)")

    def _kill(self):
        p = self.proc
        self.proc = None
        self.rbuf = b""
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        try:
            p.wait(timeout=3)
        except Exception:
            pass

    def stop(self):
        with _m01_worker_lock:
            self._kill()

    def exec_code(self, code: str, timeout: float = 4.5):
        with _m01_worker_lock:
            if self.proc is None or self.proc.poll() is not None:
                self._kill()
                try:
                    self.start()
                except Exception as e:
                    return f"运行错误: sandbox unavailable: {str(e)[:100]}", False, False
            self.req_id += 1
            rid = self.req_id
            try:
                payload = (json.dumps({"id": rid, "code": code, "timeout": timeout}, ensure_ascii=False) + "\n").encode("utf-8")
                self.proc.stdin.write(payload)
                self.proc.stdin.flush()
            except Exception as e:
                self._kill()
                return f"运行错误: sandbox pipe broken ({str(e)[:60]})", False, False

            fd = self.proc.stdout.fileno()
            deadline = time.time() + timeout + 0.8
            while True:
                if b"\n" in self.rbuf:
                    raw_line, self.rbuf = self.rbuf.split(b"\n", 1)
                    s = raw_line.decode("utf-8", errors="replace")
                    if s.startswith("__M01_PROTO__"):
                        try:
                            obj = json.loads(s[len("__M01_PROTO__"):])
                        except Exception:
                            continue
                        if obj.get("id") == rid:
                            out, err = obj.get("out", ""), obj.get("err", "")
                            timed = bool(obj.get("timed_out"))
                            rc = int(obj.get("rc", 0))
                            fb = _m01_format_tool_output(out, err, rc, timed_out=timed)
                            return fb, (rc == 0 and not timed), timed
                    continue
                rem = deadline - time.time()
                if rem <= 0:
                    self._kill()
                    return _m01_format_tool_output("", "", -9, timed_out=True), False, True
                r, _, _ = select.select([fd], [], [], rem)
                if not r:
                    self._kill()
                    return _m01_format_tool_output("", "", -9, timed_out=True), False, True
                chunk = os.read(fd, 4096)
                if not chunk:
                    self._kill()
                    return "运行错误: sandbox worker exited unexpectedly", False, False
                self.rbuf += chunk


def _get_m01_worker() -> _M01SymPyWorker:
    global _m01_worker
    if _m01_worker is None:
        _m01_worker = _M01SymPyWorker()
    _m01_worker.start()
    return _m01_worker


def _stop_m01_worker() -> None:
    global _m01_worker
    w = _m01_worker
    if w is not None:
        w.stop()
atexit.register(_stop_m01_worker)


def _m01_generate_tokens(sess, tok, prompt_ids, max_new: int, on_piece=None, ctx_limit: int = None):
    ctx_limit = int(ctx_limit or M01_CTX_TOKENS)
    ids = [int(x) for x in prompt_ids]
    if len(ids) > max(64, ctx_limit - 32):
        ids = ids[-max(64, ctx_limit - 32):]
    gen_ids = []
    end_id = tok.token_to_id("<|end|>")
    pad_id = tok.token_to_id("<|pad|>")
    stop_ids = {x for x in (end_id if end_id is not None else 1, pad_id if pad_id is not None else 0) if x is not None}
    limit = max(1, min(int(max_new), ctx_limit - len(ids)))
    byte_table = _m01_token_bytes_table(tok) if on_piece is not None else None
    raw_bytes = bytearray()
    emitted_clean = ""  # exact decoded prefix already handed to on_piece
    for _ in range(limit):
        arr = np.array([ids + gen_ids], dtype=np.int64)
        logits = sess.run(None, {"input_ids": arr})[0]
        best = int(np.argmax(logits[0, -1, :]))
        del logits, arr
        if best in stop_ids:
            break
        gen_ids.append(best)
        if on_piece is not None:
            raw_bytes.extend(byte_table.get(best, b""))
            # Hold back incomplete trailing UTF-8 sequences (rendered as \ufffd) until bytes complete.
            cur_clean = raw_bytes.decode("utf-8", errors="replace").rstrip("\ufffd")
            piece = cur_clean[len(emitted_clean):]
            if piece:
                emitted_clean = cur_clean
                on_piece(piece)
    full_text = tok.decode(gen_ids)
    if on_piece is not None and len(full_text) > len(emitted_clean):
        on_piece(full_text[len(emitted_clean):])
    return gen_ids, full_text


def _m01_numeric_tuple(s: str):
    from fractions import Fraction
    toks = re.findall(r"-?\d+(?:\.\d+)?(?:/-?\d+)?", (s or "").strip())
    vals = []
    for t in toks:
        try:
            if "/" in t:
                a, b = t.split("/", 1)
                vals.append(Fraction(a) / Fraction(b))
            else:
                vals.append(Fraction(t))
        except Exception:
            return None
    return tuple(vals) if vals else None


def _m01_answers_agree(a: str, b: str) -> bool:
    ta, tb = _m01_numeric_tuple(a), _m01_numeric_tuple(b)
    if not ta or not tb or len(ta) != len(tb):
        return False
    from fractions import Fraction
    tol = Fraction(1, 10000)
    return all(abs(x - y) <= tol * max(Fraction(1), abs(y)) for x, y in zip(ta, tb))


def _run_m01_pipeline(question: str, sess, tok, say, usage_dict, prompt_mode: str = None):
    """Multi-round interleaved Thought -> Python/SymPy -> Tool feedback loop.

    - Each assistant turn maps to `round = assistant turn index` so the frontend renders
      interleaved [Thinking k -> Python k + output] cards in chronological order.
    - Loop continues while the model emits Python code (up to max_tool_calls executions);
      stops as soon as the model emits a non-code closing segment (`答：...`).
    - Context keeps the full `<|user|>...<|end|><|assistant|>` head and trims the OLDEST
      complete tool-exchange blocks only when exceeding `ctx_limit` (never cuts mid-segment).
    """
    cur_mid = _loaded_model_id or _active_model_id
    mcfg = catalog().get(cur_mid, {})
    if prompt_mode not in ("interleave", "tool"):
        prompt_mode = str(mcfg.get("m01_prompt_mode") or os.environ.get("M01_TOOL_PROMPT_MODE", "tool"))
    is_interleave_prompt = prompt_mode == "interleave"

    max_tool_calls = max(1, int(mcfg.get("m01_max_tool_calls") or M01_MAX_TOOL_CALLS))
    step_max_new = max(64, int(mcfg.get("m01_step_max_new") or M01_STEP_MAX_NEW))
    ctx_limit = max(512, int(mcfg.get("m01_ctx_tokens") or M01_CTX_TOKENS))
    reserve_gen = min(step_max_new, max(64, ctx_limit // 4))
    max_turns = max_tool_calls + 3

    t0 = time.time()
    tot_prompt_tok, tot_gen_tok = 0, 0

    def u():
        d = usage_dict()
        d["promptTokens"] = tot_prompt_tok
        d["generatedTokens"] = tot_gen_tok
        d["elapsedMs"] = int((time.time() - t0) * 1000)
        d["tokensPerSec"] = round(tot_gen_tok / max(d["elapsedMs"] / 1000.0, 1e-6), 2)
        return d

    worker = _get_m01_worker()
    head_ids = tok.encode("<|user|>" + _m01_user_text(question, mode=prompt_mode) + "<|end|><|assistant|>",
                          add_special_tokens=False).ids
    end_id = tok.token_to_id("<|end|>")
    end_id = int(end_id if end_id is not None else 1)
    turn_blocks = []  # completed `assistant body + <|end|> + <|tool|>fb<|end|><|assistant|>` token lists

    def current_context():
        nonlocal turn_blocks
        while turn_blocks:
            n = len(head_ids) + sum(len(b) for b in turn_blocks)
            if n <= ctx_limit - reserve_gen:
                break
            turn_blocks.pop(0)  # drop oldest completed exchange, keep question head intact
        ctx = list(head_ids)
        for b in turn_blocks:
            ctx.extend(b)
        return ctx

    tool_trace = []
    codes = []
    last_ok_out = ""
    last_ok = False
    ever_failed = False
    final_text = ""
    tool_calls = 0
    assistant_round = 0

    def _make_live_code_cb(r, turn_key):
        pending = []
        started = [False]

        def emit(piece):
            if not piece:
                return
            pending.append(piece)
            joined = "".join(pending)
            if not started[0]:
                if not joined.strip():
                    return  # never open a Python card for bare newlines/spaces
                started[0] = True
                say({"type": "code_start", "round": r, "turn": turn_key, "source": "python_sympy"})
                pending.clear()
                say({"type": "delta", "round": r, "turn": turn_key, "text": joined, "source": "python_sympy"})
            else:
                pending.clear()
                say({"type": "delta", "round": r, "turn": turn_key, "text": piece, "source": "python_sympy"})

        return emit

    while assistant_round < max_turns:
        assistant_round += 1
        r = assistant_round
        turn_key = tool_calls
        label = ("第 1 步：思考并编写 Python / SymPy 代码" if r == 1 else f"第 {r} 步：根据上一步结果继续推理")
        say({"type": "round_start", "round": r, "label": label, "source": "python_sympy"})
        say({"type": "stage", "round": r, "stage": "thinking", "label": "AI 正在思考…", "source": "python_sympy"})

        def _on_thought_start(rr=r):
            say({"type": "thought_start", "round": rr, "source": "python_sympy"})

        def _on_thought_delta(s, rr=r):
            if s:
                say({"type": "thought_delta", "round": rr, "source": "python_sympy", "text": s})

        def _on_thought_end(rr=r):
            say({"type": "thought_end", "round": rr, "source": "python_sympy"})

        parser = _M01StepStreamParser(_on_thought_start, _on_thought_delta, _on_thought_end,
                                      _make_live_code_cb(r, turn_key))
        ctx = current_context()
        g, txt = _m01_generate_tokens(sess, tok, ctx, step_max_new, on_piece=parser.feed, ctx_limit=ctx_limit)
        parser.flush()
        tot_prompt_tok += len(ctx)
        tot_gen_tok += len(g)
        code = _m01_extract_code(txt)

        if code is not None and tool_calls < max_tool_calls:
            fb, ok, timed_out = worker.exec_code(code, timeout=4.5)
            if ok:
                last_ok_out = fb[len("输出: "):].strip() if fb.startswith("输出: ") else ""
            else:
                ever_failed = True
            last_ok = ok
            codes.append(code)
            tool_trace.append({"round": r, "turn": turn_key, "thought": parser.thought_text(),
                               "code": code, "ok": ok, "feedback": fb})
            say({"type": "code_result", "round": r, "turn": turn_key, "code": code, "ok": ok,
                 "feedback": fb, "timed_out": timed_out, "source": "python_sympy"})
            tool_block = g + [end_id] + tok.encode(f"<|tool|>{fb}<|end|><|assistant|>", add_special_tokens=False).ids
            turn_blocks.append(tool_block)
            tool_calls += 1
            nxt_label = ("已收到计算结果，正在整理最终答案…" if r >= 2 else "已收到计算结果，模型正在核对或继续分步…")
            say({"type": "stage", "round": r, "stage": "verifying", "label": nxt_label, "source": "python_sympy"})
            continue

        if code is not None and tool_calls >= max_tool_calls:
            # Step budget exhausted: close the streamed Python card gracefully and force a short final answer.
            budget_msg = "已达到最大计算步数，此段代码未再执行；请根据上方已有计算结果直接写出最终答案"
            say({"type": "code_result", "round": r, "turn": turn_key, "code": code, "ok": False,
                 "feedback": budget_msg, "timed_out": False, "source": "python_sympy"})
            tool_trace.append({"round": r, "turn": turn_key, "thought": parser.thought_text(),
                               "code": code, "ok": False, "feedback": budget_msg})
            turn_blocks.append(g + [end_id] + tok.encode(f"<|tool|>{budget_msg}<|end|><|assistant|>",
                                                        add_special_tokens=False).ids)
            tail_ctx = current_context()
            g_fin, t_fin = _m01_generate_tokens(sess, tok, tail_ctx, 80, on_piece=None, ctx_limit=ctx_limit)
            tot_prompt_tok += len(tail_ctx)
            tot_gen_tok += len(g_fin)
            m_end_th = re.match(r"^\s*(?:思路|思考)\s*[:：]\s*([^\n]+)", t_fin or "")
            if m_end_th and m_end_th.group(1).strip():
                _m01_emit_thought_text(say, r, m_end_th.group(1))
            final_text = t_fin or ""
        else:
            # Model emitted no code: this is the closing answer segment (`答：...` or thought + `答：...`).
            final_text = txt
        break

    if not final_text.strip() and _m01_valid_numeric_answer(last_ok_out):
        final_text = f"答：{last_ok_out}"

    ans = _m01_extract_answer(final_text)
    used_stdout_fallback = False
    if (not _m01_valid_numeric_answer(ans)) and _m01_valid_numeric_answer(last_ok_out):
        ans = last_ok_out.strip()
        used_stdout_fallback = True
    if not _m01_valid_numeric_answer(ans):
        ans = None
    is_refusal = False
    refusal_text = ""
    if ans is None and _M01_REFUSE_RE.search(final_text or ""):
        is_refusal = True
        m_ref = re.search(r"答\s*[:：]\s*([^\n]+)", final_text or "")
        refusal_text = m_ref.group(1).strip() if m_ref else ""
        if not refusal_text:
            refusal_text = re.sub(r"^\s*思路\s*[:：][^\n]*\n?", "", (final_text or "").strip())[:200]

    if ans is None:
        verified = False
    elif used_stdout_fallback:
        verified = True
    elif _m01_valid_numeric_answer(last_ok_out):
        verified = bool(_m01_answers_agree(ans, last_ok_out))
    else:
        verified = None

    say({"type": "final", "answer": ans, "refusal": is_refusal, "refusal_text": refusal_text[:200], "verified": verified,
         "self_corrected": bool(ever_failed and last_ok), "rounds": len(tool_trace) or 1,
         "reason": None if ans is not None else "no_valid_numeric_answer",
         "answer_note": ("fallback_to_tool_stdout" if used_stdout_fallback else None),
         "candidate_answer": None,
         "source": "python_sympy", "prompt_mode": prompt_mode, "tool_mode": prompt_mode,
         "python_code": codes[-1] if codes else None,
         "code_blocks": codes, "tool_feedback": last_ok_out or None, "tool_trace": tool_trace,
         "raw_answer_text": final_text[:800], "usage": u()})


def catalog() -> dict:
    cat = dict(DEFAULT_MODEL_CATALOG)
    for src in ("file", "env"):
        raw = None
        try:
            if src == "file" and os.path.exists(MODEL_CATALOG_PATH):
                raw = json.load(open(MODEL_CATALOG_PATH, encoding="utf-8"))
            elif src == "env" and os.environ.get("MODEL_CATALOG_JSON"):
                raw = json.loads(os.environ["MODEL_CATALOG_JSON"])
        except Exception as e:
            print("model catalog parse error:", e, flush=True)
        if isinstance(raw, dict):
            for k, v in raw.items():
                if k in REMOVED_MODEL_IDS or k == "m01-pilot":
                    continue
                if isinstance(v, dict) and v.get("url"):
                    base = dict(cat.get(k, {}))
                    base.update(v)
                    cat[k] = base
    for k in REMOVED_MODEL_IDS:
        cat.pop(k, None)
    return cat


def model_path_for(mcfg: dict) -> str:
    fname = mcfg.get("file") or (os.path.basename(mcfg["url"].split("?")[0]) or "model.onnx")
    return os.path.join(MODEL_DIR, fname)


REMOVED_MODEL_IDS = {"95m-s6", "95m-s4", "30m-flash", "95m-s7"}


def cleanup_stale_weights(keep_paths=None) -> None:
    """Single-model disk cache: remove stale .tmp files and every .onnx weight except keep_paths."""
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        keep_abs = {os.path.abspath(p) for p in (keep_paths or []) if p}
        keep_sources = {p + ".source" for p in keep_abs}
        removed = 0
        freed = 0
        for name in sorted(os.listdir(MODEL_DIR)):
            p = os.path.join(MODEL_DIR, name)
            if not os.path.isfile(p):
                continue
            ap = os.path.abspath(p)
            is_weight = name.endswith(".onnx")
            is_tmp = name.endswith(".onnx.tmp")
            is_source = name.endswith(".onnx.source")
            if not (is_weight or is_tmp or is_source):
                continue
            if ap in keep_abs or ap in keep_sources:
                continue
            # Delete orphan/old weights, tmp partial downloads, and .source markers
            if is_weight or is_tmp or is_source:
                try:
                    sz = os.path.getsize(p)
                    os.remove(p)
                    removed += 1
                    freed += sz
                except OSError as e:
                    print("cleanup skip", p, repr(e), flush=True)
        print(f"cleanup_stale_weights: removed {removed} files, freed {freed/1024/1024:.1f} MB, kept {len(keep_abs)}", flush=True)
    except Exception as e:
        print("cleanup_stale_weights error:", repr(e), flush=True)


def ensure_model_file(mcfg: dict) -> str:
    import urllib.request
    path = model_path_for(mcfg)
    # Drop partial .tmp downloads from earlier failures (never drop current fallback .onnx here)
    try:
        for fn in os.listdir(MODEL_DIR):
            if fn.endswith(".onnx.tmp") and os.path.isfile(os.path.join(MODEL_DIR, fn)):
                try:
                    os.remove(os.path.join(MODEL_DIR, fn))
                except OSError:
                    pass
    except OSError:
        pass
    url = mcfg["url"]
    marker = path + ".source"
    prev = ""
    try:
        prev = open(marker).read().strip()
    except OSError:
        pass
    if os.path.exists(path) and prev == url and os.path.getsize(path) > 0:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    print("downloading model from", url, flush=True)
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    with open(marker, "w") as f:
        f.write(url)
    print("model downloaded:", path, os.path.getsize(path), "bytes", flush=True)
    return path


def _trim_memory() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _load_model(mid: str):
    cat = catalog()
    if mid not in cat:
        raise ValueError(f"unknown model_id '{mid}' (available: {', '.join(sorted(cat.keys()))})")
    mcfg = cat[mid]
    if mcfg.get("profile") == "m01":
        _ensure_m01_python_deps()
        path = ensure_model_file(mcfg)
        tpath = os.path.join(MODEL_DIR, mcfg.get("tokenizer_file") or "m01_tokenizer.json")
        tpath = _ensure_url_file(mcfg.get("tokenizer_url") or (
            "https://github.com/tryoooooofff/EEA-api/releases/download/nla-m01-pilot-v2/tokenizer.json"), tpath, min_size=100000)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        from tokenizers import Tokenizer
        tok_bpe = Tokenizer.from_file(tpath)
        _get_m01_worker()  # pre-warm SymPy sandbox before serving traffic
        print(f"m01 model loaded: id={mid} path={path} rss={rss_mb()}MB", flush=True)
        return sess, tok_bpe
    path = ensure_model_file(mcfg)
    if not os.path.exists(TOKENIZER_PATH):
        raise RuntimeError("tokenizer not found: " + TOKENIZER_PATH)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    # Low-RAM hosts (512 MB): with no KV cache every token has a new sequence length, so a
    # memory arena / cached mem patterns retain many large logits buffers (seq x 32k fp32).
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    sp = spm.SentencePieceProcessor(model_file=TOKENIZER_PATH)
    print(f"model loaded: id={mid} path={path}", flush=True)
    return sess, sp


def _unload_model() -> None:
    global _session, _sp, _loaded_model_id
    _session = None
    _sp = None
    _loaded_model_id = None
    _stop_m01_worker()
    _trim_memory()


def _switch_model_locked(target_id: str) -> dict:
    """Must be called while holding _lock: guarantees no inference is running and old model is freed first."""
    global _session, _sp, _active_model_id, _loaded_model_id, _last_switch_ts
    target_id = LEGACY_FLASH_TO_M01.get(target_id, target_id)
    cat = catalog()
    if target_id not in cat:
        raise ValueError(f"unknown model_id '{target_id}'")
    now = time.time()
    if target_id == _active_model_id and _session is not None and _loaded_model_id == target_id:
        return {"ok": True, "active": target_id, "previous": target_id, "changed": False,
                "rss_now_mb": rss_mb(), "models": [list_models_entry(k, v) for k, v in cat.items()]}
    if now - _last_switch_ts < MODEL_SWITCH_COOLDOWN:
        raise RuntimeError(f"please wait a few seconds between model switches (cooldown {int(MODEL_SWITCH_COOLDOWN)}s)")

    prev_id = _active_model_id
    rss_before = rss_mb()
    t0 = time.time()
    # 1) drop old ONNX session -> GC -> return arenas to OS
    _unload_model()
    rss_after_unload = rss_mb()

    # 2) load target; on failure roll back to previous model
    try:
        sess, sp = _load_model(target_id)
    except Exception as e:
        print("model switch failed:", repr(e), "attempting rollback to", prev_id, flush=True)
        _unload_model()
        if prev_id and prev_id != target_id:
            try:
                sess, sp = _load_model(prev_id)
                _session, _sp, _loaded_model_id = sess, sp, prev_id
                _active_model_id = prev_id
            except Exception as e2:
                print("rollback failed:", repr(e2), flush=True)
        raise RuntimeError(f"load model '{target_id}' failed (rolled back to '{_active_model_id}'): {str(e)[:160]}") from e

    _session, _sp, _loaded_model_id = sess, sp, target_id
    _active_model_id = target_id
    # Keep only the now-active model's weight on disk (free previous model's ~170MB immediately)
    try:
        cleanup_stale_weights(keep_paths={model_path_for(catalog()[target_id])})
    except Exception as e:
        print("post-switch cleanup error:", repr(e), flush=True)
    _last_switch_ts = time.time()
    load_ms = int((time.time() - t0) * 1000)
    print(f"model switched {prev_id} -> {target_id}, rss {rss_before} -> {rss_after_unload} (unloaded) -> {rss_mb()} MB", flush=True)
    return {"ok": True, "active": target_id, "previous": prev_id, "changed": True,
            "rss_before_mb": rss_before, "rss_after_unload_mb": rss_after_unload, "rss_now_mb": rss_mb(),
            "load_ms": load_ms, "models": [list_models_entry(k, v) for k, v in cat.items()]}


def switch_model(target_id: str) -> dict:
    with _lock:
        return _switch_model_locked(target_id)


def list_models_entry(mid: str, mcfg: dict) -> dict:
    p = model_path_for(mcfg)
    return {"id": mid, "label": mcfg.get("label", mid), "profile": mcfg.get("profile", "v2"),
            "active": mid == _active_model_id, "loaded_in_memory": mid == _loaded_model_id and _session is not None,
            "cached_on_disk": os.path.exists(p), "planned": bool(mcfg.get("planned", False))}


def list_models() -> dict:
    cat = catalog()
    return {"active": _active_model_id, "loaded_in_memory": _loaded_model_id, "rss_mb": rss_mb(),
            "allow_switch": ALLOW_MODEL_SWITCH,
            "models": [list_models_entry(k, v) for k, v in cat.items()]}


def init():
    global _session, _sp, _loaded_model_id, _active_model_id
    ensure_db_async()
    _cat0 = catalog()
    if _active_model_id not in _cat0:
        _fb = "m01-pilot" if "m01-pilot" in _cat0 else sorted(_cat0.keys())[0]
        print(f"active model '{_active_model_id}' not in catalog, falling back to '{_fb}'", flush=True)
        _active_model_id = _fb
    try:
        _mcfg0 = catalog()[_active_model_id]
        cleanup_stale_weights(keep_paths={model_path_for(_mcfg0)})
    except Exception:
        cleanup_stale_weights()
    with _lock:
        sess, sp = _load_model(_active_model_id)
        _session, _sp, _loaded_model_id = sess, sp, _active_model_id
    print("model loaded:", _loaded_model_id, "inputs:", [i.name for i in _session.get_inputs()], flush=True)


ERROR_CODES = (
    "missing_operand", "missing_cond", "halluc_cond", "div_zero",
    "expr_syntax", "dup_operand", "wrong_op", "verify_eq", "type_int",
    "formula_structure", "repair_not_targeted", "stage_mismatch",
)


def classify_error(v: dict) -> str:
    """Map a failed verification dict to one of the closed error codes."""
    issues = set(v.get("issues", []))
    if "stage_mismatch" in issues:
        return "stage_mismatch"
    if "formula_structure_fail" in issues:
        return "formula_structure"
    if "repair_not_targeted" in issues:
        return "repair_not_targeted"
    if "calc_error" in issues or "no_expression" in issues:
        ck = v.get("calc_kind") or "expr_syntax"
        if ck in ("div_zero", "missing_operand"):
            return ck
        return "expr_syntax"
    if "cond_not_in_problem" in issues:
        return "halluc_cond"
    if "duplicate_condition_value" in issues:
        return "dup_operand"
    if "expr_not_from_conditions" in issues:
        # Expression uses a number not in Ci: if that number is in the problem, a condition was missed
        non_dist_vals = [c[1] for c in (v.get("conds") or []) if not c[2]]
        q_nums = v.get("q_nums_cache")
        return "missing_cond" if non_dist_vals else "missing_cond"
    if v.get("missing"):
        return "missing_cond"
    if "unused_condition" in issues:
        return "missing_cond"
    if not v.get("count_ok", True):
        return "missing_cond"
    if v.get("repeat_vals"):
        return "dup_operand"
    if "not_integer" in issues:
        return "type_int"
    if "verify_fail" in issues:
        return "verify_eq"
    if "answer_mismatch" in issues:
        return "wrong_op"
    return "wrong_op"


def compact_r1_for_round2(v: dict) -> tuple:
    """Compact Round-2 context + short actionable Tool feedback (identical in app.py and training)."""
    fields = v.get("fields") or {}
    conds = v.get("conds") or []
    lines, seen_vals = [], set()
    for name, val, ignored in conds:
        if ignored:
            continue
        fv = float(val)
        if fv in seen_vals:
            continue
        seen_vals.add(fv)
        key = f"n{len(lines) + 1}={num_str(val)}"
        lines.append(f"C{len(lines) + 1}: {key}")
        if len(lines) >= 6:
            break
    # Keep Count consistent with the deduplicated C lines shown in the compact context
    lines.append(f"Count: {len(lines)}")
    lines.insert(0, "Stage: SOLVE")
    if fields.get("Goal"):
        lines.append(f"Goal: {str(fields['Goal'])[:30]}")
    if fields.get("Expression"):
        lines.append(f"Expression: {str(fields['Expression'])[:120]}")
    if fields.get("Answer"):
        m = re.search(r"-?\d+(?:\.\d+)?", fields["Answer"])
        if m:
            lines.append(f"Answer: {m.group(0)}")
    compact_attempt = "\n".join(lines)[:760]

    code = classify_error(v)
    parts = [f"err={code}", f"expr_value={num_str(v['expr_value']) if v.get('expr_value') is not None else 'error'}", "verdict=FAIL"]
    fixes = []
    if v.get("formula_structure_fail"):
        fixes.append("restore_formula_skeleton=" + str(v["formula_structure_fail"]))
    if v.get("repair_target_fail"):
        fixes.append("targeted_patch_only=" + str(v["repair_target_fail"]))
    if code == "missing_operand":
        fixes.append("fill_missing_number_in_expr")
    elif code == "div_zero":
        fixes.append("replace_zero_divisor_with_problem_number")
    elif code == "expr_syntax":
        fixes.append("rewrite_valid_expression")
    elif code == "halluc_cond":
        fixes.append("remove_extra_condition_C")
        if v.get("expr_value") is not None and not v.get("expr_not_from_ci"):
            fixes.append("keep_expression")
    elif code == "dup_operand":
        fixes.append("remove_duplicate_C")
        if v.get("expr_value") is not None and not v.get("expr_not_from_ci"):
            fixes.append("keep_expression")
    if "not_integer" in (v.get("issues") or []) and v.get("expr_value") is not None:
        fixes.append("Type_field_should_be_decimal")
        if not v.get("expr_not_from_ci"):
            fixes.append("keep_expression")
    if v.get("outside"):
        fixes.append("outside_C=[" + ",".join(v["outside"][:4]) + "]")
    if v.get("expr_not_from_ci"):
        fixes.append("expr_not_in_C=[" + ",".join(v["expr_not_from_ci"][:4]) + "]")
    if v.get("missing"):
        fixes.append("missing=[" + ",".join(v["missing"][:5]) + "]")
    if v.get("unused"):
        fixes.append("unused_C=[" + ",".join(v["unused"][:4]) + "]")
        fixes.append("use_all_C_in_expr")
    if v.get("dup_vals"):
        fixes.append("dup_C=[" + ",".join(v["dup_vals"][:3]) + "]")
    if not v.get("count_ok", True):
        fixes.append("Count!=C_lines")
    if v.get("verify_ok") is False and code in ("verify_eq", "wrong_op"):
        fixes.append("check_operator_in_expr")
    if fixes:
        parts.append("fix=" + "; ".join(fixes)[:200])
    return compact_attempt, "Tool: " + "; ".join(parts)


def _compact_r1_for_round2(v: dict):
    return compact_r1_for_round2(v)


def _answer_complete(txt, pa):
    """True when an Answer line is finished (newline after it, or complete number with no trailing newline)."""
    if pa == -1:
        return False
    tail = txt[pa + 8:]
    if "\n" in tail:
        return True
    return bool(re.search(r"Answer:\s*-?\d+(?:\.\d+)?\s*$", txt[pa:])) and len(tail) >= 8


def _is_looping(prev_text: str, gen_count: int) -> bool:
    if gen_count < 24 or gen_count % 4 != 0:
        return False
    from collections import Counter
    nl = [ln.strip() for ln in prev_text.splitlines() if ln.strip()]
    if nl and Counter(nl[-12:]).most_common(1)[0][1] >= 3:
        return True
    if len(prev_text) >= 48:
        tail = prev_text[-48:]
        if tail[-16:] == tail[-32:-16] == tail[-48:-32]:
            return True
    return False


def generate_text(prompt: str, on_piece=None, sess=None, sp=None, max_new=None, ctx_len=None):
    """Greedy decode with v2 stop rule + repetition guard and bounded sequence length.

    No KV cache: full-prefix forward runs per token, so we must keep total seq length bounded
    to avoid huge seq x vocab logits buffers and O(L^2) CPU cost on 1 vCPU / 512 MB.
    """
    sess = sess if sess is not None else _session
    sp = sp if sp is not None else _sp
    max_new = max_new or MAX_NEW_TOKENS
    ctx_len = ctx_len or CTX_LEN
    prompt_ids = list(sp.encode(prompt))
    max_prompt = max(64, ctx_len - max_new - 4)
    if len(prompt_ids) > max_prompt:
        # Keep head (conditions) and tail (question sentence) if prompt alone is too long
        head_n = int(max_prompt * 0.7)
        tail_n = max_prompt - head_n
        prompt_ids = prompt_ids[:head_n] + prompt_ids[-tail_n:]
    sess_inputs = sess.get_inputs()
    input_name = sess_inputs[0].name
    input_names = {i.name for i in sess_inputs}
    prev_text = ""
    gen_ids = []
    gen_count = 0

    if "past_kv" in input_names and "past_k_0" not in input_names:
        # Packed KV-cache ONNX: single tensor past_kv [2*n_layers, B, nh, P, hd] -> [logits, present_kv]
        pk_spec = next(i for i in sess_inputs if i.name == "past_kv").shape
        n_layers = (int(pk_spec[0]) // 2) if isinstance(pk_spec[0], int) else 8
        nh = int(pk_spec[2]) if isinstance(pk_spec[2], int) else 6
        hd = int(pk_spec[4]) if isinstance(pk_spec[4], int) else 64
        past = np.zeros((2 * n_layers, 1, nh, 0, hd), dtype=np.float32)
        cur_in = np.array([[BOS_ID] + prompt_ids], dtype=np.int64)
        sp_pos = np.array([0], dtype=np.int64)
        cur_len = len(prompt_ids) + 1
        limit = min(max_new, max(1, ctx_len - cur_len - 1))
        for _ in range(limit):
            outs = sess.run(None, {"input_ids": cur_in, "start_pos": sp_pos, "past_kv": past})
            logits, past = outs[0], outs[1]
            best = int(np.argmax(logits[0, -1, :]))
            del outs, logits
            if best == EOS_ID:
                break
            gen_ids.append(best)
            gen_count += 1
            cur_in = np.array([[best]], dtype=np.int64)
            sp_pos = np.array([cur_len], dtype=np.int64)
            cur_len += 1
            cur = sp.decode_ids(gen_ids)
            piece = cur[len(prev_text):]
            prev_text = cur
            if piece and on_piece is not None:
                on_piece(piece)
            pa = prev_text.rfind("\nAnswer:")
            if _answer_complete(prev_text, pa):
                break
            st = prev_text.lstrip()
            if st.lower().startswith("confirm") and "\n" in st:
                break
            if _is_looping(prev_text, gen_count):
                break
        return prev_text.strip(), prompt_ids, gen_count

    if "past_k_0" in input_names:
        # KV-cache ONNX fast path: prefill full prompt once, then decode 1 token per step.
        past_specs = {i.name: i for i in sess_inputs}
        n_layers = sum(1 for n in input_names if n.startswith("past_k_"))
        k0_shape = past_specs["past_k_0"].shape
        nh = int(k0_shape[1]) if isinstance(k0_shape[1], int) else 6
        hd = int(k0_shape[3]) if isinstance(k0_shape[3], int) else 64
        past = {}
        for i in range(n_layers):
            past[f"past_k_{i}"] = np.zeros((1, nh, 0, hd), dtype=np.float32)
            past[f"past_v_{i}"] = np.zeros((1, nh, 0, hd), dtype=np.float32)
        cur_in = np.array([[BOS_ID] + prompt_ids], dtype=np.int64)
        sp_pos = np.array([0], dtype=np.int64)
        cur_len = len(prompt_ids) + 1
        limit = min(max_new, max(1, ctx_len - cur_len - 1))
        for _ in range(limit):
            outs = sess.run(None, {"input_ids": cur_in, "start_pos": sp_pos, **past})
            logits = outs[0]
            best = int(np.argmax(logits[0, -1, :]))
            for j in range(n_layers):
                past[f"past_k_{j}"] = outs[1 + 2 * j]
                past[f"past_v_{j}"] = outs[2 + 2 * j]
            del outs, logits
            if best == EOS_ID:
                break
            gen_ids.append(best)
            gen_count += 1
            cur_in = np.array([[best]], dtype=np.int64)
            sp_pos = np.array([cur_len], dtype=np.int64)
            cur_len += 1
            cur = sp.decode_ids(gen_ids)
            piece = cur[len(prev_text):]
            prev_text = cur
            if piece and on_piece is not None:
                on_piece(piece)
            pa = prev_text.rfind("\nAnswer:")
            if _answer_complete(prev_text, pa):
                break
            st = prev_text.lstrip()
            if st.lower().startswith("confirm") and "\n" in st:
                break
            if _is_looping(prev_text, gen_count):
                break
        return prev_text.strip(), prompt_ids, gen_count

    ids = [BOS_ID] + prompt_ids
    limit = min(max_new, max(1, ctx_len - len(ids)))
    for _ in range(limit):
        arr = np.array([ids], dtype=np.int64)
        logits = sess.run(None, {input_name: arr})[0]
        best = int(np.argmax(logits[0, -1, :]))
        del logits, arr
        if best == EOS_ID:
            break
        ids.append(best)
        gen_ids.append(best)
        gen_count += 1
        cur = sp.decode_ids(gen_ids)
        piece = cur[len(prev_text):]
        prev_text = cur
        if piece and on_piece is not None:
            on_piece(piece)
        pa = prev_text.rfind("\nAnswer:")
        if _answer_complete(prev_text, pa):
            break
        st = prev_text.lstrip()
        if st.lower().startswith("confirm") and "\n" in st:
            break
        if _is_looping(prev_text, gen_count):
            break
    return prev_text.strip(), prompt_ids, gen_count


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def pick_from_verify(v: dict):
    """Evidence-based choice between calculator(Expression) and model's Answer field.

    Trust Expression when its structure is sound (Verify inverse equation holds,
    no numbers outside C1..Cn, all problem conditions present). When Expression
    looks hallucinated/untrustworthy, fall back to the model's Answer field value
    and expose the other candidate as alternative_answer.
    """
    expr_v = v.get("expr_value")
    ans_v = None
    try:
        ans_v = float(str(v.get("fields", {}).get("Answer", "")).strip())
    except Exception:
        ans_v = None
    # Calculator value of Expression is exact arithmetic; always prefer it over model mental-math
    # Answer field whenever Expression evaluates. Soft issues (verify/count/missing conditions)
    # mark the result unverified for display, not grounds to hide the calculator value.
    if expr_v is not None:
        alt = ans_v if (ans_v is not None and abs(ans_v - expr_v) > 1e-6) else None
        return expr_v, alt, "calculator_expression"
    if ans_v is not None:
        return ans_v, None, "answer_field_fallback"
    return None, None, "none"


def run_inference(question: str, mode: str = "v2", emit=None):
    mode = mode if mode in ("v2", "single", "raw", "interleave", "tool") else "v2"
    sess, sp = _session, _sp
    cur_mid = _loaded_model_id or _active_model_id
    mcfg = catalog().get(cur_mid, {})
    is_small = "30m" in str(cur_mid) or mcfg.get("file", "").startswith("model30m")
    m_cap = 176 if is_small else MAX_NEW_TOKENS_CAP
    m_max_new = min(int(mcfg.get("max_new_tokens", MAX_NEW_TOKENS)), m_cap)
    m_ctx = min(int(mcfg.get("ctx_len", CTX_LEN)), CTX_LEN)
    profile = mcfg.get("profile", "v2")

    def gen(prompt, cb):
        return generate_text(prompt, cb, sess=sess, sp=sp, max_new=m_max_new, ctx_len=m_ctx)

    def say(ev):
        if emit is not None:
            emit(ev)

    t0 = time.time()
    tot_prompt_tok, tot_gen_tok = 0, 0

    m_label = re.sub(r"\s*\(\d+M\)\s*$", "", str(mcfg.get("label") or cur_mid))

    def usage_dict():
        ms = int((time.time() - t0) * 1000)
        return {"promptTokens": tot_prompt_tok, "generatedTokens": tot_gen_tok, "model": cur_mid,
                "model_label": m_label,
                "elapsedMs": ms, "tokensPerSec": round(tot_gen_tok / max(ms / 1000, 1e-6), 2), "mode": mode}

    # Pure arithmetic fast-path (calculator only, no model call)
    q_clean = question.strip().rstrip("？?").replace("=", "").replace("＝", "").strip()
    if mode == "v2" and re.fullmatch(r"[0-9\s+\-*/().]+", q_clean) and re.search(r"[+\-*/]", q_clean):
        say({"type": "stage", "stage": "fetching_tool", "label": "纯算式识别 · 直接调用计算器"})
        say({"type": "tool_call", "round": 1, "tool": "calculator", "expression": q_clean})
        try:
            res = safe_calc(q_clean)
            ok, err = True, None
        except Exception as e:
            res, ok, err = None, False, str(e)[:120]
        res_num = float(res) if ok else None
        say({"type": "tool_result", "round": 1, "ok": ok, "result": res_num, "error": err, "feedback": "calculator direct"})
        say({"type": "final", "answer": num_str(res) if ok else None, "verified": ok, "self_corrected": False,
             "rounds": 1, "reason": None if ok else "calc_error", "candidate_answer": None,
             "trace": {"expression": q_clean, "tool_result": res_num}, "usage": usage_dict()})
        return

    if profile == "m01":
        m01_pm = mode if mode in ("interleave", "tool") else None
        _run_m01_pipeline(question, sess, sp, say, usage_dict, prompt_mode=m01_pm)
        return
    if mode in ("interleave", "tool"):
        mode = "v2"

    if mode == "raw":
        zh = bool(re.search(r"[\u4e00-\u9fff]", question))
        full = f"用户：{question}\n助手：" if zh else f"User: {question}\nAssistant:"
        say({"type": "round_start", "round": 1, "label": "Raw · 自由生成"})
        p, _, gen = gen(full, lambda s: say({"type": "delta", "round": 1, "text": s}))
        tot_prompt_tok += len(p); tot_gen_tok += gen
        say({"type": "final", "answer": p, "verified": None, "self_corrected": False, "rounds": 1,
             "trace": {"raw": p}, "usage": usage_dict()})
        return

    if profile == "legacy" and mode == "v2":
        # Fallback single-pass calculator extraction for older non-v2 checkpoints
        legacy_instr = (" Read the problem. On separate lines write Known, Goal, Plan, and Expression. "
                        "Use +, -, *, / and parentheses for Expression.")
        full = f"User: {question}{legacy_instr}\nAssistant:"
        say({"type": "round_start", "round": 1, "label": f"Legacy 单轮抽取 ({cur_mid})"})
        p, _, gen = gen(full, lambda s: say({"type": "delta", "round": 1, "text": s}))
        tot_prompt_tok += len(p); tot_gen_tok += gen
        expr = None
        for line in p.splitlines():
            if line.strip().startswith("Expression:"):
                expr = line.split(":", 1)[1].strip()
        try:
            val = safe_calc(expr) if expr else None
        except Exception:
            val = None
        say({"type": "final", "answer": str(val) if val is not None else p[:200], "verified": None,
             "self_corrected": False, "rounds": 1, "trace": {"raw": p, "expression": expr}, "usage": usage_dict()})
        return

    def cand_tier(v, src):
        if v["verdict"] == "PASS" and src == "calculator_expression":
            return 3
        if src == "calculator_expression":
            return 2
        if src == "answer_field_fallback":
            return 1
        return 0

    def run_core(q_text, round_base=0, label_prefix="", extra_context=None, extra_allowed=None, strict_missing=True):
        nonlocal tot_prompt_tok, tot_gen_tok
        attempts, verdicts, feedbacks, fields_list = [], [], [], []
        r1 = round_base + 1
        l1 = f"{label_prefix}条件抽取与校验"
        say({"type": "round_start", "round": r1, "label": l1})
        say({"type": "stage", "round": r1, "stage": "thinking", "label": "Round 1 · 模型正在列出条件与表达式…"})
        a1, p1, g1 = gen(round1_prompt(q_text, extra_context),
                         lambda stxt: say({"type": "delta", "round": r1, "text": stxt}))
        tot_prompt_tok += len(p1); tot_gen_tok += g1
        say({"type": "stage", "round": r1, "stage": "verifying", "label": "Tool verify · 正在校验表达式与逆运算…"})
        v1 = verify_attempt(a1, q_text, strict_missing=strict_missing, extra_allowed=extra_allowed,
                            expect_stage=STAGE_SOLVE)
        chg1 = None
        if v1["verdict"] != "PASS":
            a1, v1, chg1 = improve_attempt_expression(a1, q_text, strict_missing=strict_missing, extra_allowed=extra_allowed,
                                                      expect_stage=STAGE_SOLVE)
        a1 = apply_det_keyword(q_text, a1)
        say({"type": "attempt_text", "round": r1, "text": a1})
        val1, alt1, src1 = pick_from_verify(v1)
        tier1 = cand_tier(v1, src1)
        v_label1 = "PASS" if v1["verdict"] == "PASS" else ("CALC" if v1["expr_value"] is not None else "FAIL")
        fb1 = v1["feedback"] + f" | selected={src1}" + (f" | expr_rerank: {chg1[0]} -> {chg1[1]}" if chg1 else "")
        say({"type": "verify", "round": r1, "verdict": v_label1, "strict_verdict": v1["verdict"], "issue": v1["issue"], "feedback": fb1, "expr_value": v1["expr_value"]})
        say({"type": "tool_result", "round": r1, "ok": val1 is not None, "result": val1, "feedback": fb1})
        attempts.append(a1); verdicts.append(v1["verdict"]); feedbacks.append(fb1); fields_list.append(v1["fields"])

        best = (v1, val1, alt1, src1, tier1)
        used_rounds = 1
        self_corr = False

        if mode != "single" and v1["verdict"] != "PASS":
            r2 = round_base + 2
            l2 = f"{label_prefix}根据工具反馈自我纠错"
            say({"type": "round_start", "round": r2, "label": l2})
            say({"type": "stage", "round": r2, "stage": "thinking", "label": "Round 2 · 根据校验器反馈重写条件与表达式…"})
            c1_txt, c1_fb = _compact_r1_for_round2(v1)
            a2, p2, g2 = gen(round2_prompt(q_text, c1_txt, c1_fb, extra_context),
                             lambda stxt: say({"type": "delta", "round": r2, "text": stxt}))
            tot_prompt_tok += len(p2); tot_gen_tok += g2
            say({"type": "stage", "round": r2, "stage": "verifying", "label": "Tool verify · 复核第二轮…"})
            v2 = verify_attempt(a2, q_text, strict_missing=strict_missing, extra_allowed=extra_allowed,
                            expect_stage=STAGE_REPAIR, prev_attempt=a1)
            chg2 = None
            if v2["verdict"] != "PASS":
                a2, v2, chg2 = improve_attempt_expression(a2, q_text, strict_missing=strict_missing,
                                                         extra_allowed=extra_allowed, prev_text=a1,
                                                         expect_stage=STAGE_REPAIR, prev_attempt=a1)
            a2 = apply_det_keyword(q_text, a2)
            say({"type": "attempt_text", "round": r2, "text": a2})
            val2, alt2, src2 = pick_from_verify(v2)
            tier2 = cand_tier(v2, src2)
            v_label2 = "PASS" if v2["verdict"] == "PASS" else ("CALC" if v2["expr_value"] is not None else "FAIL")
            fb2 = v2["feedback"] + f" | selected={src2}" + (f" | expr_rerank: {chg2[0]} -> {chg2[1]}" if chg2 else "")
            say({"type": "verify", "round": r2, "verdict": v_label2, "strict_verdict": v2["verdict"], "issue": v2["issue"], "feedback": fb2, "expr_value": v2["expr_value"]})
            say({"type": "tool_result", "round": r2, "ok": val2 is not None, "result": val2, "feedback": fb2})
            attempts.append(a2); verdicts.append(v2["verdict"]); feedbacks.append(fb2); fields_list.append(v2["fields"])
            used_rounds = 2
            if tier2 >= tier1:
                if val2 is not None and val2 != val1:
                    self_corr = True
                best = (v2, val2, alt2, src2, tier2)

        bv, val, alt, src, tier = best
        trusted = tier >= 2 and val is not None
        out_val = val if val is not None else None
        return {
            "value": out_val,
            "answer": num_str(out_val) if out_val is not None else None,
            "candidate": None,
            "verified": bv["verdict"] == "PASS",
            "trusted": trusted,
            "self_corrected": self_corr,
            "rounds": used_rounds,
            "source": src,
            "trace": {"attempts": attempts, "fields": bv["fields"], "expression": bv["fields"].get("Expression"),
                      "tool_result": bv["expr_value"], "answer_field": bv["fields"].get("Answer"),
                      "verdicts": verdicts, "feedback": feedbacks, "source": src},
        }

    # Multi-part questions: split (1)(2)(3) and solve sequentially with prior answers available
    stem, parts = split_subquestions(question) if mode in ("v2", "single") else (question, [])
    if len(parts) >= 2:
        lines, traces, prior_vals, resolved_vals = [], [], [], []
        all_verified = True
        any_sc = False
        tot_rounds = 0
        for i, part in enumerate(parts):
            q_text = (stem + " " + part).strip() if stem else part
            ctx = None
            good_prior = [v for v in prior_vals if v is not None]
            if good_prior:
                pairs = ", ".join(f"part {chr(65+k)} = {num_str(v)}" for k, v in enumerate(good_prior))
                ctx = f"Previous parts' verified answers: {pairs}."
            res = run_core(q_text, round_base=tot_rounds, label_prefix=f"Part ({i+1}) · ",
                           extra_context=ctx, extra_allowed=prior_vals, strict_missing=False)
            tot_rounds += res["rounds"]
            if res["answer"] is not None:
                lines.append(f"（{i+1}）{res['answer']}")
                prior_vals.append(res["value"])
                resolved_vals.append(res["value"])
            else:
                lines.append(f"（{i+1}）未通过校验，无法给出确定结果")
                prior_vals.append(None)
            all_verified = all_verified and res["verified"]
            any_sc = any_sc or res["self_corrected"]
            traces.append(res["trace"])
        _trim_memory()
        say({"type": "final", "answer": "\n".join(lines), "verified": all_verified,
             "self_corrected": any_sc, "rounds": tot_rounds,
             "reason": None if len(resolved_vals) == len(parts) else "partial_unverified",
             "alternative_answer": None, "source": "multi_part", "candidate_answer": None,
             "trace": {"subquestions": parts, "parts": traces}, "usage": usage_dict()})
        return

    r = run_core(question)
    _trim_memory()
    say({"type": "final", "answer": r["answer"], "verified": r["verified"],
         "self_corrected": r["self_corrected"], "rounds": r["rounds"],
         "reason": (None if r["verified"] else ("unverified_candidate" if r["answer"] is not None else "verification_failed")),
         "alternative_answer": None, "source": r["source"],
         "candidate_answer": r["candidate"], "trace": r["trace"], "usage": usage_dict()})


HTML_PAGE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EAA Studio · v2 Self-Correcting</title>
<script>try{var t=localStorage.getItem("eea_theme")||"dark";if(t==="auto")t=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";document.documentElement.dataset.theme=t;}catch(e){document.documentElement.dataset.theme="dark";}</script>
<style>
:root{color-scheme:dark;--bg:#0a0d14;--sb:#0e131d;--panel:#121826;--border:#222b3d;--text:#e8edf7;--muted:#8b97ab;--acc:#4f7cff;--ok:#34d399;--err:#f87171;--warn:#fbbf24}
*{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:#283652 transparent}
::-webkit-scrollbar{width:9px;height:9px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:#222f47;border-radius:999px;border:2px solid transparent;background-clip:padding-box}
::-webkit-scrollbar-thumb:hover{background:#3a527e;background-clip:padding-box}
::-webkit-scrollbar-corner{background:transparent}
body{margin:0;font-family:Inter,system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--text);display:flex;height:100vh;overflow:hidden}
aside{width:236px;background:var(--sb);border-right:1px solid var(--border);display:flex;flex-direction:column;padding:18px 14px;min-height:0}
.side-head,.sub{flex-shrink:0}
.sess-list{flex:1;min-height:0;overflow-y:auto;overscroll-behavior:contain;padding:0 2px 6px}
.brand{font-weight:700;font-size:16px;letter-spacing:0;color:var(--text)}
.sub{font-size:11px;color:var(--muted);margin:4px 0 18px}
.side-head{display:flex;align-items:center;justify-content:space-between;gap:6px}
.side-toggle{background:transparent;border:1px solid transparent;color:#7e8ca6;border-radius:8px;width:28px;height:28px;display:inline-flex;align-items:center;justify-content:center;flex-shrink:0;cursor:pointer;padding:0;transition:.15s}
.side-toggle:hover{background:#182236;color:#dbe6fb;border-color:var(--border)}
body.side-collapsed aside{display:none}
button{font-family:inherit;cursor:pointer}
.btn{background:#2b5ce6;color:#fff;border:1px solid #2b5ce6;border-radius:7px;padding:8px 15px;font-size:13px;font-weight:500;transition:background .12s,border-color .12s}.btn:hover{background:#244ec7;border-color:#244ec7}
.btn:disabled{opacity:.5;cursor:not-allowed}
.btn.ghost{background:transparent;color:var(--text);border:1px solid var(--border);font-weight:500}.btn.ghost:hover{background:#182030;border-color:#33425c}
.btn.sm{padding:5px 11px;font-size:12px}
.sess{display:flex;align-items:center;gap:4px;padding:8px 9px;border-radius:8px;font-size:12.5px;color:#b7c3d8;cursor:pointer;margin-top:6px}
.sess:hover{background:#161e2e}.sess.active{background:#1c2842;color:#fff}
.sess.pinned{border:1px solid #2c3d63;background:#131c2f}
.sess-title{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.s-btn{border:0;background:transparent;color:#7e8ca6;padding:2px 4px;border-radius:5px;line-height:1;opacity:.6;cursor:pointer;display:inline-flex;align-items:center;justify-content:center}
.sess:hover .s-btn{opacity:1}
.s-btn:hover{background:#22304d;color:#fff}
.s-btn.on{color:#7aa2ff;opacity:1}
.s-btn.del:hover{background:rgba(248,113,113,.18);color:#f87171}
.live-time{margin-left:auto;color:#7f93b8;font-size:11.5px;font-variant-numeric:tabular-nums;flex-shrink:0}
.sess-empty{font-size:12px;color:#556078;margin-top:8px}
.side-foot{flex-shrink:0;margin-top:auto;padding-top:12px;border-top:1px solid var(--border)}
.key-pill{font-size:12px;color:#9fb3d9;word-break:break-all}
.acc-ava{width:22px;height:22px;border-radius:50%;background:#23314d;color:#cbd8f5;font-size:11px;font-weight:700;display:inline-flex;align-items:center;justify-content:center;flex-shrink:0}
.acc-menu{position:fixed;width:210px;background:#131a28;border:1px solid #28344b;border-radius:12px;padding:6px;z-index:90;box-shadow:0 14px 36px rgba(0,0,0,.5)}
.acc-menu-head{padding:8px 10px 9px;font-size:12px;color:#a9b9d6;border-bottom:1px solid #202b40;margin-bottom:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.acc-item{width:100%;display:flex;align-items:center;gap:9px;background:transparent;border:0;color:#dbe6fb;font-size:13px;padding:8px 10px;border-radius:8px;cursor:pointer;text-align:left;font-family:inherit}
.acc-item:hover{background:#1c263b}
.acc-item.danger{color:#f0a3ad}
.acc-item.danger:hover{background:rgba(248,113,113,.1)}
.acc-item svg{width:15px;height:15px;color:#8b97ab;flex-shrink:0}
.acc-item.danger svg{color:#f0a3ad}
.acc-sep{height:1px;background:#202b40;margin:5px 4px}
.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:12px 0 14px}
.stat-box{background:#0f1624;border:1px solid var(--border);border-radius:11px;padding:11px 12px}
.stat-box .sv{font-size:20px;font-weight:800;color:#e8f1ff;font-variant-numeric:tabular-nums}
.stat-box .sl{font-size:11.5px;color:var(--muted);margin-top:3px}
.swi-row{display:flex;align-items:center;justify-content:space-between;padding:9px 0;font-size:13px;color:#dbe6fb}
.swi-row input{width:auto;margin:0}
main{flex:1;display:flex;flex-direction:column;min-width:0}
header{display:flex;align-items:center;gap:10px;padding:14px 24px;border-bottom:1px solid var(--border);background:rgba(12,16,25,.8)}
header h1{font-size:15px;margin:0;font-weight:700}
.badge{font-size:11px;padding:3px 9px;border-radius:999px;background:#182236;color:#9bb8ff;border:1px solid #24324d}
.badge.ok{background:rgba(52,211,153,.12);color:var(--ok);border-color:rgba(52,211,153,.35)}
.badge.warn{background:rgba(251,191,36,.12);color:var(--warn);border-color:rgba(251,191,36,.35)}
.spacer{flex:1}
select,input{background:#0e1420;color:var(--text);border:1px solid var(--border);border-radius:8px;padding:8px 11px;font-size:13px;outline:none}
#chat{flex:1;overflow-y:auto;padding:24px}
.wrap{max-width:860px;margin:0 auto}
.hero{text-align:center;padding:42px 16px 26px}
.hero h2{font-size:24px;margin:0 0 8px}
.hero p{color:var(--muted);font-size:14px;margin:0 0 22px}
.ex-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;max-width:680px;margin:0 auto}
.ex{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:13px 15px;text-align:left;font-size:13px;color:#c7d4ea;transition:.15s}
.ex:hover{border-color:#3b568c;background:#172035}
.ex b{display:block;font-size:11px;color:var(--muted);font-weight:600;margin-bottom:5px}
.msg{margin-bottom:20px}
.msg.user{display:flex;justify-content:flex-end}
.msg.user .bubble{background:#2b5ce6;color:#fff;padding:11px 15px;border-radius:14px 14px 3px 14px;max-width:75%;font-size:14px;line-height:1.55;white-space:pre-wrap}
.card{background:var(--panel);border:1px solid var(--border);border-radius:14px 14px 14px 4px;padding:14px 16px;max-width:94%}
.status-row{display:flex;align-items:center;gap:8px;font-size:12.5px;color:#a9b9d6;margin-bottom:10px}
.spin{width:14px;height:14px;border:2px solid #34415e;border-top-color:#7aa2ff;border-radius:50%;animation:sp .8s linear infinite;flex-shrink:0}
@keyframes sp{to{transform:rotate(360deg)}}
details.think{border:0;background:transparent;margin-bottom:6px}
details.think summary{cursor:pointer;padding:3px 0;font-size:12px;color:#8b97ab;font-weight:500;list-style:none;display:inline-flex;align-items:center;gap:6px}
details.think summary:hover{color:#c7d4ea}
details.think summary::-webkit-details-marker{display:none}
details.think summary .brain-ico{display:inline-flex;align-items:center;color:#8b97ab}
details.think summary .chev{margin-left:2px;font-size:11px;color:#5d6d88;transition:.15s}
details.think[open] summary .chev{transform:rotate(90deg)}
.think-body{margin:2px 0 2px 5px;padding:2px 0 2px 12px;border-left:1px solid #1d2a44;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.65;color:#8b9bb4;white-space:pre-wrap;word-break:break-word;max-height:240px;overflow-y:auto}
.attempt{border:1px solid #1c2638;background:#0d121c;border-radius:12px;margin-bottom:10px;padding:10px 13px}
.att-head{display:flex;align-items:center;gap:8px;font-size:11.5px;font-weight:600;color:#8496b3;margin-bottom:4px;letter-spacing:.2px}
.att-badge{background:#141c2b;color:#7f90ab;border:1px solid #202c42;font-weight:600}
details.tool-call{margin:4px 0 2px}
details.tool-call summary{cursor:pointer;list-style:none;display:inline-flex;align-items:center;gap:6px;font-size:12px;color:#8b97ab;font-weight:500;padding:3px 0}
details.tool-call summary:hover{color:#c7d4ea}
details.tool-call summary::-webkit-details-marker{display:none}
details.tool-call summary .calc-ico{display:inline-flex;align-items:center;color:#8b97ab}
details.tool-call summary .chev{margin-left:2px;font-size:11px;color:#5d6d88;transition:.15s}
.ai-code-wrap{margin:4px 0 2px}
details.ai-code-box{border:0;background:transparent;margin-bottom:6px}
details.ai-code-box summary.ai-code-head{cursor:pointer;padding:3px 0;font-size:12px;color:#8b97ab;font-weight:500;list-style:none;display:inline-flex;align-items:center;gap:6px;user-select:none}
details.ai-code-box summary.ai-code-head::-webkit-details-marker{display:none}
details.ai-code-box summary.ai-code-head:hover{color:#c7d4ea}
.ai-code-ico{display:inline-flex;align-items:center;color:#8b97ab}
.ai-code-lang{font-weight:500}
.ai-code-st{display:inline-flex;align-items:center;font-size:12px;line-height:1;color:#8b97ab}
.ai-code-st:empty{display:none}
.ai-code-st svg{width:12px;height:12px}
.ai-code-st.ok{color:#4ade80}
.ai-code-st.err{color:#f87171}
details.ai-code-box summary.ai-code-head .chev{margin-left:2px;font-size:11px;color:#5d6d88;transition:.15s}
details.ai-code-box[open] summary.ai-code-head .chev{transform:rotate(90deg)}
.ai-code-body{margin:2px 0 2px 5px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;line-height:1.65;color:#8b9bb4}
.ai-code-pre{margin:0;padding:8px 11px;border-radius:5px;background:#222a37;font:inherit;color:#e2e8f0;white-space:pre-wrap;word-break:break-word}
.ai-code-out{margin-top:6px;padding:6px 11px 7px;border-radius:5px;background:#222a37}
.ai-code-out-label{font-size:11px;color:#8b97ab;margin-bottom:2px}
.ai-code-out-pre{margin:0;font:inherit;white-space:pre-wrap;word-break:break-word;color:#d5deeb}
.ai-code-out.err .ai-code-out-pre{color:#fca5a5}
details.tool-call[open] summary .chev{transform:rotate(90deg)}
.tool-call-body{margin:2px 0 2px 5px;padding:2px 0 2px 12px;border-left:1px solid #1d2a44;font-family:ui-monospace,Menlo,monospace;font-size:11.5px;line-height:1.65;color:#7f8ea8;white-space:pre-wrap;word-break:break-word}
.final{padding:10px 13px;border-radius:5px;background:#222a37;border:1px solid transparent;font-size:16px;font-weight:600;color:#e8f1ff;word-break:break-word;white-space:pre-wrap}
.final.failed{background:#2b1f29;border-color:#5a2434;color:#fecaca}
.final-label{font-size:11px;color:#7f9bd1;font-weight:700;letter-spacing:.6px;margin-bottom:5px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.meta{font-size:11.5px;color:var(--muted);margin-top:9px}
.typing::after{content:"▍";color:#6ea0ff;animation:blink 1s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
footer{padding:12px 24px 16px;background:var(--bg)}
.composer{max-width:860px;margin:0 auto;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px 12px 10px;transition:border-color .15s}
.composer:focus-within{border-color:#3b6ef6}
textarea{width:100%;background:transparent;border:0;color:var(--text);font-family:inherit;font-size:14px;resize:none;min-height:44px;max-height:160px;outline:none;line-height:1.5}
.c-row{display:flex;align-items:center;gap:8px;margin-top:8px}
#modelSel{padding:7px 28px 7px 11px;font-size:12px;border-radius:10px;border:1px solid var(--border);background:#0e1420;color:#c7d4ea;max-width:190px;appearance:none;-webkit-appearance:none;background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'><path d='M1 1l4 4 4-4' fill='none' stroke='%238b97ab' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/></svg>");background-repeat:no-repeat;background-position:right 10px center;cursor:pointer}
#modelSel:hover{border-color:#3b568c}
#modelSel:disabled{opacity:.55;cursor:wait}
.send-arrow{width:36px;height:36px;border-radius:8px;border:1px solid #2b5ce6;display:inline-flex;align-items:center;justify-content:center;background:#2b5ce6;color:#fff;flex-shrink:0;transition:background .12s,opacity .15s}
.send-arrow:hover{background:#244ec7;border-color:#244ec7}
.send-arrow:active{transform:translateY(0) scale(.96)}
.send-arrow:disabled{opacity:.45;cursor:not-allowed}
.modal-mask{position:fixed;inset:0;background:rgba(4,7,12,.7);display:none;align-items:center;justify-content:center;z-index:50;padding:20px}
.modal-mask.show{display:flex}
.modal{width:min(440px,100%);background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:22px}
.modal.wide{width:min(680px,100%);max-height:88vh;overflow-y:auto;padding:22px 24px}
.mi-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;padding-bottom:12px;border-bottom:1px solid var(--border);margin-bottom:12px}
.mi-head h3{margin:0;font-size:16px;font-weight:600;color:var(--text);letter-spacing:0}
.mi-note{font-size:12px;color:var(--muted);line-height:1.65;margin:0 0 14px}
.mi-grid{display:flex;flex-direction:column;gap:12px}
.mcard{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px 18px}
.mcard-top{display:flex;align-items:center;gap:8px;margin-bottom:6px}
.mcard-name{font-size:15px;font-weight:600;color:var(--text);letter-spacing:0}
.mcard-tag{font-size:11px;padding:2px 8px;border-radius:5px;font-weight:500;background:var(--sb);color:var(--muted);border:1px solid var(--border);line-height:1.5}
.mcard-tag.default{background:rgba(47,95,224,.10);color:#3d6ef0;border-color:transparent}
.mcard-tag.fast{background:rgba(52,211,153,.10);color:#2fae7d;border-color:transparent}
.mcard-tag.beta{background:var(--sb);color:var(--muted);border-color:var(--border)}
.mcard-params{font-size:12px;color:var(--muted);margin-bottom:12px;line-height:1.6}
.mcard-params span{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--text);font-size:11.5px}
.mscore{display:grid;grid-template-columns:104px 1fr;border:1px solid var(--border);border-radius:8px;overflow:hidden;margin-bottom:12px}
.mscore-main{padding:10px 12px;background:var(--sb);border-right:1px solid var(--border);display:flex;flex-direction:column;justify-content:center}
.mscore-main .k{font-size:11px;color:var(--muted);margin-bottom:4px}
.mscore-main .v{font-size:23px;font-weight:600;color:var(--text);font-variant-numeric:tabular-nums;line-height:1.15}
.mscore-items{display:grid;grid-template-columns:repeat(5,minmax(0,1fr))}
.mstat{padding:10px 6px;border-right:1px solid var(--border);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;text-align:center}
.mstat:last-child{border-right:0}
.mstat .k{font-size:11px;color:var(--muted);white-space:nowrap}
.mstat .v{font-size:13.5px;font-weight:600;color:var(--text);font-variant-numeric:tabular-nums}
.mcard-pos{font-size:12.5px;line-height:1.65;color:var(--muted)}
.mcard-pos b{color:var(--text);font-weight:500;margin-right:6px}
.mi-sec{margin-top:16px;padding-top:14px;border-top:1px solid var(--border)}
.mi-sec h4{margin:0 0 10px;font-size:13.5px;font-weight:600;color:var(--text)}
.mi-steps{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.mi-step{background:var(--panel);border:1px solid var(--border);border-radius:9px;padding:11px 13px;font-size:12px;line-height:1.65;color:var(--muted)}
.mi-step b{color:var(--text);font-weight:600;display:block;margin-bottom:3px}
.mi-bullets{margin:0;padding-left:18px;font-size:12px;line-height:1.75;color:var(--muted)}
.mi-bullets li{margin:4px 0}
.mi-bullets b{color:var(--text);font-weight:600}
.mcard-tag.current{background:rgba(47,95,224,.14);color:#3d6ef0;border-color:transparent}
.modal h3{margin:0 0 8px;font-size:16px}
.modal p{font-size:12.5px;color:var(--muted);margin:0 0 14px;line-height:1.6}
.modal input{width:100%;margin-bottom:10px}
.klist{margin-top:10px;font-size:12px;color:#b8c4d8;max-height:160px;overflow:auto}
html[lang="en"] .mrow>span{width:132px}
html[data-theme="light"]{color-scheme:light;--bg:#f4f6fb;--sb:#ffffff;--panel:#ffffff;--border:#e2e8f2;--text:#1a2333;--muted:#667085;--ok:#15803d;--err:#dc2626}
html[data-theme="light"] *{scrollbar-color:#cbd5e1 transparent}
html[data-theme="light"] ::-webkit-scrollbar-thumb{background:#cbd5e1;border-color:transparent}
html[data-theme="light"] ::-webkit-scrollbar-thumb:hover{background:#94a3b8}
html[data-theme="light"] .brand{color:#111827}
html[data-theme="light"] .side-toggle{color:#667085}
html[data-theme="light"] .side-toggle:hover{background:#eef2f8;color:#1f2937}
html[data-theme="light"] .btn.ghost{background:#ffffff;color:#374151;border-color:#d6dce6}
html[data-theme="light"] .btn.ghost:hover{background:#f3f5f8;border-color:#c3cbd8}
html[data-theme="light"] .sess{color:#475467}
html[data-theme="light"] .sess:hover{background:#eef2f8}
html[data-theme="light"] .sess.active{background:#e7eeff;color:#1d4ed8}
html[data-theme="light"] .sess.pinned{border-color:#c7d6f5;background:#f3f6ff}
html[data-theme="light"] .s-btn{color:#667085}
html[data-theme="light"] .s-btn:hover{background:#e2e8f2;color:#1f2937}
html[data-theme="light"] .sess-empty{color:#98a2b3}
html[data-theme="light"] .key-pill{color:#475467}
html[data-theme="light"] .acc-ava{background:#e4ecff;color:#2f5bff}
html[data-theme="light"] .acc-menu{background:#ffffff;border-color:#e2e8f2;box-shadow:0 14px 36px rgba(15,23,42,.14)}
html[data-theme="light"] .acc-menu-head{color:#475467;border-color:#e2e8f2}
html[data-theme="light"] .acc-item{color:#1f2937}
html[data-theme="light"] .acc-item:hover{background:#f2f5fa}
html[data-theme="light"] .acc-item.danger{color:#dc2626}
html[data-theme="light"] .acc-item.danger:hover{background:#fef2f2}
html[data-theme="light"] .acc-item.danger svg{color:#dc2626}
html[data-theme="light"] .acc-sep{background:#e2e8f2}
html[data-theme="light"] .stat-box{background:#f8faff;border-color:#e2e8f2}
html[data-theme="light"] .stat-box .sv{color:#1a2333}
html[data-theme="light"] .swi-row{color:#1f2937}
html[data-theme="light"] header{background:rgba(255,255,255,.86);border-color:#e2e8f2}
html[data-theme="light"] .badge{background:#eaf1ff;color:#2f5bff;border-color:#cddcff}
html[data-theme="light"] select,html[data-theme="light"] input{background-color:#ffffff;color:#1a2333;border-color:#d5dce8}
html[data-theme="light"] #modelSel{background-color:#ffffff;color:#344054;border-color:#d5dce8}
html[data-theme="light"] .ex{background:#ffffff;color:#344054;border-color:#e2e8f2}
html[data-theme="light"] .ex:hover{background:#f5f8ff;border-color:#b6c9f7}
html[data-theme="light"] .status-row{color:#475467}
html[data-theme="light"] .think-body{border-left-color:#e2e8f2;color:#475569}
html[data-theme="light"] details.think summary{color:#667085}
html[data-theme="light"] details.think summary:hover{color:#1f2937}
html[data-theme="light"] .attempt{background:#f8fafc;border-color:#e2e8f2}
html[data-theme="light"] .att-head{color:#475467}
html[data-theme="light"] .att-badge{background:#eef2f8;color:#475467;border-color:#dce4f2}
html[data-theme="light"] details.tool-call summary{color:#667085}
html[data-theme="light"] details.tool-call summary:hover{color:#1f2937}
html[data-theme="light"] details.ai-code-box summary.ai-code-head{color:#667085}
html[data-theme="light"] details.ai-code-box summary.ai-code-head:hover{color:#1f2937}
html[data-theme="light"] .ai-code-ico{color:#667085}
html[data-theme="light"] .ai-code-st.ok{color:#16a34a}
html[data-theme="light"] .ai-code-st.err{color:#dc2626}
html[data-theme="light"] .ai-code-body{color:#475569}
html[data-theme="light"] .ai-code-pre{background:#f0f2f5;color:#1f2937}
html[data-theme="light"] .ai-code-out{background:#f0f2f5}
html[data-theme="light"] .ai-code-out-label{color:#64748b}
html[data-theme="light"] .ai-code-out-pre{color:#475569}
html[data-theme="light"] .ai-code-out.err .ai-code-out-pre{color:#dc2626}
html[data-theme="light"] .tool-call-body{border-left-color:#e2e8f2;color:#64748b}
html[data-theme="light"] .final{background:#f0f2f5;border-color:transparent;color:#1f2937}
html[data-theme="light"] .final.failed{background:#fff1f2;border-color:#fecdd3;color:#9f1239}
html[data-theme="light"] .final-label{color:#2f5bff}
html[data-theme="light"] footer{background:var(--bg)}
html[data-theme="light"] .composer{box-shadow:0 8px 30px rgba(15,23,42,.07)}
html[data-theme="light"] .modal-mask{background:rgba(15,23,42,.35)}
html[data-theme="light"] .mcard{background:#ffffff;border-color:#e2e6ee}
html[data-theme="light"] .mcard-name{color:#111827}
html[data-theme="light"] .mcard-tag{background:#f5f6f8;color:#5b6472;border-color:#e5e8ef}
html[data-theme="light"] .mcard-tag.default{background:#edf2fe;color:#2b5ce6;border-color:transparent}
html[data-theme="light"] .mcard-tag.fast{background:#eaf8f1;color:#1c7d55;border-color:transparent}
html[data-theme="light"] .mcard-tag.beta{background:#f5f6f8;color:#5b6472;border-color:#e5e8ef}
html[data-theme="light"] .mscore{border-color:#e2e6ee}
html[data-theme="light"] .mscore-main{background:#f8f9fb;border-right-color:#e2e6ee}
html[data-theme="light"] .mscore-main .v,html[data-theme="light"] .mstat .v{color:#111827}
html[data-theme="light"] .mstat{border-right-color:#e2e6ee}
html[data-theme="light"] .mcard-pos{color:#4b5563}
html[data-theme="light"] .mcard-pos b{color:#111827}
html[data-theme="light"] .mi-sec{border-top-color:#e2e6ee}
html[data-theme="light"] .mi-sec h4,html[data-theme="light"] .mi-step b,html[data-theme="light"] .mi-bullets b{color:#111827}
html[data-theme="light"] .mi-step{background:#ffffff;border-color:#e2e6ee;color:#4b5563}
html[data-theme="light"] .mi-bullets{color:#4b5563}
html[data-theme="light"] .mcard-tag.current{background:#edf2fe;color:#2b5ce6}
html[data-theme="light"] .klist{color:#475467}
</style></head><body>
<aside>
  <div class="side-head">
    <div class="brand">EAA Studio</div>
    <button class="side-toggle" id="collapseSide" title="收起侧边栏" aria-label="收起侧边栏"><svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/><path d="M16 10l-2 2 2 2"/></svg></button>
  </div>
  <div class="sub">Experience-Adaptive Agent · v2</div>
  <button class="btn ghost" id="newChat" style="width:100%">＋ 新建会话</button>
  <button class="btn ghost" id="openModelInfo" style="width:100%;margin-top:8px">模型介绍</button>
  <div style="margin-top:14px;font-size:11px;color:var(--muted);padding:0 4px">会话记录</div>
  <div id="sessList" class="sess-list"></div>
  <div class="side-foot">
    <div style="font-size:11px;color:var(--muted);margin-bottom:6px">账户</div>
    <button class="btn ghost sm" id="openKeyModal" style="width:100%;display:flex;align-items:center;justify-content:flex-start;gap:8px;padding:8px 10px">
      <span class="acc-ava" id="sideAvatar">访</span>
      <span id="sideAccName" style="flex:1;text-align:left;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">账户</span>
      <span style="color:var(--muted);font-weight:700">⋯</span>
    </button>
  </div>
</aside>
<main>
  <header>
    <button class="side-toggle" id="expandSide" title="展开侧边栏" aria-label="展开侧边栏" style="display:none"><svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/><path d="M13 10l2 2-2 2"/></svg></button>
    <h1>Problem Solver</h1>
    <span class="badge" id="modelBadge">NLA-M0.1-flash-preview</span>
    <div class="spacer"></div>
    <button class="btn ghost sm" id="topKeyBtn" style="display:inline-flex;align-items:center;gap:6px"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg><span>账户</span></button>
  </header>
  <div id="chat"><div class="wrap" id="messages"></div></div>
  <footer>
    <div class="composer">
      <textarea id="input" placeholder="输入数学题（方程、工程/分数、鸡兔同笼等，AI 会现场写 Python 代码并用 SymPy 求解，代码实时可见）…"></textarea>
      <div class="c-row">
        <div class="spacer"></div>
        <button class="btn ghost sm" id="stopBtn" style="display:none">停止</button>
        <select id="modelSel" title="切换推理模型（切换时先释放旧模型内存）">
          <option value="m01-pilot">NLA-M0.1-flash-preview (20M)</option>
          <option value="m01-interleave">NLA-M0.1-Interleave (20M)</option>
          <option value="95m-s9">NLA-v2.4-Pro (95M)</option>
          <option value="95m-v2">NLA-v2.3-Pro (95M)</option>
        </select>
        <button class="send-arrow" id="sendBtn" title="发送" aria-label="发送"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5"/><path d="M5 12l7-7 7 7"/></svg></button>
      </div>
    </div>
  </footer>
</main>

<div class="modal-mask" id="keyModal">
  <div class="modal">
    <h3>API Key 管理</h3>
    <p>可以生成一个新 Key（<code>sk-eea-…</code>），或粘贴已有 Key。Key 仅保存在本浏览器 localStorage。</p>
    <div class="key-pill" style="margin-bottom:8px">当前 Key：<span id="keyShort">未设置</span></div>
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

<div class="acc-menu" id="accountMenu" style="display:none">
  <div class="acc-menu-head" id="accMenuUser">未登录</div>
  <button class="acc-item" id="amSettings"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>设置</button>
  <button class="acc-item" id="amApiKey"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 2l-2 2m-7.61 7.61a5.5 5.5 0 1 1-7.778 7.778 5.5 5.5 0 0 1 7.777-7.777zm0 0L15.5 7.5m0 0l3 3L22 7l-3-3m-3.5 3.5L19 4"/></svg>API Key</button>
  <button class="acc-item" id="amUserInfo"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>用户信息</button>
  <div class="acc-sep"></div>
  <button class="acc-item danger" id="amLogout"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>退出登陆</button>
</div>

<div class="modal-mask" id="settingsModal">
  <div class="modal">
    <h3>设置</h3>
    <p>保存后立即生效；登录云端账号或持有 API Key 时会自动同步到数据库。</p>
    <label style="font-size:12px;color:var(--muted)">用户名字（昵称）</label>
    <input id="setUsername" type="text" placeholder="输入你的名字" maxlength="24">
    <label style="font-size:12px;color:var(--muted);display:block;margin-top:4px">语言</label>
    <select id="setLang" style="width:100%;margin-bottom:10px">
      <option value="auto">跟随系统</option>
      <option value="zh">简体中文</option>
      <option value="en">English</option>
    </select>
    <label style="font-size:12px;color:var(--muted);display:block;margin-top:4px">背景颜色</label>
    <select id="setTheme" style="width:100%;margin-bottom:10px">
      <option value="dark">深色（默认）</option>
      <option value="light">亮色</option>
      <option value="auto">跟随系统</option>
    </select>
    <div class="swi-row"><span>Thinking / calculator 面板默认展开</span><input type="checkbox" id="setThinkOpen" checked></div>
    <div class="swi-row"><span>清空本浏览器全部会话记录</span><button class="btn ghost sm" id="clearSessBtn">清空</button></div>
    <div class="row" style="display:flex;justify-content:flex-end;gap:8px;margin-top:14px">
      <button class="btn ghost sm" id="closeSettingsBtn">取消</button>
      <button class="btn sm" id="saveSettingsBtn">保存设置</button>
    </div>
  </div>
</div>

<div class="modal-mask" id="userInfoModal">
  <div class="modal">
    <h3>用户信息</h3>
    <p>用量按当前使用的 API Key 在服务端统计，重启服务后仍保留。</p>
    <div style="border:1px solid var(--border);border-radius:9px;padding:12px;margin-bottom:12px">
      <div style="font-size:12px;font-weight:600;margin-bottom:6px">云端账号（跨设备同步设置与 Key）</div>
      <div id="cloudLoggedOut">
        <div style="display:flex;gap:8px;margin-bottom:8px">
          <input id="cloudUserIn" type="text" placeholder="用户名（2-32位）" autocomplete="username" style="flex:1">
          <input id="cloudPassIn" type="password" placeholder="密码（至少6位）" autocomplete="current-password" style="flex:1">
        </div>
        <div style="display:flex;gap:8px">
          <button class="btn sm" id="cloudLoginBtn">登录</button>
          <button class="btn ghost sm" id="cloudRegBtn">注册并同步</button>
        </div>
      </div>
      <div id="cloudLoggedIn" style="display:none;align-items:center;justify-content:space-between;gap:8px">
        <span style="font-size:13px">已登录云端账号：<b id="cloudUserLabel"></b></span>
        <button class="btn ghost sm" id="cloudLogoutBtn">退出</button>
      </div>
      <div id="cloudAuthNote" style="font-size:11.5px;color:var(--muted);margin-top:8px;line-height:1.5">首次登录/注册会自动把本机设置与当前 Key 上传合并到数据库。</div>
    </div>
    <label style="font-size:12px;color:var(--muted)">用户名字</label>
    <div style="display:flex;gap:8px;align-items:flex-start">
      <input id="uiUsername" type="text" maxlength="24" style="flex:1">
      <button class="btn ghost sm" id="saveUiNameBtn" style="margin-top:2px;white-space:nowrap">改名</button>
    </div>
    <div class="stat-grid">
      <div class="stat-box"><div class="sv" id="uiCalls">-</div><div class="sl">模型调用次数</div></div>
      <div class="stat-box"><div class="sv" id="uiTokens">-</div><div class="sl">总 token 消耗</div></div>
      <div class="stat-box"><div class="sv" id="uiTasks">-</div><div class="sl">总完成任务</div></div>
      <div class="stat-box"><div class="sv" id="uiStatus" style="font-size:14px;line-height:26px">未登录</div><div class="sl">登录状态</div></div>
    </div>
    <div class="key-pill" id="uiKeyLine">当前凭证：未设置</div>
    <div class="row" style="display:flex;justify-content:flex-end;gap:8px;margin-top:14px">
      <button class="btn ghost sm" id="refreshStatsBtn">刷新数据</button>
      <button class="btn ghost sm" id="closeUserInfoBtn">关闭</button>
    </div>
  </div>
</div>

<div class="modal-mask" id="modelInfoModal">
  <div class="modal wide">
    <div class="mi-head">
      <h3>模型介绍</h3>
      <button class="btn ghost sm" id="closeModelInfo">关闭</button>
    </div>
    <p class="mi-note">评测口径：NLA Online Benchmark v3（120 题 / 290 分）＝ 40 英文×2 + 40 中文×2 + 10 高难×10 + 30 幻觉×1；数值容差 1e-4，幻觉题要求明确拒答/指出无解，或只用相关数字算对。</p>
    <div class="mi-grid">
      <div class="mcard">
        <div class="mcard-top"><span class="mcard-name">NLA-M0.1-flash-preview (20M)</span><span class="mcard-tag current">当前使用</span></div>
        <div class="mcard-params">20.23M 参数 · 上下文 512 tokens · int8 ONNX 27.5 MB · Python/SymPy 代码沙箱</div>
        <div class="mscore">
          <div class="mscore-main"><span class="k">总分</span><span class="v">48 / 290</span></div>
          <div class="mscore-items">
            <div class="mstat"><span class="k">英文</span><span class="v">2/80</span></div>
            <div class="mstat"><span class="k">中文</span><span class="v">24/80</span></div>
            <div class="mstat"><span class="k">高难</span><span class="v">0/100</span></div>
            <div class="mstat"><span class="k">幻觉</span><span class="v">22/30</span></div>
          </div>
        </div>
        <div class="mcard-pos"><b>定位</b>先写简短思路再写 Python/SymPy 代码；信息不足或条件矛盾会明确拒答的 20M 小模型（反幻觉 SFT 权重）。中文几何 4/6、数列 3/5；英文与高难仍弱。</div>
      </div>
      <div class="mcard">
        <div class="mcard-top"><span class="mcard-name">NLA-v2.4-Pro (95M)</span><span class="mcard-tag beta">备选模型</span></div>
        <div class="mcard-params">95M 参数 · 上下文 640 tokens · KV-cache int8 172.9 MB</div>
        <div class="mscore">
          <div class="mscore-main"><span class="k">总分</span><span class="v">19 / 290</span></div>
          <div class="mscore-items">
            <div class="mstat"><span class="k">英文</span><span class="v">6/80</span></div>
            <div class="mstat"><span class="k">中文</span><span class="v">10/80</span></div>
            <div class="mstat"><span class="k">高难</span><span class="v">0/100</span></div>
            <div class="mstat"><span class="k">幻觉</span><span class="v">3/30</span></div>
          </div>
        </div>
        <div class="mcard-pos"><b>定位</b>95M C1..Cn 条件抽取旧架构，适合模板化表达式题，通用文字题与拒答仍弱。</div>
      </div>
      <div class="mcard">
        <div class="mcard-top"><span class="mcard-name">NLA-v2.3-Pro (95M)</span><span class="mcard-tag beta">备选模型</span></div>
        <div class="mcard-params">95M 参数 · 上下文 640 tokens · KV-cache int8 172.9 MB</div>
        <div class="mscore">
          <div class="mscore-main"><span class="k">总分</span><span class="v">16 / 290</span></div>
          <div class="mscore-items">
            <div class="mstat"><span class="k">英文</span><span class="v">4/80</span></div>
            <div class="mstat"><span class="k">中文</span><span class="v">10/80</span></div>
            <div class="mstat"><span class="k">高难</span><span class="v">0/100</span></div>
            <div class="mstat"><span class="k">幻觉</span><span class="v">2/30</span></div>
          </div>
        </div>
        <div class="mcard-pos"><b>定位</b>历史对照版本。</div>
      </div>
    </div>
    <div class="mi-sec">
      <h4>工作原理（NLA-M0.1-flash-preview）</h4>
      <div class="mi-steps">
        <div class="mi-step"><b>① 思路＋代码</b>模型先写一行简短思路，再生成 Python/SymPy 代码。</div>
        <div class="mi-step"><b>② 沙箱执行</b>隔离 SymPy 子进程真实运行，超时与系统调用受限。</div>
        <div class="mi-step"><b>③ 抄结果</b>代码成功后整理为“答：数值”；报错则回传一次自动修正。</div>
        <div class="mi-step"><b>④ 纯算式</b>纯数字算式直接走精确计算器。</div>
      </div>
    </div>
    <div class="mi-sec">
      <h4>能力与边界</h4>
      <ul class="mi-bullets">
        <li><b>优势</b>中文几何 4/6、数列 3/5；幻觉题 22/30（信息不足 9/10、条件矛盾 5/5），不会硬编数值。</li>
        <li><b>短板</b>英文 2/80、高难 0/100；大数/小数精确算 1/5、干扰数字 7/10；复杂多步题弱，请切 2.4-Pro。</li>
        <li><b>资源</b>int8 ONNX 27.5 MB，内存远低于 95M Pro，适合 512 MB 容器。</li>
      </ul>
    </div>
  </div>
</div>

<script>
const $=id=>document.getElementById(id);
let history=JSON.parse(localStorage.getItem("eea_sessions_v2")||"[]");
let activeId=null, ctrl=null, curQuestion="";

function saveSessions(){try{localStorage.setItem("eea_sessions_v2",JSON.stringify(history.slice(-15)));}catch(e){}}
function getKey(){return localStorage.getItem("eea_key")||"";}
function setKey(k){localStorage.setItem("eea_key",k); refreshKeyShort();}
function refreshKeyShort(){const k=getKey(); $("keyShort").textContent=k?(k.length>14?k.slice(0,7)+"…"+k.slice(-4):k):"未设置";}
function esc(s){return String(s==null?"":s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");}
const KW_DET_LEXICON=[
  ["-",["余下","剩下","还剩","借出","拿走","送走","带走","用去","花掉","卖出","吃掉","喝掉","去掉","减少","少了","减去","剩余","损失","消耗"]],
  ["+",["又来","带来","送来","收到","加入","放入","增加"]],
  ["*",["面积","长方体","正方体","乘以"]],
  ["/",["每份","效率","分成","均分","速度","平均","除以"]]
];
function kwDedupTop2(pairs){
  const picked=[];
  for(const [w,op] of pairs){
    if(picked.some(p=>p[0].includes(w)||w.includes(p[0]))) continue;
    picked.push([w,op]);
    if(picked.length>=2) break;
  }
  picked.sort((a,b)=>b[0].length-a[0].length);
  return picked;
}
function kwFormat(pairs){ return pairs.length?pairs.slice(0,2).map(p=>p[0]+"→"+p[1]).join("; "):"none"; }
function detKeywordLabel(q,text){
  const qq=String(q||""), m=/^Expression:\s*([^\n]+)/m.exec(String(text||""));
  const expr=m?m[1].trim():"";
  if(expr){
    const ops=new Set(expr.match(/[+\-*/]/g)||[]), hits=[];
    for(const [op,ws] of KW_DET_LEXICON){ if(!ops.has(op)) continue; for(const w of ws){ if(qq.includes(w)) hits.push([w,op]); } }
    hits.sort((a,b)=>(b[0].length-a[0].length)||(a[0]<b[0]?-1:a[0]>b[0]?1:0));
    return kwFormat(kwDedupTop2(hits));
  }
  const all=[];
  for(const [op,ws] of KW_DET_LEXICON){ for(const w of ws){ if(qq.includes(w)) all.push([w,op]); } }
  return kwFormat(kwDedupTop2(all));
}
function applyDetKeyword(q,text){
  const label=detKeywordLabel(q,text), s=String(text||"");
  if(/^[ \t]*Keyword[ \t]*:[^\n]*$/m.test(s)){
    return s.replace(/^([ \t]*)Keyword[ \t]*:[^\n]*$/m,(m,g1)=>g1+"Keyword: "+label);
  }
  const m=/^Expression:[^\n]*$/m.exec(s);
  if(m) return s.slice(0,m.index+m[0].length)+"\nKeyword: "+label+s.slice(m.index+m[0].length);
  return s.replace(/\n+$/,"")+"\nKeyword: "+label;
}
function displayText(t,q){
  const s=applyDetKeyword(q,t); const lines=String(s==null?"":s).split("\n"), out=[];
  for(let i=0;i<lines.length;i++){
    const l=lines[i];
    if(/^\s*Answer\s*:/.test(l)) continue;
    if(i===lines.length-1){
      const trimmed=l.replace(/^\s+/,"");
      if(trimmed.length>0 && "Answer:".startsWith(trimmed)) continue;
    }
    out.push(l);
  }
  return out.join("\n");
}

const activeTimers=new Set();
function clearAllTimers(){for(const id of activeTimers)clearInterval(id); activeTimers.clear();}

function fmtDur(ms){
  if(ms==null||isNaN(ms)) return "-";
  ms=Number(ms);
  const trim=s=>String(parseFloat(s));
  if(ms<1000) return Math.round(ms)+" ms";
  if(ms<60000) return trim((ms/1000).toFixed(1))+" s";
  if(ms<3600000) return trim((ms/60000).toFixed(1))+" min";
  return trim((ms/3600000).toFixed(2))+" h";
}

const PIN_ICON='<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 17v5"/><path d="M9 3h6l-1 7 3 3H7l3-3-1-7z"/></svg>';
const CALC_ICON='<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="2.5" width="14" height="19" rx="2"/><path d="M8.5 6.5h7"/><path d="M8.5 11h.01"/><path d="M12 11h.01"/><path d="M15.5 11h.01"/><path d="M8.5 14.5h.01"/><path d="M12 14.5h.01"/><path d="M15.5 14.5h.01"/><path d="M8.5 18h3"/></svg>';
const BRAIN_ICON='<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/><path d="M17.599 6.5a3 3 0 0 0 .399-1.375"/><path d="M6.003 5.125A3 3 0 0 0 6.401 6.5"/><path d="M3.477 10.896a4 4 0 0 1 .585-.396"/><path d="M19.938 10.5a4 4 0 0 1 .585.396"/><path d="M6 18a4 4 0 0 1-1.967-.516"/><path d="M19.967 17.484A4 4 0 0 1 18 18"/></svg>';
const CODE_ICON='<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 7l-5 5 5 5"/><path d="M16 7l5 5-5 5"/><path d="M13.5 4.5l-3 15"/></svg>';
const CHECK_ICON='<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4.5 12.5l4.5 4.5L19.5 7"/></svg>';
const CROSS_ICON='<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 6l12 12"/><path d="M18 6L6 18"/></svg>';

function togglePinSession(id,ev){
  if(ev)ev.stopPropagation();
  const s=history.find(x=>x.id===id); if(!s)return;
  s.pinned=!s.pinned; saveSessions(); renderSess();
}

function deleteSession(id,ev){
  if(ev)ev.stopPropagation();
  const s=history.find(x=>x.id===id); if(!s)return;
  if(!confirm("删除会话记录「"+s.title+"」？"))return;
  if(id===activeId){activeId=null;}
  history=history.filter(x=>x.id!==id);
  saveSessions(); renderSess(); renderChat();
}

function renderSess(){
  const box=$("sessList"); box.innerHTML="";
  if(!history.length){box.innerHTML='<div class="sess-empty">暂无会话</div>';return;}
  const sorted=history.slice().sort((a,b)=>{
    const pa=a.pinned?1:0, pb=b.pinned?1:0;
    if(pa!==pb)return pb-pa;
    const ta=a.updatedAt||Number(a.id)||0, tb=b.updatedAt||Number(b.id)||0;
    return tb-ta;
  });
  for(const s of sorted){
    const d=document.createElement("div");
    d.className="sess"+(s.id===activeId?" active":"")+(s.pinned?" pinned":"");
    d.title=s.title+(s.pinned?"（已置顶）":"");
    const t=document.createElement("span"); t.className="sess-title"; t.textContent=s.title;
    const pin=document.createElement("button"); pin.className="s-btn s-pin"+(s.pinned?" on":"");
    pin.title=s.pinned?"取消置顶":"置顶会话"; pin.innerHTML=PIN_ICON;
    pin.onclick=e=>togglePinSession(s.id,e);
    const del=document.createElement("button"); del.className="s-btn del"; del.title="删除会话"; del.textContent="✕";
    del.onclick=e=>deleteSession(s.id,e);
    d.onclick=()=>{activeId=s.id; renderSess(); renderChat();};
    d.appendChild(t); d.appendChild(pin); d.appendChild(del);
    box.appendChild(d);
  }
}

function renderHero(){
  $("messages").innerHTML=`<div class="hero"><h2>EAA Studio · Python + SymPy Solver</h2>
  <p>${T("AI 实时编写 Python 代码 → SymPy 沙箱真实运行 → 输出代码、运行结果与最终答案","AI writes Python live → Real SymPy sandbox execution → Code, output & final answer shown")}</p>
  <div class="ex-grid">
    <button class="ex" data-q="解方程 2*x + 28 = -16，求 x 的值。"><b>${T("一元一次方程","Linear equation")}</b>解方程 2*x + 28 = -16，求 x 的值。</button>
    <button class="ex" data-q="方程 x**2 - 5*x + 4 = 0 的两个根是多少？从小到大用逗号分隔。"><b>${T("一元二次方程","Quadratic equation")}</b>方程 x**2 - 5*x + 4 = 0 的两个根是多少？从小到大用逗号分隔。</button>
    <button class="ex" data-q="甲单独完成一项工作要 20 小时，乙单独完成要 12 小时。两人合作完成全部工作量的 4/5 需要几小时？"><b>${T("分数工程应用题","Fraction work problem")}</b>甲单独完成一项工作要 20 小时，乙单独完成要 12 小时。两人合作完成全部工作量的 4/5 需要几小时？</button>
    <button class="ex" data-q="笼子里有鸡和兔共 13 个头，42 条腿。兔有多少只？"><b>${T("鸡兔同笼枚举","Chicken & rabbit")}</b>笼子里有鸡和兔共 13 个头，42 条腿。兔有多少只？</button>
  </div></div>`;
  document.querySelectorAll(".ex").forEach(b=>b.onclick=()=>{$("input").value=b.dataset.q; send();});
}

function renderChat(){
  clearAllTimers();
  const box=$("messages"); box.innerHTML="";
  const sess=history.find(s=>s.id===activeId);
  if(!sess||!sess.msgs.length){renderHero();return;}
  for(const m of sess.msgs){
    if(m.role==="user"){
      curQuestion=m.text||"";
      const w=document.createElement("div"); w.className="msg user";
      w.innerHTML='<div class="bubble"></div>'; w.querySelector(".bubble").textContent=m.text;
      box.appendChild(w);
    }else{
      const card=addAssistantCard();
      for(const ev of (m.events||[])) card.apply(ev,false);
      card.finishRender(m);
    }
  }
  scrollBottom();
}

function scrollBottom(){const c=$("chat"); c.scrollTop=c.scrollHeight;}

function addAssistantCard(){
  const msg=document.createElement("div"); msg.className="msg assistant";
  msg.innerHTML=`<div class="card">
    <div class="status-row"><span class="spin"></span><span class="st-text">Thinking · 准备中…</span><span class="live-time"></span></div>
    <div class="rounds-slot"></div>
    <div class="final-wrap" style="display:none;margin-top:6px"></div>
    <div class="meta" style="display:none"></div>
  </div>`;
  const st={spin:msg.querySelector(".spin"), st:msg.querySelector(".st-text"), slot:msg.querySelector(".rounds-slot"),
            fw:msg.querySelector(".final-wrap"), meta:msg.querySelector(".meta"), liveTime:msg.querySelector(".live-time")};
  const rounds={};
  let lastRound=1, lastFinal=null, startTs=null, timerId=null;
  function stopTimer(){if(timerId){clearInterval(timerId);activeTimers.delete(timerId);timerId=null;}}
  $("messages").appendChild(msg);

  function ensureRound(r){
    r=r||lastRound||1; lastRound=r;
    if(!rounds[r]){
      const div=document.createElement("div"); div.className="attempt";
      div.innerHTML=`<div class="att-head"><span class="att-badge badge"></span></div>
        <details class="think" open><summary><span class="brain-ico">${BRAIN_ICON}</span><span>Thinking</span><span class="chev">›</span></summary><div class="think-body"></div></details>
        <div class="ver-slot"></div>`;
      st.slot.appendChild(div);
      rounds[r]={attDiv:div, attHead:div.querySelector(".att-head"), badge:div.querySelector(".att-badge"),
                 body:div.querySelector(".think-body"), think:div.querySelector(".think"), ver:div.querySelector(".ver-slot"),
                 text:"", toolRow:null, toolExpr:"", inThought:false, isM01:false};
      rounds[r].think.open=thinkOpenPref();
    }
    return rounds[r];
  }

  function ensureToolRow(R){
    if(R.toolRow) return R.toolRow;
    const d=document.createElement("details"); d.className="tool-call"; d.open=true;
    d.innerHTML=`<summary><span class="calc-ico">${CALC_ICON}</span><span>calculator call</span><span class="chev">›</span></summary><div class="tool-call-body"></div>`;
    R.ver.appendChild(d);
    R.toolRow=d.querySelector(".tool-call-body");
    return R.toolRow;
  }

  function cleanCodePreview(t){
    return String(t||"").replace(/(?:^[\s\ufffd]*(?:思路|思考)\s*[:：][^\n]*\n?)+/,"").replace(/^```(?:python|py)?\s*\n?/i,"").replace(/```\s*$/,"").replace(/<\|end\|>/g,"");
  }
  function ensureCodeBox(R,turnKey){
    const k=turnKey==null?0:turnKey;
    R.codeBoxes=R.codeBoxes||{};
    if(R.codeBoxes[k]) return R.codeBoxes[k];
    const wrap=document.createElement("div"); wrap.className="ai-code-wrap";
    wrap.innerHTML=`<details class="ai-code-box" open>
      <summary class="ai-code-head"><span class="ai-code-ico">${CODE_ICON}</span><span class="ai-code-lang">Python</span><span class="ai-code-st"></span><span class="chev">›</span></summary>
      <div class="ai-code-body"><pre class="ai-code-pre"></pre><div class="ai-code-out" style="display:none"></div></div>
    </details>`;
    R.ver.appendChild(wrap);
    const rec={wrap, box:wrap.querySelector(".ai-code-box"), pre:wrap.querySelector(".ai-code-pre"), out:wrap.querySelector(".ai-code-out"), st:wrap.querySelector(".ai-code-st"), raw:""};
    R.codeBoxes[k]=rec;
    return rec;
  }

  function syncM01Visibility(R){
    if(!R.isM01) return;
    if(R.attHead) R.attHead.style.display="none";
    const hasCode=Object.keys(R.codeBoxes||{}).length>0;
    const hasText=!!(R.text||"").trim();
    if(R.attDiv) R.attDiv.style.display=(hasCode||hasText||R.toolRow)?"":"none";
  }

  function apply(ev,persist){
    if(ev.type==="round_start"){
      lastRound=ev.round; const R=ensureRound(ev.round);
      if(ev.source==="python_sympy"){ R.isM01=true; if(R.attHead) R.attHead.style.display="none"; }
      st.st.textContent=ev.label||"";
    }else if(ev.type==="code_start"){
      const R=ensureRound(ev.round||1);
      if(ev.source==="python_sympy") R.isM01=true;
      if(R.attHead) R.attHead.style.display="none";
      syncM01Visibility(R);
      const cb=ensureCodeBox(R,ev.turn||0);
      cb.raw=""; cb.pre.textContent=""; cb.out.style.display="none";
      cb.st.innerHTML=""; cb.st.className="ai-code-st";
      R.activeCode=cb;
      R.inThought=false;
      R.think.classList.remove("typing"); R.body.classList.remove("typing");
      R.think.style.display=(R.text||"").trim()?"":"none";
      st.st.textContent=T("AI 正在编写 Python 代码…","AI is writing Python code…");
    }else if(ev.type==="code_result"){
      const R=ensureRound(ev.round||1);
      R.activeCode=null;
      const cb=ensureCodeBox(R,ev.turn||0);
      cb.pre.textContent=ev.code||cleanCodePreview(cb.raw);
      cb.st.innerHTML=ev.ok?CHECK_ICON:CROSS_ICON;
      cb.st.className="ai-code-st "+(ev.ok?"ok":"err");
      syncM01Visibility(R);
      cb.out.style.display="block";
      cb.out.className="ai-code-out "+(ev.ok?"ok":"err");
      cb.out.innerHTML=`<div class="ai-code-out-label">output</div><pre class="ai-code-out-pre"></pre>`;
      cb.out.querySelector(".ai-code-out-pre").textContent=ev.feedback||"";
      R.think.classList.remove("typing"); R.body.classList.remove("typing");
      R.think.style.display=(R.text||"").trim()?"":"none";
      st.st.textContent=ev.ok?T("代码运行成功，正在整理答案…","Code ran successfully, preparing answer…"):T("代码报错，尝试自动修正…","Code failed, auto-correcting…");
    }else if(ev.type==="stage"){
      st.st.textContent=ev.label||ev.stage;
      const R=ensureRound(ev.round||1);
      if(!R.isM01) R.think.classList.add("typing");
    }else if(ev.type==="delta"){
      const R=ensureRound(ev.round||1);
      if(R.activeCode){
        R.activeCode.raw+=(ev.text||"");
        R.activeCode.pre.textContent=cleanCodePreview(R.activeCode.raw);
      }else{
        R.text+=ev.text||""; R.body.textContent=R.isM01?R.text:displayText(R.text,curQuestion); R.body.scrollTop=R.body.scrollHeight;
      }
    }else if(ev.type==="thought_start"){
      const R=ensureRound(ev.round||1);
      R.isM01=true; R.inThought=true;
      if((R.text||"").trim() && !R.text.endsWith("\n")) R.text+="\n";
      R.think.style.display=""; R.think.open=true;
      R.think.classList.remove("typing"); R.body.classList.remove("typing");
      R.body.textContent=R.text||"";
    }else if(ev.type==="thought_delta"){
      const R=ensureRound(ev.round||1);
      R.isM01=true; R.inThought=true;
      R.text=(R.text||"")+(ev.text||"");
      R.think.style.display=""; R.think.classList.remove("typing");
      R.body.textContent=R.text;
      syncM01Visibility(R);
      R.body.classList.add("typing");
      R.body.scrollTop=R.body.scrollHeight;
    }else if(ev.type==="thought_end"){
      const R=ensureRound(ev.round||1);
      R.inThought=false; R.body.classList.remove("typing");
    }else if(ev.type==="thought"){
      // Legacy complete-line thought events (older saved sessions)
      const R=ensureRound(ev.round||1);
      R.isM01=true; R.inThought=false;
      if((R.text||"").trim() && !R.text.endsWith("\n")) R.text+="\n";
      R.text=(R.text||"")+(ev.text||"")+"\n";
      R.body.textContent=R.text;
      R.think.style.display=""; R.think.classList.remove("typing"); R.body.classList.remove("typing"); R.body.scrollTop=R.body.scrollHeight;
    }else if(ev.type==="attempt_text"){
      const R=ensureRound(ev.round||1);
      R.text=ev.text||""; R.body.textContent=R.isM01?R.text:displayText(R.text,curQuestion); R.body.scrollTop=R.body.scrollHeight;
    }else if(ev.type==="verify"){
      const R=ensureRound(ev.round);
      R.think.classList.remove("typing");
      const body=ensureToolRow(R);
      const m=/(?:^|\n)\s*Expression\s*:\s*(.+)/.exec(R.text||"");
      const exprTxt=m?m[1].trim():(R.toolExpr||"-");
      const res=ev.expr_value!=null?ev.expr_value:"error";
      const statusLine=(ev.verdict||"")+(ev.issue&&ev.issue!=="none"?" · "+ev.issue:"");
      body.innerHTML=`<div>expression: ${esc(exprTxt)}</div><div>result: ${esc(res)}</div><div>status: ${esc(statusLine)}</div>${ev.feedback?`<div style="opacity:.8;margin-top:2px">${esc(ev.feedback)}</div>`:""}`;
      R.badge.textContent=ev.verdict||""; R.badge.className="att-badge badge";
    }else if(ev.type==="tool_call"){
      const R=ensureRound(ev.round||1);
      if(ev.expression) R.toolExpr=ev.expression;
      ensureToolRow(R);
      st.st.textContent="calculator call";
    }else if(ev.type==="tool_result"){
      const R=ensureRound(ev.round||1);
      const body=ensureToolRow(R);
      if(!body.textContent.trim()){
        const res=ev.ok?(ev.result!=null?ev.result:""):(ev.error||"error");
        body.innerHTML=`<div>expression: ${esc(R.toolExpr||"-")}</div><div>result: ${esc(res)}</div>${ev.feedback?`<div style="opacity:.8;margin-top:2px">${esc(ev.feedback)}</div>`:""}`;
      }
    }else if(ev.type==="final"){
      lastFinal=ev; stopTimer();
      for(const k in rounds){
        const R=rounds[k];
        R.activeCode=null; R.inThought=false;
        R.think.classList.remove("typing"); R.body.classList.remove("typing");
        if((R.text||"").trim()){ R.think.style.display=""; }else{ R.think.style.display="none"; }
        syncM01Visibility(R);
      }
      st.spin.style.display="none"; st.st.textContent=ev.refusal?"无法确定（已拒答）":(ev.answer==null?"未得出有效答案":(ev.self_corrected?"Completed · Self-corrected":"Completed"));
      if(ev.usage&&ev.usage.elapsedMs!=null) st.liveTime.textContent="用时 "+fmtDur(ev.usage.elapsedMs);
      renderFinal(ev);
    }else if(ev.type==="error"){
      stopTimer();
      st.spin.style.display="none"; st.st.textContent="Error"; st.st.style.color="#f87171";
      st.fw.style.display="block"; st.fw.innerHTML=`<div class="final failed">${esc(ev.message||"error")}</div>`;
    }
    if(persist) scrollBottom();
  }

  function renderFinal(ev){
    st.fw.style.display="block";
    let badges="";
    if(ev.self_corrected) badges+=`<span class="badge ok">Self-corrected</span>`;
    const failed=ev.answer==null && !ev.refusal;
    if(ev.refusal) badges+=`<span class="badge ok">Refused</span>`;
    let main=ev.refusal?esc(ev.refusal_text||"无法确定（信息不足）"):(ev.answer!=null?esc(ev.answer):(ev.source==="python_sympy"?"未能得出有效数值答案":"未能得出数值结果（算式无法计算）"));
    let extra="";
    if(ev.refusal){
      extra+=`<div style="font-size:12px;color:#8b97ab;margin-top:8px;font-weight:400;line-height:1.55">题目信息不足或条件矛盾，模型没有给出数值（避免编造答案）。</div>`;
    }else if(ev.answer==null && ev.source==="python_sympy"){
      extra+=`<div style="font-size:12px;color:#8b97ab;margin-top:8px;font-weight:400;line-height:1.55">当前 20M 模型仅在特定题型模板（一元一次/二次方程、工程合作、价格折扣、鸡兔同笼等）上训练充分。本题表述超出了它的模板范围，导致代码生成不完整或报错。可在输入框下方切换为 <b>NLA-v2.4-Pro (95M)</b> 重试此类通用应用题。</div>`;
    }else if(ev.answer!=null && ev.answer_note==="fallback_to_tool_stdout"){
      extra+=`<div style="font-size:11.5px;color:#8b97ab;margin-top:6px;font-weight:400">答案取自上方 Python/SymPy 代码的真实标准输出（模型文字总结不规范，已自动取数值结果）</div>`;
    }else if(ev.answer!=null && ev.verified===false){
      const note=ev.source==="multi_part"?"部分小问未通过完整校验，结果供参考":(ev.source==="calculator_expression"?"计算器算式结果（条件或逆运算未全过校验，供参考）":"模型参考值（未通过校验，可能有误）");
      extra+=`<div style="font-size:11.5px;color:#8b97ab;margin-top:6px;font-weight:400">${note}</div>`;
    }
    st.fw.innerHTML=`<div class="final-label"><span>output</span>${badges}</div><div class="final${failed?" failed":""}">${main}${extra}</div>`;
    if(ev.usage){
      st.meta.style.display="block";
      const mName=ev.usage.model_label||ev.usage.model||"";
      st.meta.textContent=`总用时 ${fmtDur(ev.usage.elapsedMs)} · prompt ${ev.usage.promptTokens} tok · 生成 ${ev.usage.generatedTokens} tok · ${ev.usage.tokensPerSec||"?"} tok/s · ${ev.rounds||1} 轮${mName?" · "+mName:""}`;
    }
  }

  return {
    apply, stopTimer, stopLive:stopTimer,
    startLive(){
      startTs=Date.now();
      st.liveTime.textContent="用时 0 ms";
      timerId=setInterval(()=>{st.liveTime.textContent="用时 "+fmtDur(Date.now()-startTs);},200);
      activeTimers.add(timerId);
    },
    finishRender(m){
      stopTimer();
      if(m.done && lastFinal) renderFinal(lastFinal);
      else if(!m.done){st.spin.style.display="none";st.st.textContent="未完成";}
    },
    onEvent(ev,m){ apply(ev,true); if(m){m.events=m.events||[]; m.events.push(ev); if(ev.type==="final")m.done=true; saveSessions();} }
  };
}

async function send(){
  const q=$("input").value.trim(), key=getKey();
  if(!key){openKey();$("keyNote").textContent=T("请先输入或生成一个 API Key。","Please enter or generate an API Key first.");return;}
  if(!q)return;
  curQuestion=q;
  if(ctrl){ctrl.abort();ctrl=null;}
  let sess=history.find(s=>s.id===activeId);
  if(!sess){sess={id:Date.now().toString(),title:q.slice(0,24),msgs:[],pinned:false,updatedAt:Date.now()};history.push(sess);activeId=sess.id;}
  sess.updatedAt=Date.now();
  if(!sess.msgs.length && $("messages").querySelector(".hero")) renderChat();
  sess.msgs.push({role:"user",text:q});
  const msg={role:"assistant",events:[],done:false};
  sess.msgs.push(msg); saveSessions();
  $("input").value=""; renderSess();
  const hero=$("messages").querySelector(".hero"); if(hero)hero.remove();
  const w=document.createElement("div"); w.className="msg user"; w.innerHTML='<div class="bubble"></div>';
  w.querySelector(".bubble").textContent=q; $("messages").appendChild(w);
  const card=addAssistantCard();
  card.startLive();
  scrollBottom();
  $("sendBtn").style.display="none"; $("stopBtn").style.display="inline-block";
  ctrl=new AbortController();
  try{
    const r=await fetch("/v1/stream",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+key},body:JSON.stringify({question:q,mode:"v2",model_id:$("modelSel").value}),signal:ctrl.signal});
    if(!r.ok){
      let d={}; try{d=await r.json();}catch(e){}
      card.onEvent({type:"error",message:d.error||("HTTP "+r.status+(r.status===401?"（API Key 无效）":""))},msg);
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
        if(line){try{card.onEvent(JSON.parse(line.slice(6)),msg);}catch(e){}}
      }
    }
  }catch(e){
    if(e.name!=="AbortError")card.onEvent({type:"error",message:String(e)},msg);
    else{card.apply({type:"error",message:"Stopped by user"},false);}
  }finally{
    card.stopLive&&card.stopLive();
    $("sendBtn").style.display="inline-flex"; $("stopBtn").style.display="none"; ctrl=null;
  }
}

function openKey(){$("keyInput").value=getKey();$("keyModal").classList.add("show");}
$("openModelInfo").onclick=()=>$("modelInfoModal").classList.add("show");
$("closeModelInfo").onclick=()=>$("modelInfoModal").classList.remove("show");
$("modelInfoModal").onclick=e=>{if(e.target===$("modelInfoModal"))$("modelInfoModal").classList.remove("show");};
// Account menu bindings are registered in initAccountUI() below.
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
      $("adminListBtn").click();
    };
    div.appendChild(btn); box.appendChild(div);
  }
  if(!d.keys.length)box.textContent="暂无用户 Key";
};
$("sendBtn").onclick=send;
$("stopBtn").onclick=()=>{if(ctrl)ctrl.abort();};
$("input").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send();}});
$("newChat").onclick=()=>{if(ctrl)ctrl.abort();activeId=null;renderSess();renderChat();};

async function loadModels(){
  const key=getKey(); if(!key) return;
  try{
    const r=await fetch("/v1/models",{headers:{"Authorization":"Bearer "+key}});
    if(!r.ok)return;
    const d=await r.json(), sel=$("modelSel");
    sel.innerHTML="";
    for(const m of d.models){
      const o=document.createElement("option"); o.value=m.id;
      o.textContent=m.label+(m.loaded_in_memory?" · 已加载":"")+(m.planned?"":"");
      sel.appendChild(o);
    }
    sel.value=d.active;
    const cur=d.models.find(m=>m.id===d.active);
    if(cur) $("modelBadge").textContent=cur.label.split(" (")[0];
  }catch(e){}
}
$("modelSel").onchange=async()=>{
  const key=getKey(); if(!key){openKey();loadModels();return;}
  const target=$("modelSel").value; $("modelSel").disabled=true;
  const prevBadge=$("modelBadge").textContent; $("modelBadge").textContent="切换模型中…";
  try{
    const r=await fetch("/v1/models/select",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+key},body:JSON.stringify({model_id:target})});
    const d=await r.json();
    if(!r.ok){alert("模型切换失败："+(d.error||r.status)); await loadModels(); return;}
    if(d.rss_before_mb&&d.rss_now_mb){
      $("modelBadge").textContent=`已切换 · 内存 ${d.rss_before_mb}→${d.rss_now_mb}MB`;
      setTimeout(()=>{loadModels();},5000);
    }
    await loadModels();
    if(d.rss_before_mb&&d.rss_now_mb){
      $("modelBadge").textContent=`已切换 · 内存 ${d.rss_before_mb}→${d.rss_now_mb}MB`;
      setTimeout(()=>{const cur=$("modelSel").selectedOptions[0]; if(cur)$("modelBadge").textContent=cur.textContent.split(" · ")[0].split(" (")[0];},5000);
    }
  }catch(e){alert("模型切换请求异常："+e); $("modelBadge").textContent=prevBadge; await loadModels();}
  finally{$("modelSel").disabled=false;if($("modelBadge").textContent==="切换模型中…")$("modelBadge").textContent=prevBadge;}
};

function setSidebarCollapsed(c){
  document.body.classList.toggle("side-collapsed",!!c);
  $("expandSide").style.display=c?"inline-flex":"none";
  try{localStorage.setItem("eea_sidebar_collapsed",c?"1":"0");}catch(e){}
}
$("collapseSide").onclick=()=>setSidebarCollapsed(true);
$("expandSide").onclick=()=>setSidebarCollapsed(false);
setSidebarCollapsed(localStorage.getItem("eea_sidebar_collapsed")==="1");

function thinkOpenPref(){return localStorage.getItem("eea_think_open")!=="0";}
function getUserName(){
  const u=(localStorage.getItem("eea_username")||"").trim();
  if(u) return u;
  const k=getKey();
  return k?("用户-"+(k.length>4?k.slice(-4):k)):"未登录";
}
function refreshAccountUI(){
  const cu=window._cloudUser||null, n=cu||getUserName(), logged=!!(cu||getKey());
  $("sideAccName").textContent=logged?n:T("账户","Account");
  $("sideAvatar").textContent=logged?n.slice(0,1).toUpperCase():T("访","G");
  $("accMenuUser").textContent=logged?(n+(getLang()==="en"?" · Signed in":" · 已登录")):T("未登录（请先设置 API Key）","Not signed in (set an API Key first)");
}
function closeAccountMenu(){$("accountMenu").style.display="none";}
function openAccountMenu(anchor){
  const m=$("accountMenu"), r=anchor.getBoundingClientRect();
  m.style.display="block";
  const mw=m.offsetWidth||210, mh=m.offsetHeight||220;
  let left=r.right-mw, top=r.bottom+8;
  if(left<8) left=8;
  if(top+mh>window.innerHeight-8) top=Math.max(8,r.top-mh-8);
  m.style.left=left+"px"; m.style.top=top+"px";
}

async function openUserInfo(){
  $("uiUsername").value=getUserName();
  const k=getKey();
  $("userInfoModal").classList.add("show");
  await refreshUserStats();
}
async function refreshUserStats(){
  const k=getKey();
  if(!k){
    $("uiCalls").textContent="0"; $("uiTokens").textContent="0"; $("uiTasks").textContent="0";
    $("uiStatus").textContent=T("未登录","Signed out");
    $("uiKeyLine").textContent=T("当前凭证：未设置（请通过 API Key 选项登录）","Credential: none (log in via API Key)");
    return;
  }
  $("uiStatus").textContent=T("查询中…","Loading…");
  try{
    const r=await fetch("/ui/account/stats",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+k},body:"{}"});
    const d=await r.json();
    if(!r.ok){$("uiStatus").textContent=T("Key 无效","Invalid Key");$("uiKeyLine").textContent=d.error||T("请先更新 API Key","Please update your API Key");return;}
    $("uiCalls").textContent=Number(d.model_calls||0).toLocaleString();
    $("uiTokens").textContent=Number(d.total_tokens||0).toLocaleString();
    $("uiTasks").textContent=Number(d.completed_tasks||0).toLocaleString();
    $("uiStatus").textContent=d.is_admin?T("已登录（管理员）","Signed in (admin)"):T("已登录","Signed in");
    $("uiKeyLine").textContent=T("当前凭证：","Credential: ")+(d.key_prefix||"");
  }catch(e){$("uiStatus").textContent=T("查询失败","Query failed");}
}

const I18N_ZH={"AI 编写的代码":"AI-written Python code","编写中…":"Writing…","✓ 运行成功":"✓ Executed","✕ 运行报错":"✕ Error","已运行":"OK","待修正":"Retry","当前使用":"Active","备选模型":"Alternative","一元一次方程":"Linear equation","一元二次方程":"Quadratic equation","分数工程应用题":"Fraction work problem","鸡兔同笼枚举":"Chicken & rabbit",
  "云端账号（跨设备同步设置与 Key）":"Cloud account (sync settings & keys)",
  "综合得分":"Overall score","默认模型":"Default","快速模型":"Fast","旧版对照":"Legacy",
  "失败重试":"Retry","适用场景":"Best for",
  "固定测评榜单：同题同管线留出 96 题（中文真题 20 · 英文留出 20 · GSM8K 20 · 工具失败重试 24 · Confirm 12）。综合得分 = 五项得分之和 ÷ 5。":"Fixed held-out benchmark of 96 problems on the same pipeline (CN 20 · EN 20 · GSM8K 20 · retry 24 · Confirm 12). Overall score = mean of the 5 items.",
  "95M 参数（95,377,152）· 上下文 640 tokens · KV-cache int8 权重 172.9 MB · 运行内存 ~420–470 MB":"95M params (95,377,152) · 640-token context · KV-cache int8 weights 172.9 MB · RAM ~420–470 MB",
  "30M 参数（30,286,464）· 上下文 512 tokens · KV-cache int8 权重约 69.5 MB · 支持算式候选自动修正":"30M params (30,286,464) · 512-token context · KV-cache int8 weights ~69.5 MB · auto candidate expression repair",
  "95M 参数（95,377,152）· 上下文 512 tokens · 权重 173.6 MB · 运行内存 ~420–470 MB":"95M params (95,377,152) · 512-token context · weights 173.6 MB · RAM ~420–470 MB",
  "强化工程、函数关系与百分比/分数题，以及工具失败后的重试纠错；带 KV 缓存增量解码。通用短题快答可切 NLA-Flash-2.0。":"Specialized for engineering, function/relation, and percentage/fraction problems, plus retry after tool failures; incremental KV-cache decoding. Switch to NLA-Flash-2.0 for quick everyday questions.",
  "30M 轻量模型，侧重工具调用失败后的自我修正与算式重写；响应快、内存占用低，适合日常短题快答。":"Lightweight 30M model focused on self-correction and expression rewriting after tool failures. Fast and low-memory, ideal for quick everyday math.",
  "早期专项版本（相遇、追及、多小问与水管分率题型），保留作历史对照，日常使用建议选 NLA-v2.4-Pro。":"Earlier specialist release (meet/chase, multi-part, and pipe-rate problems), kept for reference. For daily use, choose NLA-v2.3-Pro.",
  "固定榜单 · 留出 96 题（同题同管线）":"Fixed benchmark · 96 held-out items (same items & pipeline)",
  "会话记录":"Chats","模型介绍":"Model Info","账户":"Account","新建会话":"New Chat",
  "生成":"Generate","关闭":"Close","保存并关闭":"Save & Close","取消":"Cancel",
  "API Key 管理":"API Key Management","管理员查看 Key 列表（用当前管理 Key）":"Admin: list keys (with current key)",
  "设置":"Settings","用户信息":"User Info","退出登陆":"Log out","退出登录":"Log out",
  "个人偏好保存在当前浏览器中，保存后立即生效。":"Preferences are saved in this browser and apply immediately.",
  "用户名字（昵称）":"Display name (nickname)","语言":"Language","背景颜色":"Background theme",
  "深色（默认）":"Dark (default)","亮色":"Light","跟随系统":"Follow system",
  "Thinking / calculator 面板默认展开":"Expand Thinking / calculator panels by default",
  "清空本浏览器全部会话记录":"Clear all chats stored in this browser","清空":"Clear","保存设置":"Save settings",
  "用量按当前使用的 API Key 在服务端统计，重启服务后仍保留。":"Usage is tracked on the server per API Key and persists across restarts.",
  "用户名字":"Username","改名":"Rename","模型调用次数":"Model calls","总 token 消耗":"Total tokens",
  "总完成任务":"Completed tasks","登录状态":"Status","刷新数据":"Refresh","未设置":"Not set",
  "当前 Key：":"Current key: ","当前凭证":"Credential","未登录":"Signed out",
  "默认 · 深度自纠":"Default · Deep self-check","快速回答":"Fast response","新 · 广题型实验版":"New · Wide-topic beta",
  "总智商指数":"Overall IQ index","5 项均分":"Mean of 5 items","固定测评榜单":"Fixed benchmark",
  "中文真题":"Chinese held-out","英文留出":"English held-out","GSM8K test":"GSM8K test",
  "工具失败重试":"Tool-failure retry","Confirm 保持率":"Confirm keep rate",
  "固定榜单 · 同题同管线留出 96 题（中文真题 20 · 英文留出 20 · GSM8K 20 · 工具失败重试 24 · Confirm 12）；总智商指数 = 每项得分 × 1/5 之和":"Fixed held-out set of 96 items (CN 20 · EN 20 · GSM8K 20 · retry 24 · confirm 12); IQ index = sum of each item score x 1/5",
  "模型定位":"Positioning","条件抽取 F1":"Condition F1","条件计数准确率":"Count accuracy",
  "表达式准确率":"Expr accuracy","二轮纠错成功":"Round-2 fixes","确认准确率":"Confirm acc",
  "相遇/追及(4题)":"Meet/chase (4)","水管/多阶段(4题)":"Pipes (4)",
  "模型参数：95M（":"Params: 95M (","模型参数：30M（":"Params: 30M (","运行内存 ~420–470 MB":"RAM ~420–470 MB",
  "运行内存 ~140 MB":"RAM ~140 MB","最大上下文 512 tokens":"Max context 512 tokens","权重 173 MB":"Weights 173 MB","权重 173.6 MB":"Weights 173.6 MB","权重 70 MB":"Weights 70 MB",
  "Benchmark · 留出测试集 24 题（未见模板）":"Benchmark · 24 held-out problems (unseen templates)",
  "Benchmark · 留出测试集 24 题（可变条件数 + 单位锚点新题型）":"Benchmark · 24 held-out problems (variable condition counts + unit-anchored)",
  "Benchmark · 广题型留出 dev 小样本（18 题，真实实测）":"Benchmark · Wide-topic held-out dev sample (18 problems, measured)",
  "复杂应用题与多步条件推理首选；内置计算器校验与二轮自我纠错，准确率优先，内存占用较高。":"Best for complex word problems and multi-step condition reasoning; built-in calculator verification and two-round self-correction, higher RAM use.",
  "快速回答、轻量省内存（体积约为 95M 的三分之一）；适合日常算术、条件提取与单位换算题，资源敏感场景优先。":"Lightweight and low-memory (~1/3 the size of 95M); great for daily arithmetic, condition extraction and unit conversion.",
  "在 v2.1-Pro 基础上专项训练相遇、追及、多小问与水管分率题型：相遇/追及条件抽取明显增强（同池两轮正确率 25% vs v2.1 的 8.3%），但简单价格应用题与水管多阶段题仍不稳定。日常通用题建议先用 v2.1-Pro，新题型可切换本模型对比。":"Trained on top of v2.1-Pro for meet/chase, multi-part and pipe-rate problems: stronger meet/chase extraction (25% vs 8.3% on the same 12-problem pool), but simple price and multi-stage pipe problems remain unstable. Prefer v2.1-Pro for general use.",
  "关闭":"Close","停止":"Stop","＋ 新建会话":"+ New Chat","生成我的 Key":"Generate my key",
  "当前凭证：未设置":"Credential: none",
  "可以生成一个新 Key（":"You can generate a new key (",
  "），或粘贴已有 Key。Key 仅保存在本浏览器 localStorage。":"), or paste an existing key. Stored in this browser's localStorage.",
  "）· 最大上下文 512 tokens · 权重 173 MB · 运行内存 ~420–470 MB":") · Max context 512 tokens · Weights 173 MB · RAM ~420–470 MB",
  "）· 最大上下文 512 tokens · 权重 173.6 MB · 运行内存 ~420–470 MB":") · Max context 512 tokens · Weights 173.6 MB · RAM ~420–470 MB",
  "）· 最大上下文 512 tokens · 权重 70 MB · 运行内存 ~140 MB":") · Max context 512 tokens · Weights 70 MB · RAM ~140 MB",
  "下方 96 题固定榜单为历史版本的同管线留出评测；当前 NLA-v2.4-Pro (95M) 已升级为 S9 公式增强权重，采用新的 80 题公式留出集 + 60 题原 dev 评测口径，详见各卡片与下方说明。":"The 96-item fixed benchmark below reflects historical versions on the same pipeline. Current NLA-v2.4-Pro (95M) uses S9 formula-enhanced weights and a new 80-item formula holdout + 60-item original dev evaluation; see the cards and notes below.",
  "当前使用":"Current","当前权重":"Active weights","历史版本":"Legacy",
  "公式测试":"Formula dev","原 dev":"Original dev","纠错标签":"Fix tag","Keyword 召回":"Keyword recall",
  "95M 参数（95,377,152）· 上下文 640 tokens · KV-cache int8 权重 172.9 MB · 运行内存 ~420–470 MB · S9 公式增强权重（v95m-s9）":"95M params (95,377,152) · 640-token context · KV-cache int8 weights 172.9 MB · RAM ~420–470 MB · S9 formula-enhanced weights (v95m-s9)",
  "在 S7-R2 基础上继续训练公式与「关键词 + 条件 → 表达式」能力，长方形/正方形面积等基础公式明显增强；配合确定性 Keyword 解码，题面外幻觉词基本消除。适合带明确面积、周长、平均数条件的中文/英文应用题与直接算式。":"Further trained from S7-R2 on formulas and keyword+condition -> Expression; basic area formulas (rectangle/square) improved markedly. Paired with deterministic Keyword decoding, out-of-question hallucinated hints are nearly eliminated. Best for CN/EN word problems with explicit area/perimeter/average conditions and direct expressions.",
  "工作原理 · 从题目到答案":"How it works · from question to answer",
  "① 条件抽取（C1..Cn）":"① Condition extraction (C1..Cn)",
  "模型按协议列出题干中的数字条件；与求解无关的数字放进 C0 ignored，减少干扰项误代入。":"The model lists numeric conditions from the prompt; irrelevant numbers go to C0 ignored to avoid mis-substitution.",
  "② 关键词 + 条件 → 表达式":"② Keywords + conditions -> Expression",
  "Plan 行写出所用公式结构（如「长方形面积=长*宽」），Expression 行代入题面数字，模型不负责心算结果。":"The Plan line states the formula structure (e.g. rectangle area = length * width), and Expression substitutes prompt numbers; the model does not do mental arithmetic.",
  "③ 精确计算 + 逆运算校验":"③ Exact calculation + inverse verification",
  "后端用基于精确分数的 AST 计算器求值，Verify 行做逆运算/代入校验；纯数字算式直接走计算器快路径，不调用模型。":"The backend evaluates with an exact-fraction AST calculator and checks the Verify line; pure arithmetic goes straight to the calculator fast lane without invoking the model.",
  "④ 自纠 + 关键词确定性解码":"④ Self-correction + deterministic Keyword decoding",
  "校验不通过时把工具反馈喂回模型做第二轮重写；Keyword 行由确定性 det_expr 规则生成（词必须在题面、算符须出现在 Expression），不参与判分，仅作展示。":"On verification failure, tool feedback is fed back for a second-round rewrite. The Keyword line is generated deterministically (word must appear in the question, operator must appear in Expression) for display only; it never affects grading.",
  "当前版本能力与边界（S9 实测）":"Current capabilities & limits (S9 measured)",
  "公式能力":"Formula ability","80 题公式留出集 3.75% → 13.75%（3.7 倍）；其中正方形/平行四边形面积 20% → 70%、长方形面积 0% → 40%。":"80-item formula holdout improved 3.75% -> 13.75% (3.7x); square/parallelogram area 20% -> 70%, rectangle area 0% -> 40%.",
  "已知短板":"Known gaps","等差数列、三角形/梯形面积、长方体表面积与体积在 80 题公式测试中仍为 0%；复杂多步公式请人工复核列式。":"Arithmetic sequences, triangle/trapezoid area, and cuboid surface/volume remain at 0% on the 80-item formula holdout; double-check complex multi-step formulas manually.",
  "纠错退化":"Retry regression","工具失败重试的修正标签准确率由 91.67% 降到 62.5%，60 题原 dev 由 13.33% 降到 11.67%；报错后建议再试一次或对照条件手算校验。":"Retry fix-tag accuracy dropped 91.67% -> 62.5% and the original 60-item dev 13.33% -> 11.67%; after a tool error, retry once or cross-check the conditions manually.",
  "关键词解码":"Keyword decoding","确定性 det_expr：165 题上 ungrounded_rate 0.0303、expected_kw_recall 0.8947、exact_match 0.9455，零额外推理开销，不依赖子代理模型。":"Deterministic det_expr on 165 items: ungrounded_rate 0.0303, expected_kw_recall 0.8947, exact_match 0.9455; zero extra inference cost and no sub-agent model needed.",
  "结构常数":"Structural constants","公式固有权重常数 {0.5, 1, 2, 3, 4, 6} 与单位换算常数 {10, 60, 100, 1000} 允许出现在 Expression 中；题目特定数字仍必须来自题干条件。":"Formula constants {0.5, 1, 2, 3, 4, 6} and unit-conversion constants {10, 60, 100, 1000} are allowed in Expression; problem-specific numbers must still come from the prompt conditions.",
  "模型定位":"Model positioning","95M 轻量专用模型，不是通用大模型；答案以计算器校验后的 Expression 结果为准，纯算术题无需等待模型生成。":"A 95M task-specific model, not a general-purpose LLM. Final answers follow the calculator-verified Expression; pure arithmetic needs no model generation.",
  "下方 96 题固定榜单为历史版本的同管线留出评测；当前使用 NLA-Flash-2.1 (30M) 结构优先 + 回放恢复权重，采用新的 80 题公式留出集 + 60 题原 dev + 24 题重试评测口径，详见各卡片与下方说明。":"The 96-item fixed benchmark below reflects historical versions on the same pipeline. Current NLA-Flash-2.1 (30M) uses structure-first + recovery weights, evaluated on an 80-item formula holdout + 60-item original dev + 24-item retry suite; see the cards and notes below.",
  "30M 参数（30,286,464）· 上下文 512 tokens · KV-cache int8 权重 69.5 MB · 运行内存 ~140 MB · 结构优先 + 回放恢复权重（v30m-flash2-s10-recover）":"30M params (30,286,464) · 512-token context · KV-cache int8 weights 69.5 MB · RAM ~140 MB · structure-first + recovery weights (v30m-flash2-s10-recover)",
  "30M 轻量模型，在 Flash-2.0 上做结构复杂度优先 + 损坏首试定向补全训练，再用 20 分钟重试/确认回放恢复纠错格式；公式测试由 2.5% 提升至 17.5%，响应快、内存低。适合面积/周长类公式题与短题快答；复杂应用题请用验证器反馈并人工复核列式。":"30M lightweight model trained from Flash-2.0 with structure-first + corrupted-first-attempt targeted repair, followed by a 20-minute retry/confirm recovery stage; formula holdout improved 2.5% -> 17.5%, fast and low-memory. Best for area/perimeter formula problems and short questions; cross-check complex multi-step expressions manually.",
  "历史权重":"Historical weights","在 S7-R2 基础上继续训练公式与「关键词 + 条件 → 表达式」能力；原 dev 与工具失败重试表现强于当前 Flash，可在模型下拉框切换至 NLA-v2.4-Pro (95M) 使用。":"Further trained from S7-R2 on formulas and keyword+condition -> Expression; stronger on original dev and tool-failure retry than the current Flash. Switch to NLA-v2.4-Pro (95M) in the model dropdown to use it.",
  "当前版本能力与边界（NLA-Flash-2.1 实测）":"Current capabilities & limits (NLA-Flash-2.1 measured)",
  "80 题公式留出集 2.5% → 17.5%（7 倍）；其中圆 0% → 40%、长方形 0% → 40%、正方形/平行四边形 20% → 60%，140 题合计（60 原 dev + 80 公式）11.43%。":"80-item formula holdout improved 2.5% -> 17.5% (7x); circle 0% -> 40%, rectangle 0% -> 40%, square/parallelogram 20% -> 60%; combined 140-item (60 dev + 80 formula) 11.43%.",
  "等差数列、三角形/梯形面积、长方体体积在 80 题公式测试中仍为 0%；复杂多步公式请人工复核列式。":"Arithmetic sequences, triangle/trapezoid area, and cuboid volume remain at 0% on the 80-item formula holdout; double-check complex multi-step formulas manually.",
  "重试与确认":"Retry & confirm","20 分钟回放恢复后，24 题工具失败重试表达式 8.33% → 29.17%、修正标签 0% → 33.33%、Confirm 100%；原 dev 3.33%，弱于 95M S9（11.67% / 62.5%），可在下拉框切回 S9。":"After 20-minute recovery: 24-item retry expression 8.33% -> 29.17%, fix-tag 0% -> 33.33%, Confirm 100%; original dev 3.33%, weaker than 95M S9 (11.67% / 62.5%). Switch back to S9 via the dropdown.",
  "确定性 det_expr：165 题上 ungrounded_rate 0.0364、expected_kw_recall 0.7105、exact_match 0.897，零额外推理开销，不依赖子代理模型。":"Deterministic det_expr on 165 items: ungrounded_rate 0.0364, expected_kw_recall 0.7105, exact_match 0.897; zero extra inference cost and no sub-agent model needed.",
  "30M 轻量专用模型，不是通用大模型；答案以计算器校验后的 Expression 结果为准，纯算术题无需等待模型生成。":"A 30M task-specific model, not a general-purpose LLM. Final answers follow the calculator-verified Expression; pure arithmetic needs no model generation.",
  "所有卡片统一采用同一验证器规则与同一批冻结留出集（生成上限 max_new=160）：公式测试 80 题 · 原 dev 60 题 · 纠错标签 24 题 · Confirm 24 题 · Keyword 召回（165 题中 38 个期望关键词命中率，det_expr），不再混用旧 96 题 IQ 榜单。总分为上述 5 项指标的等权平均（算术平均）。":"All cards share one verifier rule set and the same frozen holdout sets (max_new=160): Formula 80, Original dev 60, Fix-tag 24, Confirm 24, and Keyword recall (hit rate of 38 expected keywords across 165 prompts, det_expr); the old 96-item IQ leaderboard is no longer mixed in. Overall Score is the unweighted mean of the 5 metrics above.",
  "总分":"Overall Score","Confirm":"Confirm","备选模型":"Alternative",
  "下方卡片统一展示同一套 5 项冻结留出集指标 + 等权平均总分：公式测试 80 题 · 原 dev 60 题 · 纠错标签 24 题 · Confirm 24 题 · Keyword 召回（165 题中 38 个期望关键词命中率，det_expr）。M0.1 与 Pro 使用完全相同的抽样题集与数值容差（abs(val-gold)<1e-4），区别是 M0.1 走其原生 Python/SymPy 代码沙箱管线而非 C1..Cn 协议；其「纠错标签」映射为 24 道错题的原生代码修复答对率，「Confirm」映射为 24 道原式正确但被误报题上保住正确答案的比例。":"All cards show the same 5 frozen holdout metrics + equal-weight Overall Score: Formula 80, Original dev 60, Fix-tag 24, Confirm 24, and Keyword recall (38 expected keywords over 165 prompts, det_expr). M0.1 and Pro use the exact same sampled items and numeric tolerance (abs(val-gold)<1e-4); M0.1 runs its native Python/SymPy sandbox pipeline instead of the C1..Cn protocol. For M0.1, Fix-tag maps to repair answer accuracy on 24 wrong attempts, and Confirm maps to keeping the right answer on 24 false-alarm items.",
  "跑分解读（对比 2.4-Pro 总分 51.04%）":"Benchmark notes (vs 2.4-Pro 51.04%)",
  "同一批题实测：公式测试 50.0% vs 10.0%、原 dev 20.0% vs 11.67%、纠错标签 8.33% vs 62.5%、Confirm 12.5% vs 100%、Keyword 召回 47.37% vs 71.05%。扩展训练在原有 9 个窄模板之外加入几何、数列、工程、函数、基础应用题等新域题库（1.2 亿 token，约 70% 为新域数据）并从零重训，公式测试由 0% 升到 50%（圆 100%、三角/梯形 70%）、原 dev 由 1.67% 升到 20%；Keyword 回落是模型开始真实写代码表达式、不再靠题干关键词兜底。纠错/Confirm 仍弱于 95M Pro，复杂多步题建议切换 Pro。":"Same items: Formula 50.0% vs 10.0%, Original dev 20.0% vs 11.67%, Fix-tag 8.33% vs 62.5%, Confirm 12.5% vs 100%, Keyword recall 47.37% vs 71.05%. The extended training adds new-domain corpora (geometry, sequences, engineering, functions, word problems; 120M-token corpus, ~70% new domains) beyond the original 9 narrow templates and retrains from scratch: formula holdout rises 0% -> 50% (circles 100%, triangles/trapezoids 70%), original dev 1.67% -> 20%; Keyword recall drops because the model now writes real code expressions instead of relying on question-keyword fallback. Fix-tag/Confirm still trail 95M Pro; switch to Pro for complex multi-step problems.",
  "基于条件抽取（C1..Cn）与表达式校验器的旧架构 95M 模型；面对非预设模板的文字应用题时可手动在下拉框切换对照。":"Legacy 95M model based on C1..Cn condition extraction and expression verifier; switch manually via the dropdown for non-template word problems.",

  "评测口径：NLA Online Benchmark v3（120 题 / 290 分）＝ 40 英文×2 + 40 中文×2 + 10 高难×10 + 30 幻觉×1；数值容差 1e-4，幻觉题要求明确拒答/指出无解，或只用相关数字算对。":"Benchmark: NLA Online Benchmark v3 (120 items / 290 pts) = 40 EN x2 + 40 ZH x2 + 10 hard x10 + 30 hallucination x1; numeric tolerance 1e-4; hallucination items require explicit refusal / no-solution or correct answer using only relevant numbers.",
  "英文":"English","中文":"Chinese","高难":"Hard","幻觉":"Hallucination","定位":"Positioning","能力与边界":"Capabilities & limits","优势":"Strengths","短板":"Weaknesses","资源":"Resources",
  "先写 Python/SymPy 代码再答数值的 20M 小模型。中文数列 5/5、几何 3/6（圆/三角/梯形）；英文、拒答与多步难题仍弱，权重继续训练中。":"20M model that writes Python/SymPy code then answers with the numeric result. ZH: sequences 5/5, geometry 3/6 (circle/triangle/trapezoid); EN, refusal and multi-step problems remain weak; training continues.",
  "95M C1..Cn 条件抽取旧架构，适合模板化表达式题，通用文字题与拒答仍弱。":"95M legacy C1..Cn condition-extraction architecture; suited to templated expression problems, weak on general word problems and refusal.",
  "历史对照版本。":"Legacy reference version.",
  "中文几何（圆 100%、三角/梯形 70%）、数列（40–50%）、方程/工程/鸡兔等模板题（工具模式 89.33%）。":"ZH geometry (circles 100%, triangles/trapezoids 70%), sequences (40-50%), and templated equations/work/chicken-rabbit problems (89.33% in tool mode).",
  "英文 2/80、高难 0/100；大数/小数精确算 1/5、干扰数字 7/10；复杂多步题弱，请切 2.4-Pro。":"EN 2/80, hard 0/100; big/decimal exact arithmetic 1/5, distractor numbers 7/10; complex multi-step problems weak, switch to 2.4-Pro.",
  "中文几何 4/6、数列 3/5；幻觉题 22/30（信息不足 9/10、条件矛盾 5/5），不会硬编数值。":"ZH geometry 4/6, sequence 3/5; hallucination items 22/30 (insufficient 9/10, contradictory 5/5), refuses instead of fabricating numbers.",
  "先写简短思路再写 Python/SymPy 代码；信息不足或条件矛盾会明确拒答的 20M 小模型（反幻觉 SFT 权重）。中文几何 4/6、数列 3/5；英文与高难仍弱。":"20M small model that writes a short thought then Python/SymPy code, and explicitly refuses when information is insufficient or contradictory (anti-hallucination SFT weights). ZH geometry 4/6, sequence 3/5; EN and hard problems still weak.",
  "int8 ONNX 27.5 MB，内存远低于 95M Pro，适合 512 MB 容器。":"int8 ONNX is 27.5 MB, far less RAM than 95M Pro, fits a 512 MB container.",
};
const I18N_PH={
  "输入数学问题（建议带数字条件的中文或英文应用题，或直接输入算式）…":"Enter a math problem (CN or EN word problem, or a plain expression)…",
  "粘贴 Key 或点击生成":"Paste a key or click Generate",
  "输入你的名字":"Enter your name"
};
const TEXT_ORIG=new WeakMap(), PH_ORIG=new WeakMap();
function systemLang(){
  try{
    const l=(navigator.languages&&navigator.languages[0])||navigator.language||"zh";
    return /^zh\b/i.test(l)||/^zh/i.test(l)?"zh":"en";
  }catch(e){return "zh";}
}
function getLangPref(){return localStorage.getItem("eea_lang")||"auto";}
function getLang(){const p=getLangPref();return p==="auto"?systemLang():p;}
function T(zh,en){return getLang()==="en"?en:zh;}
try{window.addEventListener("languagechange",()=>{if(getLangPref()==="auto")applyLang();});}catch(e){}
function resolveTheme(pref){
  pref=pref||localStorage.getItem("eea_theme")||"dark";
  if(pref==="auto") return window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";
  return pref==="light"?"light":"dark";
}
function applyTheme(pref){
  localStorage.setItem("eea_theme",pref||"dark");
  const t=resolveTheme(pref);
  document.documentElement.dataset.theme=t;
  document.documentElement.style.colorScheme=t;
}
try{window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",()=>{if((localStorage.getItem("eea_theme")||"dark")==="auto")applyTheme("auto");});}catch(e){}

function applyLang(){
  const lang=getLang();
  document.documentElement.lang=lang==="en"?"en":"zh-CN";
  const roots=["aside","header",".composer","#keyModal","#settingsModal","#userInfoModal","#accountMenu","#modelInfoModal"].map(s=>document.querySelector(s)).filter(Boolean);
  const skipSel="#sessList, #modelBadge, #sideAccName, #sideAvatar, #uiCalls, #uiTokens, #uiTasks, #uiStatus, #uiKeyLine, #adminKeys";
  for(const root of roots){
    const walker=document.createTreeWalker(root,NodeFilter.SHOW_TEXT,{acceptNode:n=>{
      if(n.parentElement && n.parentElement.closest(skipSel)) return NodeFilter.FILTER_REJECT;
      return n.nodeValue && n.nodeValue.trim()?NodeFilter.FILTER_ACCEPT:NodeFilter.FILTER_REJECT;
    }});
    const nodes=[]; let cur; while((cur=walker.nextNode())) nodes.push(cur);
    for(const node of nodes){
      let rec=TEXT_ORIG.get(node);
      if(!rec || node.nodeValue!==rec.last){rec={src:node.nodeValue,last:node.nodeValue};TEXT_ORIG.set(node,rec);}
      let out=rec.src;
      if(lang==="en"){
        const tr=rec.src.trim(), en=I18N_ZH[tr];
        if(en) out=rec.src.replace(tr,en);
      }
      node.nodeValue=out; rec.last=out;
    }
    const inputs=root.querySelectorAll("input[placeholder], textarea[placeholder]");
    inputs.forEach(el=>{
      const cur=el.getAttribute("placeholder")||"";
      if(!PH_ORIG.has(el)) PH_ORIG.set(el,cur);
      const orig=PH_ORIG.get(el);
      el.setAttribute("placeholder",lang==="en"?(I18N_PH[orig]||orig):orig);
    });
  }
  if($("messages").querySelector(".hero")) renderHero();
  refreshAccountUI();
}

(function initAccountUI(){
  $("topKeyBtn").onclick=e=>{e.stopPropagation();const m=$("accountMenu");if(m.style.display==="block"){closeAccountMenu();}else{openAccountMenu(e.currentTarget);}};
  $("openKeyModal").onclick=e=>{e.stopPropagation();const m=$("accountMenu");if(m.style.display==="block"){closeAccountMenu();}else{openAccountMenu(e.currentTarget);}};
  document.addEventListener("click",e=>{if(!$("accountMenu").contains(e.target))closeAccountMenu();});
  document.addEventListener("keydown",e=>{if(e.key==="Escape")closeAccountMenu();});
  window.addEventListener("resize",closeAccountMenu);

  function openSettingsModal(){
    closeAccountMenu();
    const un=getUserName();
    $("setUsername").value=un===T("未登录","Signed out")?localStorage.getItem("eea_username")||"":un;
    $("setThinkOpen").checked=thinkOpenPref();
    $("setLang").value=getLangPref();
    $("setTheme").value=localStorage.getItem("eea_theme")||"dark";
    $("settingsModal").classList.add("show");
  }
  function closeSettingsModal(revert){
    if(revert){
      applyTheme($("setTheme").dataset.init||"dark");
      const lang0=$("setLang").dataset.init||"auto";
      localStorage.setItem("eea_lang",lang0);
      applyLang();
    }
    $("settingsModal").classList.remove("show");
  }
  $("amSettings").onclick=()=>{
    $("setTheme").dataset.init=localStorage.getItem("eea_theme")||"dark";
    $("setLang").dataset.init=getLangPref();
    openSettingsModal();
  };
  $("setTheme").onchange=()=>applyTheme($("setTheme").value);
  $("setLang").onchange=()=>{localStorage.setItem("eea_lang",$("setLang").value);applyLang();};
  $("amApiKey").onclick=()=>{closeAccountMenu();openKey();};
  $("amUserInfo").onclick=()=>{closeAccountMenu();openUserInfo();};
  $("amLogout").onclick=()=>{
    closeAccountMenu();
    window._cloudUser=null;
    try{fetch("/ui/auth/logout",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"}).catch(()=>{});}catch(e){}
    localStorage.removeItem("eea_key"); localStorage.removeItem("eea_username");
    refreshKeyShort(); refreshAccountUI();
    openKey();
    $("keyInput").value=""; $("keyNote").textContent=T("已退出当前账户。请重新输入或生成一个 API Key 后继续使用。","Signed out. Please enter or generate an API Key to continue.");
  };

  $("closeSettingsBtn").onclick=()=>closeSettingsModal(true);
  $("settingsModal").onclick=e=>{if(e.target===$("settingsModal"))closeSettingsModal(true);};
  $("saveSettingsBtn").onclick=()=>{
    const v=$("setUsername").value.trim();
    if(v)localStorage.setItem("eea_username",v); else localStorage.removeItem("eea_username");
    localStorage.setItem("eea_think_open",$("setThinkOpen").checked?"1":"0");
    localStorage.setItem("eea_lang",$("setLang").value);
    applyTheme($("setTheme").value);
    applyLang(); refreshAccountUI(); $("settingsModal").classList.remove("show");
    if(typeof cloudSyncSettings==="function")cloudSyncSettings(true);
  };
  $("clearSessBtn").onclick=()=>{
    if(confirm(T("确定清空本浏览器保存的全部会话记录吗？此操作不可恢复。","Clear all chat history stored in this browser? This cannot be undone."))){
      history=[]; activeId=null; saveSessions(); renderSess(); renderChat();
    }
  };

  $("closeUserInfoBtn").onclick=()=>$("userInfoModal").classList.remove("show");
  $("userInfoModal").onclick=e=>{if(e.target===$("userInfoModal"))$("userInfoModal").classList.remove("show");};
  $("refreshStatsBtn").onclick=()=>refreshUserStats();
  $("saveUiNameBtn").onclick=()=>{
    const v=$("uiUsername").value.trim();
    if(v)localStorage.setItem("eea_username",v); else localStorage.removeItem("eea_username");
    refreshAccountUI(); $("uiUsername").value=getUserName();
    if(typeof cloudSyncSettings==="function")cloudSyncSettings(true);
  };
})();

window._cloudUser=null;
function cloudCollectSettings(){
  return {
    theme: localStorage.getItem("eea_theme")||"dark",
    lang: getLangPref(),
    think_open: thinkOpenPref()?"1":"0",
    username: localStorage.getItem("eea_username")||"",
    model_id: ($("modelSel")&&$("modelSel").value)||""
  };
}
function cloudApplySettings(s){
  if(!s||typeof s!=="object")return;
  try{
    if(s.theme){localStorage.setItem("eea_theme",s.theme);applyTheme(s.theme);}
    if(s.lang){localStorage.setItem("eea_lang",s.lang);applyLang();}
    if(s.think_open!=null)localStorage.setItem("eea_think_open",String(s.think_open)==="1"?"1":"0");
    if(typeof s.username==="string"&&s.username)localStorage.setItem("eea_username",s.username);
    if(s.model_id&&$("modelSel")){const has=Array.from($("modelSel").options).some(o=>o.value===s.model_id);if(has)$("modelSel").value=s.model_id;}
  }catch(e){}
}
function _authHeaders(){
  const h={"Content-Type":"application/json"};
  const k=getKey(); if(k)h["Authorization"]="Bearer "+k;
  return h;
}
async function cloudSyncSettings(pushOnly){
  const body={settings:cloudCollectSettings()};
  try{
    const r=await fetch("/ui/settings/sync",{method:"POST",headers:_authHeaders(),body:JSON.stringify(body)});
    const d=await r.json();
    if(d.ok&&d.synced&&d.settings&&!pushOnly)cloudApplySettings(d.settings);
  }catch(e){}
}
function refreshCloudAuthBox(){
  if(!$("cloudLoggedOut"))return;
  const u=window._cloudUser;
  $("cloudLoggedOut").style.display=u?"none":"block";
  $("cloudLoggedIn").style.display=u?"flex":"none";
  if(u)$("cloudUserLabel").textContent=u;
}
async function refreshCloudMe(){
  try{
    const r=await fetch("/ui/auth/me",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
    const d=await r.json();
    window._cloudUser=d.user?d.user.username:null;
    if(d.user&&d.settings)cloudApplySettings(d.settings);
    refreshAccountUI(); refreshCloudAuthBox();
    return d;
  }catch(e){return null;}
}
async function cloudAuthSubmit(mode){
  const username=$("cloudUserIn").value.trim(), password=$("cloudPassIn").value;
  $("cloudAuthNote").textContent="处理中…";
  try{
    const r=await fetch("/ui/auth/"+mode,{method:"POST",headers:_authHeaders(),
      body:JSON.stringify({username,password,key:getKey(),settings:cloudCollectSettings()})});
    const d=await r.json();
    if(!r.ok){$("cloudAuthNote").textContent=d.error||"操作失败";return;}
    window._cloudUser=d.username||username;
    if(d.api_key){localStorage.setItem("eea_key",d.api_key);refreshKeyShort();}
    if(d.settings)cloudApplySettings(d.settings);
    refreshAccountUI(); refreshCloudAuthBox(); refreshUserStats();
    $("cloudPassIn").value="";
    $("cloudAuthNote").textContent=T("已登录云端账号，本机设置与 Key 已同步到数据库。","Signed in; local settings and API key synced to cloud DB.");
  }catch(e){$("cloudAuthNote").textContent="网络错误，请重试";}
}
$("cloudLoginBtn").onclick=()=>cloudAuthSubmit("login");
$("cloudRegBtn").onclick=()=>cloudAuthSubmit("register");
$("cloudPassIn").onkeydown=e=>{if(e.key==="Enter")cloudAuthSubmit("login");};
$("cloudLogoutBtn").onclick=async()=>{
  try{await fetch("/ui/auth/logout",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});}catch(e){}
  window._cloudUser=null; refreshCloudAuthBox(); refreshAccountUI();
  $("cloudAuthNote").textContent=T("已退出云端账号（本浏览器 API Key 保留）。","Signed out of cloud account (local API key kept).");
};

applyTheme(localStorage.getItem("eea_theme")||"dark");
applyLang();
refreshKeyShort(); refreshAccountUI(); renderSess(); renderChat(); loadModels();
refreshCloudMe().then(()=>cloudSyncSettings(false));
</script></body></html>"""


def _handle_account_routes(h, path: str) -> bool:
    """Handle cloud account & settings sync routes. Returns True if response was sent."""
    if path not in ("/ui/auth/register", "/ui/auth/login", "/ui/auth/logout", "/ui/auth/me", "/ui/settings/sync"):
        return False
    body = h._read_json() or {}
    ip = h.client_address[0] if h.client_address else "unknown"
    secure = "https" in (h.headers.get("X-Forwarded-Proto", "") or "").lower()
    cookie_hdr = h.headers.get("Cookie", "")
    bearer = h._bearer()

    if path == "/ui/auth/logout":
        if db_ready() and cookie_hdr:
            for part in cookie_hdr.split(";"):
                k, _, v = part.strip().partition("=")
                if k == "eea_session" and v:
                    try:
                        _db_run("DELETE FROM sessions WHERE token_hash=%s", (sha(v.strip()),))
                    except Exception:
                        pass
        h._send(200, {"ok": True}, extra_headers=[_session_cookie_header("", max_age=0, secure=secure)])
        return True

    if not db_ready():
        # For read-only endpoints, degrade gracefully instead of hard 503 when not needed
        if path == "/ui/settings/sync":
            h._send(200, {"ok": True, "synced": False, "reason": "db_not_ready"})
            return True
        if path == "/ui/auth/me":
            h._send(200, {"ok": True, "db": {"enabled": DB_ENABLED, "connected": False}, "user": None, "settings": None})
            return True
        ensure_db_async()
        h._send(503, {"error": "云端数据库未连接：请确认 .env 中有 DB_USER、DB_NAME、DB_PASSWORD 并已重部署（可在 /health 查看 db 状态）"})
        return True

    try:
        user = _session_user_from_cookie(cookie_hdr)
    except Exception:
        user = None

    if path == "/ui/auth/me":
        settings = None
        if user:
            try:
                settings = _get_settings_row(f"u:{user['id']}") or None
            except Exception:
                settings = None
        elif bearer and is_known_key(bearer):
            try:
                settings = _get_settings_row(f"k:{sha(bearer)}") or None
            except Exception:
                settings = None
        h._send(200, {"ok": True, "db": {"enabled": DB_ENABLED, "connected": True},
                      "user": user, "settings": settings})
        return True

    if path == "/ui/settings/sync":
        owner_key = None
        if user:
            owner_key = f"u:{user['id']}"
        elif bearer and is_known_key(bearer):
            owner_key = f"k:{sha(bearer)}"
        if not owner_key:
            h._send(200, {"ok": True, "synced": False})
            return True
        clean = _clean_settings(body.get("settings"))
        try:
            row = _db_run("SELECT settings_json FROM user_settings WHERE owner_key=%s", (owner_key,), fetch="one")
            if row is None:
                _save_settings_row(owner_key, clean)
                h._send(200, {"ok": True, "synced": True, "settings": clean, "source": "uploaded_local"})
            else:
                try:
                    stored = json.loads(row["settings_json"]) or {}
                except Exception:
                    stored = {}
                merged = dict(clean)
                merged.update(stored)
                _save_settings_row(owner_key, merged)
                h._send(200, {"ok": True, "synced": True, "settings": merged, "source": "cloud"})
        except Exception as e:
            h._send(200, {"ok": True, "synced": False})
        return True

    if path == "/ui/auth/register":
        if not _auth_rate_ok(ip):
            h._send(429, {"error": "尝试过于频繁，请 1 分钟后再试"})
            return True
        username = str(body.get("username") or "").strip()
        password = str(body.get("password") or "")
        if not re.fullmatch(r"[A-Za-z0-9_\-\u4e00-\u9fa5]{2,32}", username):
            h._send(400, {"error": "用户名需为 2-32 位字母、数字、下划线或中文"})
            return True
        if len(password) < 6 or len(password) > 128:
            h._send(400, {"error": "密码长度需为 6-128 位"})
            return True
        try:
            cur_uid = None
            try:
                res = _db_run("INSERT INTO users (username, password_hash, created_at) VALUES (%s,%s,%s)",
                              (username, _hash_password(password), int(time.time())))
            except Exception as e:
                pm = _get_pymysql()
                if isinstance(e, getattr(getattr(pm, "err", None), "IntegrityError", ())):
                    _auth_rate_fail(ip)
                    h._send(409, {"error": "用户名已被注册，可直接登录"})
                else:
                    h._send(503, {"error": "数据库暂时不可用，请稍后重试"})
                return True
            row = _db_run("SELECT id FROM users WHERE username=%s", (username,), fetch="one")
            uid = int(row["id"])
        except Exception as e:
            h._send(500, {"error": "创建账户失败: " + type(e).__name__})
            return True

        clean_s = _clean_settings(body.get("settings"))
        # Bind existing valid key, or issue a new bound key for this account
        in_key = str(body.get("key") or bearer or "")
        api_key = None
        try:
            if in_key.startswith("sk-eea-") and is_known_key(in_key):
                api_key = in_key
                _db_run("UPDATE api_keys SET user_id=%s WHERE key_hash=%s", (uid, sha(api_key)))
            else:
                api_key = _create_bound_key(user_id=uid, note=username)
            _save_settings_row(f"u:{uid}", clean_s)
            if api_key:
                _save_settings_row(f"k:{sha(api_key)}", clean_s)
        except Exception as e:
            h._send(500, {"error": "初始化 Key/设置失败: " + type(e).__name__})
            return True

        tok = _new_session_row(uid)
        h._send(200, {"ok": True, "user_id": uid, "username": username, "api_key": api_key, "settings": clean_s},
                extra_headers=[_session_cookie_header(tok, secure=secure)])
        return True

    if path == "/ui/auth/login":
        if not _auth_rate_ok(ip):
            h._send(429, {"error": "尝试过于频繁，请 1 分钟后再试"})
            return True
        username = str(body.get("username") or "").strip()
        password = str(body.get("password") or "")
        row = _db_run("SELECT id, username, password_hash FROM users WHERE username=%s", (username,), fetch="one")
        ok_pw = _verify_password(password, row["password_hash"]) if row else (
            _hash_password(password) and False)
        if not row or not ok_pw:
            _auth_rate_fail(ip)
            h._send(401, {"error": "用户名或密码错误"})
            return True
        uid = int(row["id"])
        in_key = str(body.get("key") or bearer or "")
        api_key = None
        try:
            if in_key.startswith("sk-eea-") and is_known_key(in_key):
                api_key = in_key
                _db_run("UPDATE api_keys SET user_id=%s WHERE key_hash=%s", (uid, sha(api_key)))
            else:
                api_key = _create_bound_key(user_id=uid, note=username)
            clean_s = _clean_settings(body.get("settings"))
            stored = _get_settings_row(f"u:{uid}")
            if not stored and in_key.startswith("sk-eea-") and is_known_key(in_key):
                try:
                    stored = _get_settings_row(f"k:{sha(in_key)}")
                except Exception:
                    stored = {}
            merged = dict(clean_s)
            merged.update(stored or {})
            _save_settings_row(f"u:{uid}", merged)
            if api_key:
                _save_settings_row(f"k:{sha(api_key)}", merged)
        except Exception:
            merged = {}
        tok = _new_session_row(uid)
        h._send(200, {"ok": True, "user_id": uid, "username": row["username"], "api_key": api_key, "settings": merged},
                extra_headers=[_session_cookie_header(tok, secure=secure)])
        return True

    return False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(fmt % args, flush=True)

    def _send(self, code, obj, extra_headers=None):
        import gzip
        body = json.dumps(obj, ensure_ascii=False, default=_json_default).encode("utf-8")
        use_gz = len(body) > 256 and "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gz:
            body = gzip.compress(body, compresslevel=5)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        for hk, hv in (extra_headers or []):
            self.send_header(hk, hv)
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str):
        import gzip, hashlib
        raw = html.encode("utf-8")
        etag = '"' + hashlib.md5(raw).hexdigest()[:16] + '"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        use_gz = "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
        body = gzip.compress(raw, compresslevel=6) if use_gz else raw
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        if use_gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        if getattr(self, "_body_fully_read", False):
            return getattr(self, "_body_cache", b"")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except Exception:
            length = 0
        self._body_fully_read = True
        if length <= 0:
            self._body_cache = b""
        elif length > 262144:
            self._body_cache = b""
            self.close_connection = True
        else:
            self._body_cache = self.rfile.read(length)
        return self._body_cache

    def _drain_body(self):
        if getattr(self, "_body_fully_read", False):
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except Exception:
            length = 0
        if 0 < length <= 262144:
            self.rfile.read(length)
        self._body_fully_read = True

    def _read_json(self):
        try:
            b = self._read_body()
            if not b:
                return {}
            d = json.loads(b.decode("utf-8"))
            return d if isinstance(d, (dict, list)) else {}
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
            self._send(200, {"ok": True, "rss_mb": rss_mb(), "active_model": _active_model_id,
                             "loaded_model": _loaded_model_id,
                             "db": {"enabled": DB_ENABLED, "connected": db_ready(),
                                    "migrated_keys": _DB_STATE["migrated_keys"]}})
        elif self.path == "/v1/models":
            self._send(200, list_models())
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self._send(404, {"error": "not found"})

    def _sse(self, ev):
        raw = ("data: " + json.dumps(ev, ensure_ascii=False, default=_json_default) + "\n\n").encode("utf-8")
        try:
            self.wfile.write(raw)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            raise ClientGone() from e

    def _maybe_switch_locked(self, body: dict):
        if not isinstance(body, dict):
            return
        mid = body.get("model_id")
        if mid and isinstance(mid, str) and mid != _active_model_id:
            if not ALLOW_MODEL_SWITCH:
                raise RuntimeError("model switching is disabled on this server")
            _switch_model_locked(mid)

    def handle_one_request(self):
        # BaseHTTPRequestHandler reuses this instance across keep-alive requests; reset per-request body state
        self._body_fully_read = False
        self._body_cache = b""
        return super().handle_one_request()

    def do_POST(self):
        try:
            self._do_POST_dispatch()
        finally:
            self._drain_body()

    def _do_POST_dispatch(self):
        if _handle_account_routes(self, self.path):
            return
        if self.path == "/v1/models/select":
            if ALLOW_MODEL_SWITCH is False:
                self._send(403, {"error": "model switching disabled"})
                return
            if MODEL_SWITCH_ADMIN_ONLY:
                if not self._is_admin():
                    self._send(403, {"error": "admin key required to switch model"})
                    return
            elif not valid_key(self._bearer()):
                self._send(401, {"error": "unauthorized"})
                return
            body = self._read_json()
            mid = body.get("model_id") if isinstance(body, dict) else None
            if not mid or not isinstance(mid, str):
                self._send(400, {"error": "model_id required"})
                return
            try:
                res = switch_model(mid)
            except ValueError as e:
                self._send(400, {"error": str(e)})
                return
            except Exception as e:
                self._send(500, {"error": str(e)[:240], "active": _active_model_id})
                return
            self._send(200, res)
            return

        if self.path == "/ui/keys":
            body = self._read_json()
            try:
                key = issue_key(body.get("note", "") if isinstance(body, dict) else "")
            except RuntimeError as e:
                self._send(429, {"error": str(e)})
                return
            try:
                u = _session_user_from_cookie(self.headers.get("Cookie", ""))
                if u and db_ready():
                    _db_run("UPDATE api_keys SET user_id=%s WHERE key_hash=%s", (u["id"], sha(key)))
            except Exception:
                pass
            self._send(200, {"api_key": key, "note": "save this key; it will not be shown again"})
            return

        if self.path == "/ui/keys/list":
            if not self._is_admin():
                self._send(403, {"error": "admin key required"})
                return
            keys = load_keys()
            items = [{"prefix": v.get("prefix"), "note": v.get("note"), "created_at": v.get("created_at"), "calls": v.get("calls")}
                     for v in keys.values()]
            if db_ready():
                try:
                    rows = _db_run("SELECT prefix, note, created_at, calls FROM api_keys WHERE revoked=0 ORDER BY created_at DESC LIMIT 500", fetch="all")
                    seen = {x["prefix"] for x in rows}
                    items = list(rows) + [x for x in items if x["prefix"] not in seen]
                except Exception:
                    pass
            self._send(200, {"keys": sorted(items, key=lambda x: -x.get("created_at", 0))[:500]})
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
            if db_ready() and prefix:
                try:
                    n = _db_run("UPDATE api_keys SET revoked=1 WHERE prefix=%s", (prefix,))
                    hit = hit or (n > 0)
                except Exception:
                    pass
            self._send(200, {"ok": bool(hit), "revoked": max(len(hit), 1 if hit else 0)})
            return

        if self.path == "/ui/account/stats":
            key = self._bearer()
            if not is_known_key(key):
                self._send(401, {"error": "unauthorized"})
                return
            self._send(200, account_info(key))
            return

        if self.path == "/v1/stream":
            tok = self._bearer()
            if not valid_key(tok):
                self._send(401, {"error": "unauthorized"})
                return
            body = self._read_json()
            prompt = body.get("question", "") if isinstance(body, dict) else ""
            mode = body.get("mode", "v2") if isinstance(body, dict) else "v2"
            if not isinstance(prompt, str) or not prompt.strip():
                self._send(400, {"error": "question required"})
                return
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            final_box = []
            verbose_trace = bool(isinstance(body, dict) and body.get("verbose_trace"))
            batch = {"round": None, "turn": None, "source": None, "parts": [], "chars": 0, "last": time.time()}

            def flush_delta():
                if batch["parts"]:
                    out_ev = {"type": "delta", "round": batch["round"], "text": "".join(batch["parts"])}
                    if batch["turn"] is not None:
                        out_ev["turn"] = batch["turn"]
                    if batch["source"] is not None:
                        out_ev["source"] = batch["source"]
                    self._sse(out_ev)
                    batch["parts"] = []
                    batch["chars"] = 0
                batch["last"] = time.time()

            def emit_and_track(ev):
                if not isinstance(ev, dict):
                    self._sse(ev)
                    return
                if ev.get("type") == "delta":
                    r = ev.get("round", 1)
                    t = ev.get("turn")
                    if batch["parts"] and (r != batch["round"] or t != batch["turn"]):
                        flush_delta()
                    batch["round"] = r
                    batch["turn"] = t
                    batch["source"] = ev.get("source")
                    batch["parts"].append(ev.get("text") or "")
                    batch["chars"] += len(ev.get("text") or "")
                    if batch["chars"] >= 32 or (batch["parts"] and time.time() - batch["last"] >= 0.14):
                        flush_delta()
                    return
                flush_delta()
                if ev.get("type") == "final":
                    final_box.append(ev)
                    if not verbose_trace:
                        ev = dict(ev)
                        ev.pop("trace", None)
                self._sse(ev)

            try:
                with _lock:
                    self._maybe_switch_locked(body)
                    run_inference(prompt, mode, emit=emit_and_track)
                flush_delta()
            except ClientGone:
                print("client disconnected during stream", flush=True)
            except Exception as e:
                print("stream error:", repr(e), flush=True)
                try:
                    self._sse({"type": "error", "message": str(e)[:200]})
                except Exception:
                    pass
            finally:
                try:
                    flush_delta()
                except Exception:
                    pass
                record_usage(tok, final_box[0] if final_box else None)
            return

        if self.path in ("/v1/solve", "/v1/chat/completions"):
            tok = self._bearer()
            if not valid_key(tok):
                self._send(401, {"error": "unauthorized"})
                return
            body = self._read_json()
            prompt = body.get("question", "") if isinstance(body, dict) else ""
            mode = body.get("mode", "v2") if isinstance(body, dict) else "v2"
            if not isinstance(prompt, str) or not prompt.strip():
                self._send(400, {"error": "question required"})
                return
            final = {}
            def capture(ev):
                if ev.get("type") == "final":
                    final.update(ev)
            try:
                with _lock:
                    self._maybe_switch_locked(body)
                    run_inference(prompt, mode, emit=capture)
            except Exception as e:
                print("error:", repr(e), flush=True)
                self._send(500, {"error": "inference failed"})
                return
            finally:
                record_usage(tok, final or None)
            self._send(200, {"ok": True, "answer": final.get("answer"), "verified": final.get("verified"),
                             "self_corrected": final.get("self_corrected"), "reason": final.get("reason"),
                             "alternative_answer": final.get("alternative_answer"), "source": final.get("source"),
                             "candidate_answer": final.get("candidate_answer"),
                             "code": final.get("python_code"), "code_blocks": final.get("code_blocks"),
                             "tool_feedback": final.get("tool_feedback"), "tool_trace": final.get("tool_trace"),
                             "trace": final.get("trace"), "usage": final.get("usage")})
            return

        self._send(404, {"error": "not found"})


if __name__ == "__main__":
    init()
    print("listening on", PORT, flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

