"use strict";

// Minimal Enzonic (Node free tier) inference API for EEA ONNX models.
// Env: PORT, API_KEY, MODEL_PATH, TOKENIZER_PATH, MAX_NEW_TOKENS, CTX_LEN, EOS_ID
const http = require("http");
const fs = require("fs");
const path = require("path");
const ort = require("@onnxruntime-node");
const { SentencePieceProcessor } = require("@agnai/sentencepiece-js");

const PORT = Number(process.env.PORT || 3000);
const API_KEY = process.env.API_KEY || "";
const MODEL_PATH = process.env.MODEL_PATH || path.join(__dirname, "model.onnx");
const TOKENIZER_PATH = process.env.TOKENIZER_PATH || path.join(__dirname, "spm.model");
const MAX_NEW_TOKENS = Number(process.env.MAX_NEW_TOKENS || 256);
const CTX_LEN = Number(process.env.CTX_LEN || 1024);
const BOS_ID = Number(process.env.BOS_ID || 3);
const EOS_ID = Number(process.env.EOS_ID || 4);
const MAX_BODY = 16 * 1024;

let session = null;
let tokenizer = null;
let queue = Promise.resolve();

function log(...a) {
  console.log(new Date().toISOString(), ...a);
}

async function init() {
  if (!fs.existsSync(MODEL_PATH)) throw new Error("model not found: " + MODEL_PATH);
  if (!fs.existsSync(TOKENIZER_PATH)) throw new Error("tokenizer not found: " + TOKENIZER_PATH);
  session = await ort.InferenceSession.create(MODEL_PATH, {
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });
  tokenizer = new SentencePieceProcessor();
  await tokenizer.load(TOKENIZER_PATH);
  log("model loaded:", MODEL_PATH, "inputs:", session.inputNames.join(","));
}

async function generate(prompt) {
  const promptIds = Array.from(tokenizer.encodeIds(prompt)).map(Number).filter((x) => x >= 0);
  const ids = [BOS_ID, ...promptIds];
  if (ids.length <= 1) throw new Error("empty prompt");
  const inputName = session.inputNames[0];
  const maxNew = Math.min(MAX_NEW_TOKENS, Math.max(1, CTX_LEN - ids.length));

  for (let i = 0; i < maxNew; i++) {
    const big = BigInt64Array.from(ids.map((x) => BigInt(x)));
    const feeds = {};
    feeds[inputName] = new ort.Tensor("int64", big, [1, ids.length]);
    const out = await session.run(feeds);
    const logits = out[session.outputNames[0]];
    const dims = logits.dims; // [1, seq, vocab]
    const vocab = dims[dims.length - 1];
    const seq = dims[dims.length - 2];
    const offset = (seq - 1) * vocab;
    const data = logits.data;
    let best = 0;
    let bestVal = -Infinity;
    for (let v = 0; v < vocab; v++) {
      const val = data[offset + v];
      if (val > bestVal) { bestVal = val; best = v; }
    }
    if (best === EOS_ID) break;
    ids.push(best);
  }
  const genIds = ids.slice(promptIds.length + 1);
  const text = tokenizer.decodeIds(genIds);
  return { text, promptTokens: promptIds.length, generatedTokens: genIds.length };
}

function readJson(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on("data", (c) => {
      size += c.length;
      if (size > MAX_BODY) { reject(new Error("body too large")); req.destroy(); return; }
      chunks.push(c);
    });
    req.on("end", () => {
      try { resolve(JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}")); }
      catch (e) { reject(new Error("invalid json")); }
    });
    req.on("error", reject);
  });
}

function send(res, code, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(code, { "Content-Type": "application/json; charset=utf-8", "Content-Length": Buffer.byteLength(body) });
  res.end(body);
}

function authorized(req) {
  if (!API_KEY) return true;
  const h = req.headers.authorization || "";
  return h === "Bearer " + API_KEY;
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === "GET" && req.url === "/health") {
      return send(res, 200, { ok: true, rss_mb: Math.round(process.memoryUsage().rss / 1048576) });
    }
    if (req.method !== "POST" || (req.url !== "/v1/solve" && req.url !== "/v1/chat/completions")) {
      return send(res, 404, { error: "not found" });
    }
    if (!authorized(req)) return send(res, 401, { error: "unauthorized" });

    const body = await readJson(req);
    let prompt = "";
    if (typeof body.question === "string") prompt = body.question;
    else if (Array.isArray(body.messages)) {
      prompt = body.messages.map((m) => `${m.role || "user"}: ${m.content || ""}`).join("\n") + "\nassistant:";
    } else return send(res, 400, { error: "question or messages required" });

    // Serial queue: concurrency 1 keeps peak memory bounded on 512 MB.
    const job = queue.then(() => generate(prompt));
    queue = job.catch(() => {});
    const result = await job;
    return send(res, 200, { ok: true, answer: result.text, usage: result });
  } catch (e) {
    log("error:", e && e.message);
    return send(res, 500, { error: "inference failed" });
  }
});

init()
  .then(() => server.listen(PORT, "0.0.0.0", () => log("listening on", PORT)))
  .catch((e) => { log("startup failed:", e && e.message); process.exit(1); });
