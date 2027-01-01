"""Measure tokenizer efficiency on representative corpus samples.

Compares a ``tokenizers``-format tokenizer (e.g. GPT-2, by HF name or local
``tokenizer.json``) and/or the repo's SentencePiece ``spm.model`` on text
samples from each corpus stream, reporting tokens/char, bytes/token and
(for Chinese) tokens/Han character.  Use the numbers -- measured on *your*
actual Wiki/OpenCSG/FineWeb-Edu/Stack-Edu samples -- to decide whether the
GPT-2 tokenizer's share of the v1 corpus is efficient enough, or whether to
switch v2 to a dedicated multilingual tokenizer before committing GPU hours:

    python l_series/measure_tokenizer.py \
        --tokenizer-json gpt2 --spm-model spm.model \
        --sample zh=/tmp/toksamples/zh.txt \
        --sample en=/tmp/toksamples/en.txt \
        --sample code=/tmp/toksamples/code.txt

Sample files are plain text (``.txt`` / ``.txt.gz``), truncated to
--max-chars.  Grabbing samples: first ~200KB of any mounted raw text file,
e.g. ``zcat <wiki-shard.txt.gz> | head -c 200000 > zh.txt``; for parquet/HF
sources dump a few documents' text fields to a .txt the same way.
"""

import argparse
import gzip
import re
import sys

HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def read_sample(path, max_chars):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        return f.read(max_chars)


def load_fast_tokenizer(spec):
    from tokenizers import Tokenizer
    try:
        tok = Tokenizer.from_pretrained(spec) if not spec.endswith(".json") else Tokenizer.from_file(spec)
    except Exception:
        from huggingface_hub import hf_hub_download
        repo = "openai-community/gpt2" if spec == "gpt2" else spec
        tok = Tokenizer.from_file(hf_hub_download(repo_id=repo, filename="tokenizer.json"))
    return {
        "name": f"tokenizers:{spec}",
        "vocab": tok.get_vocab_size(),
        "unk_id": None,
        "encode": lambda t: tok.encode(t, add_special_tokens=False).ids,
    }


def load_spm_tokenizer(path):
    try:
        import sentencepiece as spm
    except Exception as e:
        raise SystemExit("measure_tokenizer needs `sentencepiece` for --spm-model: pip install sentencepiece") from e
    sp = spm.SentencePieceProcessor()
    sp.load(path)
    return {
        "name": f"sentencepiece:{path}",
        "vocab": sp.get_piece_size(),
        "unk_id": sp.unk_id(),
        "encode": lambda t: sp.encode(t, out_type=int),
    }


def metrics(text, ids, unk_id=None):
    n_han = len(HAN_RE.findall(text))
    m = {
        "chars": len(text),
        "bytes": len(text.encode("utf-8")),
        "han": n_han,
        "tokens": len(ids),
        "tok_per_char": len(ids) / max(1, len(text)),
        "bytes_per_tok": len(text.encode("utf-8")) / max(1, len(ids)),
        "tok_per_han": (len(ids) / n_han) if n_han else None,
        "unk": ids.count(unk_id) if unk_id is not None else None,
    }
    return m


def main():
    p = argparse.ArgumentParser(description="Compare tokenizer efficiency on corpus samples")
    p.add_argument("--tokenizer-json", default="", help="tokenizers tokenizer.json path or HF name (e.g. gpt2)")
    p.add_argument("--spm-model", default="", help="SentencePiece .model path (e.g. spm.model)")
    p.add_argument("--sample", action="append", required=True, help="label=path (repeatable), e.g. zh=/tmp/zh.txt")
    p.add_argument("--max-chars", type=int, default=200_000)
    args = p.parse_args()
    if not args.tokenizer_json and not args.spm_model:
        raise SystemExit("pass at least one of --tokenizer-json / --spm-model")

    tokenizers = []
    if args.tokenizer_json:
        tokenizers.append(load_fast_tokenizer(args.tokenizer_json))
    if args.spm_model:
        tokenizers.append(load_spm_tokenizer(args.spm_model))
    for t in tokenizers:
        print(f"[tok] {t['name']} vocab={t['vocab']}")

    for label_path in args.sample:
        if "=" not in label_path:
            raise SystemExit(f"--sample must be label=path, got: {label_path}")
        label, path = label_path.split("=", 1)
        text = read_sample(path, args.max_chars)
        print(f"\n== sample {label} ({path}): chars={len(text)}")
        for t in tokenizers:
            m = metrics(text, t["encode"](text), t["unk_id"])
            extra = f" tok/han={m['tok_per_han']:.3f}" if m["tok_per_han"] else ""
            unk = f" unk={m['unk']}" if m["unk"] is not None else ""
            print(f"  {t['name']:<45} tokens={m['tokens']:>8,} tok/char={m['tok_per_char']:.3f} "
                  f"bytes/tok={m['bytes_per_tok']:.2f}{extra}{unk}")


if __name__ == "__main__":
    main()
