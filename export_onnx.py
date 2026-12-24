"""Export an EEA checkpoint (20M NLAFoundationLM) to ONNX, quantize to int8,
convert the SentencePiece tokenizer to tokenizer.json, and verify.

Example (20M baseline6000, archived in the EEA repo):
    python export_onnx.py \
        --checkpoint baseline6000_model.pt \
        --model-code nla_foundation_model.py \
        --spm nla_bilingual_spm32k.model \
        --out_dir ./EEA-api

Outputs:
    EEA-api/model.fp32.onnx
    EEA-api/model.int8.onnx   (rename to model.onnx before deploying)
    EEA-api/tokenizer.json
"""
import argparse
import importlib.util
import os
import sys

import torch
import torch.nn as nn


def load_module(model_code_path: str):
    spec = importlib.util.spec_from_file_location("eea_model", model_code_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_model(checkpoint_path: str, model_code_path: str):
    mod = load_module(model_code_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = mod.FoundationConfig.from_dict(ckpt["model_config"])
    model = mod.NLAFoundationLM(cfg)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    print("loaded model params:", n, "config:", ckpt["model_config"])
    return model, cfg


class LogitsOnly(nn.Module):
    """NLAFoundationLM.forward returns a dict; ONNX needs a tensor output."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids)["logits"]


def export_fp32(model, out_path: str, vocab_size: int = 32768, seq: int = 16):
    wrapper = LogitsOnly(model).eval()
    dummy = torch.randint(0, vocab_size, (1, seq), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            out_path,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
            opset_version=17,
            do_constant_folding=True,
        )
    print("exported:", out_path)


def quantize_int8(src: str, dst: str):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=src,
        model_output=dst,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    print("quantized:", dst)


def verify(model, dst: str, vocab_size: int = 32768, seq: int = 16):
    import numpy as np
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    ids = rng.integers(0, vocab_size, size=(1, seq), dtype=np.int64)
    with torch.no_grad():
        ref = model(torch.from_numpy(ids))["logits"].numpy()
    sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input_ids": ids})[0]
    diff = np.abs(ref - out)
    top1 = (ref.argmax(-1) == out.argmax(-1)).mean()
    print(f"torch-vs-int8: max_abs_diff={diff.max():.4f} mean_abs_diff={diff.mean():.4f} top1_agree={top1:.4f}")
    if top1 < 0.9:
        print("WARNING: top1 agreement < 0.90; consider keeping embedding/lm_head fp16 or QAT.")


def convert_spm(spm_path: str, out_path: str):
    """Convert SentencePiece model to HF tokenizer.json for the Node `tokenizers` package."""
    try:
        from tokenizers import SentencePieceUnigramTokenizer

        tok = SentencePieceUnigramTokenizer.from_spm(spm_path)
    except Exception:
        from transformers import LlamaTokenizer
        from transformers.convert_slow_tokenizer import convert_slow_tokenizer

        slow = LlamaTokenizer(vocab_file=spm_path, legacy=False)
        tok = convert_slow_tokenizer(slow)
    try:
        tok.post_processor = None  # server.js adds BOS explicitly
    except Exception:
        pass
    tok.save(out_path)
    print("tokenizer.json saved:", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model-code", required=True, help="path to nla_foundation_model.py")
    ap.add_argument("--spm", default="", help="optional; tokenizer is served by sentencepiece-js in Node")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--vocab_size", type=int, default=32768)
    ap.add_argument("--skip_quant", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model, cfg = build_model(args.checkpoint, args.model_code)
    fp32_path = os.path.join(args.out_dir, "model.fp32.onnx")
    int8_path = os.path.join(args.out_dir, "model.int8.onnx")
    export_fp32(model, fp32_path, getattr(cfg, "vocab_size", args.vocab_size))
    if not args.skip_quant:
        quantize_int8(fp32_path, int8_path)
        verify(model, int8_path, getattr(cfg, "vocab_size", args.vocab_size))
    print("done. rename model.int8.onnx -> model.onnx before committing.")


if __name__ == "__main__":
    main()
