"""Export NLA-M0.1-flash-preview PyTorch weights to FP32 and dynamic-int8 ONNX and verify parity."""
import argparse
import json
import os
import shutil

import numpy as np
import torch
import torch.nn as nn

from .model import M01PilotLM, PilotConfig


class LogitsWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids)["logits"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out_dir", default="/tmp/m01_export")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = PilotConfig.from_dict(ck["model_config"])
    model = M01PilotLM(cfg)
    state = ck.get("model_state_dict", ck)
    model.load_state_dict(state, strict=True)
    model.eval()
    wrapper = LogitsWrapper(model).eval()

    dummy = torch.randint(1, cfg.vocab_size, (1, 32), dtype=torch.long)
    fp32_path = os.path.join(args.out_dir, "m01_model_fp32.onnx")
    int8_path = os.path.join(args.out_dir, "m01_model_int8.onnx")

    try:
        torch.onnx.export(
            wrapper, dummy, fp32_path,
            input_names=["input_ids"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    except TypeError:
        torch.onnx.export(
            wrapper, dummy, fp32_path,
            input_names=["input_ids"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
            opset_version=17, do_constant_folding=True,
        )

    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType

    sess = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    test_in = torch.randint(1, cfg.vocab_size, (2, 48), dtype=torch.long)
    with torch.no_grad():
        ref_logits = wrapper(test_in).numpy()
    ort_logits = sess.run(None, {"input_ids": test_in.numpy()})[0]
    max_diff = float(np.max(np.abs(ref_logits - ort_logits)))

    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
    sess_q = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
    q_logits = sess_q.run(None, {"input_ids": test_in.numpy()})[0]
    top1_agree = float((np.argmax(ref_logits, axis=-1) == np.argmax(q_logits, axis=-1)).mean())

    shutil.copyfile(args.tokenizer, os.path.join(args.out_dir, "tokenizer.json"))
    summary = {
        "model": "NLA-M0.1-flash-preview",
        "params": sum(p.numel() for p in model.parameters()),
        "fp32_onnx_mb": round(os.path.getsize(fp32_path) / 1e6, 2),
        "int8_onnx_mb": round(os.path.getsize(int8_path) / 1e6, 2),
        "fp32_max_logit_diff": max_diff,
        "int8_top1_token_agreement": top1_agree,
        "note": "Standalone preview ONNX (full-sequence logits output, not yet wired into production NLA pipeline).",
    }
    with open(os.path.join(args.out_dir, "m01_export_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
