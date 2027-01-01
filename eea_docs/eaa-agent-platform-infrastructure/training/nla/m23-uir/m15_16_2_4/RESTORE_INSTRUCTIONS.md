# NLA M15.16.2.4 Restore & Clean-Directory CPU Verification

1. Download release `NLA-M15.16.2.4-WorkingMemory-v1.0` into an empty directory:
   ```bash
   gh release download NLA-M15.16.2.4-WorkingMemory-v1.0 --archive=tar.gz -D /tmp/verify_m15_16_2_4
   tar -xzf /tmp/verify_m15_16_2_4/*.tar.gz --strip-components=1 -C /tmp/verify_m15_16_2_4
   ```
2. Verify all public SHA-256 checksums:
   ```bash
   cd /tmp/verify_m15_16_2_4 && sha256sum -c eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_4/SHA256SUMS
   ```
3. Run strict CPU-only Dev120 + Challenge60 reproduction from the clean directory:
   ```bash
   CUDA_VISIBLE_DEVICES="" /tmp/venv_m15_16_2_1/bin/python -c "
   import os, sys; os.environ['CUDA_VISIBLE_DEVICES']=''
   sys.path.insert(0, 'eaa-agent-platform-infrastructure/training/nla/m23-uir/m14/stage2')
   sys.path.insert(0, 'eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_3')
   sys.path.insert(0, 'eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_4')
   import torch
   from pathlib import Path
   from m15_16_2_3_train_eval import load_jsonl
   from m15_16_2_4_experiments import extract_initial_cache, decode_span_mat, eval_controller_at_depth, STAGE2_DIR, M16_2_3_DIR, CKPT_DIR
   from m15_16_2_4_wm_arch import RecurrentWMController
   from s2_tokenizer import Stage2BilingualTokenizer
   tok = Stage2BilingualTokenizer.load(STAGE2_DIR / 'tokenizers/s2_bilingual_12k.json')
   dv_rows = load_jsonl(M16_2_3_DIR / 'data/role_grounding_dev_120.jsonl')
   dv = extract_initial_cache(CKPT_DIR / 'boundary_B_biaffine_span_s2_seed43.pt', STAGE2_DIR / 'checkpoints/s2_12m_kaggle_14m_infer_fp16.zip', tok, dv_rows)
   init_dv = decode_span_mat(dv['init_span_mat'], dv['init_pres_logits'], dv['init_status_logits'], dv['init_pol_logits'], dv)
   ck = torch.load(CKPT_DIR / 'oof_compressed_retrieval_s44.pt', map_location='cpu', weights_only=False)
   mod = RecurrentWMController(**ck['kwargs']); mod.load_state_dict(ck['state_dict'], strict=True)
   res = eval_controller_at_depth(mod, dv, init_dv, tok, n_iters=4, token_budget=256)
   print('DEV120 REPRO:', {k: res[k] for k in ('frame_em','avg_core_f1','correction_regression')})
   "
   ```
