# NLA M15.16.2.3 Restore & Clean-Directory CPU Verification

1. Download the release archive `NLA-M15.16.2.3-RoleGrounding-v1.0` into an empty directory:
   ```bash
   gh release download NLA-M15.16.2.3-RoleGrounding-v1.0 --archive=tar.gz -D /tmp/verify_m15_16_2_3
   tar -xzf /tmp/verify_m15_16_2_3/*.tar.gz --strip-components=1 -C /tmp/verify_m15_16_2_3
   ```
2. Verify all public SHA-256 checksums:
   ```bash
   cd /tmp/verify_m15_16_2_3 && sha256sum -c eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_3/SHA256SUMS
   ```
3. Run strict CPU-only Dev (`n=120`) reproduction with `rg_frozen_s2_12m_R1_role_grounding_s43.pt`:
   ```bash
   CUDA_VISIBLE_DEVICES="" /tmp/venv_m15_16_2_1/bin/python -c "
   import os, sys; os.environ['CUDA_VISIBLE_DEVICES']=''
   sys.path.insert(0, 'eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_3')
   import torch
   from pathlib import Path
   from m15_16_2_3_arch import RoleGroundingModel
   from m15_16_2_3_train_eval import load_frozen_encoder, load_jsonl, encode_split, evaluate_model, STAGE2_DIR, DATA_DIR, CKPT_DIR
   from s2_tokenizer import Stage2BilingualTokenizer
   tok = Stage2BilingualTokenizer.load(STAGE2_DIR / 'tokenizers/s2_bilingual_12k.json')
   enc = load_frozen_encoder(STAGE2_DIR / 'checkpoints/s2_12m_kaggle_14m_infer_fp16.zip')
   dv = encode_split(enc, tok, load_jsonl(DATA_DIR / 'role_grounding_dev_120.jsonl'), max_len=96)
   ck = torch.load(CKPT_DIR / 'rg_frozen_s2_12m_R1_role_grounding_s43.pt', map_location='cpu', weights_only=False)
   mod = RoleGroundingModel(ck['arch_name']); mod.load_state_dict(ck['state_dict'], strict=True)
   ov = evaluate_model(mod, dv, tok)['overall']
   print('DEV REPRO:', {k: round(ov[k], 4) for k in ('frame_em','avg_core_f1','status_macro_f1','rev_disamb_acc','pair_auc')})
   "
   ```
