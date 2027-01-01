# v38 activation and question-target diagnostics

Frozen v37 suite SHA-256: `e80d6c6ad6a16992756e9073dea6a791012509504656c2379a4e9d895e281c33`; 128 full prompts per checkpoint, plain and target-focused, up to 256 generated tokens per condition. Inputs were not truncated. All confidence intervals below are descriptive pair-level bootstrap intervals, not population claims.

## Full-suite generation and answer likelihood

| Model | Prompt | scored | primary correct | no EOS | at 256-token cap | mean output tokens | mean gold log-prob/token |
|---|---|---:|---:|---:|---:|---:|---:|
| D44465 | plain | 128 | 0 | 23 | 23 | 93.078 | -5.559 |
| D44465 | target_focused | 128 | 0 | 25 | 26 | 85.938 | -5.601 |
| B50465 | plain | 128 | 0 | 22 | 22 | 90.898 | -5.694 |
| B50465 | target_focused | 128 | 0 | 31 | 31 | 95.977 | -5.792 |
| E50465 | plain | 128 | 0 | 24 | 24 | 92.953 | -5.627 |
| E50465 | target_focused | 128 | 0 | 25 | 25 | 86.859 | -5.781 |

Context audit: max prompt lengths were 246 (plain), 272 (target-focused), and 99 (evidence-first controlled subset); the largest input-plus-256-token budget was 528/2048. No input was truncated.

## Task-type breakdown

| Model | Prompt | Task type | scored | primary correct | mean tokens | mean gold log-prob/token | secondary metric |
|---|---|---|---:|---:|---:|---:|---|
| D44465 | plain | natural_math | 48 | 0 | 106.958 | -4.897 | strict numeric 0; currency-tolerant 0 |
| D44465 | plain | natural_reading | 48 | 0 | 102.062 | -5.746 | exact 0; mean token F1 0.0180 |
| D44465 | plain | controlled_reading | 32 | 0 | 58.781 | -6.271 |  |
| D44465 | target_focused | natural_math | 48 | 0 | 106.625 | -4.399 | strict numeric 0; currency-tolerant 0 |
| D44465 | target_focused | natural_reading | 48 | 0 | 96.229 | -5.894 | exact 0; mean token F1 0.0158 |
| D44465 | target_focused | controlled_reading | 32 | 0 | 39.469 | -6.964 |  |
| B50465 | plain | natural_math | 48 | 0 | 119.125 | -5.128 | strict numeric 0; currency-tolerant 0 |
| B50465 | plain | natural_reading | 48 | 0 | 95.208 | -5.813 | exact 0; mean token F1 0.0229 |
| B50465 | plain | controlled_reading | 32 | 0 | 42.094 | -6.364 |  |
| B50465 | target_focused | natural_math | 48 | 0 | 95.938 | -4.775 | strict numeric 0; currency-tolerant 0 |
| B50465 | target_focused | natural_reading | 48 | 0 | 137.979 | -5.893 | exact 0; mean token F1 0.0317 |
| B50465 | target_focused | controlled_reading | 32 | 0 | 33.031 | -7.164 |  |
| E50465 | plain | natural_math | 48 | 0 | 111.479 | -5.069 | strict numeric 0; currency-tolerant 0 |
| E50465 | plain | natural_reading | 48 | 0 | 98.917 | -5.732 | exact 0; mean token F1 0.0183 |
| E50465 | plain | controlled_reading | 32 | 0 | 56.219 | -6.306 |  |
| E50465 | target_focused | natural_math | 48 | 0 | 95.188 | -4.823 | strict numeric 0; currency-tolerant 0 |
| E50465 | target_focused | natural_reading | 48 | 0 | 111.167 | -5.831 | exact 0; mean token F1 0.0310 |
| E50465 | target_focused | controlled_reading | 32 | 0 | 37.906 | -7.143 |  |

## Engram branch scalar diagnostics

| Model | Prompt | mean Engram/base RMS ratio | mean cosine to base embedding |
|---|---|---:|---:|
| E50465 | plain | 0.054 | -0.001 |
| E50465 | target_focused | 0.050 | -0.003 |
| E50465 | evidence_first | 0.056 | -0.006 |

These scalar summaries describe activation magnitude/alignment only; they do not establish whether Engram caused a behavioral effect.

## Controlled-pair answer preference and readout patching

Own-vs-foil preference is the sign of the summed reference-answer sequence log-probability margin. A pair is counted as successful only when both questions prefer their own reference answer.

| Model | Prompt | pairs | questions preferring own answer | both-own pairs | mean own-minus-foil margin | mean absolute cross-question margin gap |
|---|---|---:|---:|---:|---:|---:|
| D44465 | plain | 16 | 16/32 | 0/16 | 0.059 | 0.438 |
| D44465 | target_focused | 16 | 16/32 | 0/16 | -0.006 | 0.185 |
| B50465 | plain | 16 | 16/32 | 0/16 | 0.059 | 0.541 |
| B50465 | target_focused | 16 | 16/32 | 0/16 | 0.015 | 0.253 |
| E50465 | plain | 16 | 17/32 | 1/16 | 0.093 | 0.654 |
| E50465 | target_focused | 16 | 15/32 | 0/16 | 0.040 | 0.269 |

### Candidate-length-normalized preference sensitivity

Secondary diagnostic: compare mean log-probability per answer token instead of summed sequence log-probability. This avoids favoring shorter candidates, but is not the primary patch metric.

| Model | Prompt | questions preferring own answer | both-own pairs | mean own-minus-foil log-prob/token |
|---|---|---:|---:|---:|
| D44465 | plain | 15/32 | 0/16 | 0.021 |
| D44465 | target_focused | 16/32 | 0/16 | -0.001 |
| D44465 | evidence_first | 16/32 | 0/16 | 0.003 |
| B50465 | plain | 16/32 | 0/16 | 0.022 |
| B50465 | target_focused | 16/32 | 0/16 | 0.007 |
| B50465 | evidence_first | 17/32 | 1/16 | -0.017 |
| E50465 | plain | 16/32 | 0/16 | 0.036 |
| E50465 | target_focused | 15/32 | 0/16 | 0.015 |
| E50465 | evidence_first | 16/32 | 0/16 | -0.013 |

### Bidirectional block-output patch effect by layer

Each cell is the per-pair mean across A→B and B→A directions of the log-prob-margin shift aligned toward the source prompt. Brackets show a descriptive bootstrap 95% interval over pairs. This is local to the final prompt/readout position; small baseline gaps remain hard to interpret.

| Model | Prompt | layer | source-aligned margin shift [95% interval] | directions |
|---|---|---:|---:|---:|
| D44465 | plain | 0 | 0.096 [0.030, 0.173] | 32 |
| D44465 | plain | 1 | 0.091 [0.010, 0.177] | 32 |
| D44465 | plain | 2 | 0.133 [0.039, 0.225] | 32 |
| D44465 | plain | 3 | 0.135 [0.022, 0.254] | 32 |
| D44465 | plain | 4 | 0.199 [0.047, 0.349] | 32 |
| D44465 | plain | 5 | 0.232 [0.102, 0.365] | 32 |
| D44465 | target_focused | 0 | 0.020 [0.000, 0.045] | 32 |
| D44465 | target_focused | 1 | 0.023 [-0.008, 0.064] | 32 |
| D44465 | target_focused | 2 | 0.047 [0.007, 0.097] | 32 |
| D44465 | target_focused | 3 | 0.070 [-0.001, 0.159] | 32 |
| D44465 | target_focused | 4 | 0.142 [0.042, 0.237] | 32 |
| D44465 | target_focused | 5 | 0.116 [0.027, 0.199] | 32 |
| B50465 | plain | 0 | 0.137 [0.048, 0.243] | 32 |
| B50465 | plain | 1 | 0.127 [0.018, 0.258] | 32 |
| B50465 | plain | 2 | 0.195 [0.082, 0.309] | 32 |
| B50465 | plain | 3 | 0.188 [0.028, 0.382] | 32 |
| B50465 | plain | 4 | 0.163 [-0.060, 0.384] | 32 |
| B50465 | plain | 5 | 0.206 [-0.005, 0.424] | 32 |
| B50465 | target_focused | 0 | 0.019 [-0.002, 0.041] | 32 |
| B50465 | target_focused | 1 | 0.025 [-0.008, 0.065] | 32 |
| B50465 | target_focused | 2 | 0.041 [-0.004, 0.101] | 32 |
| B50465 | target_focused | 3 | 0.090 [0.001, 0.198] | 32 |
| B50465 | target_focused | 4 | 0.156 [-0.010, 0.349] | 32 |
| B50465 | target_focused | 5 | 0.145 [-0.002, 0.318] | 32 |
| E50465 | plain | 0 | 0.140 [0.044, 0.249] | 32 |
| E50465 | plain | 1 | 0.156 [0.045, 0.280] | 32 |
| E50465 | plain | 2 | 0.230 [0.107, 0.358] | 32 |
| E50465 | plain | 3 | 0.238 [0.078, 0.436] | 32 |
| E50465 | plain | 4 | 0.327 [0.126, 0.549] | 32 |
| E50465 | plain | 5 | 0.344 [0.149, 0.551] | 32 |
| E50465 | target_focused | 0 | 0.014 [-0.009, 0.038] | 32 |
| E50465 | target_focused | 1 | 0.024 [-0.008, 0.064] | 32 |
| E50465 | target_focused | 2 | 0.046 [0.006, 0.100] | 32 |
| E50465 | target_focused | 3 | 0.100 [0.020, 0.193] | 32 |
| E50465 | target_focused | 4 | 0.206 [0.077, 0.355] | 32 |
| E50465 | target_focused | 5 | 0.172 [0.056, 0.308] | 32 |

## Evidence-first strategy validation

The instruction was moved before the intact original question/context; the question remains closest to the answer. All 32 controlled-reading questions (16 bilingual pairs) were run for every checkpoint, with no prompt truncation.

| Model | complete/scored | exact primary correct | no EOS | mean tokens | questions preferring own answer | both-own pairs | mean own-vs-foil margin | input tokens min–max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D44465 | 32/32 | 0/32 | 6 | 55.375 | 16/32 | 0/16 | 0.012 | 84–99 |
| B50465 | 32/32 | 0/32 | 4 | 44.562 | 17/32 | 1/16 | -0.075 | 84–99 |
| E50465 | 32/32 | 0/32 | 4 | 50.250 | 16/32 | 0/16 | -0.068 | 84–99 |

### Evidence-first language breakdown

| Model | language | questions | own-answer preference | both-own pairs | mean own-vs-foil margin |
|---|---|---:|---:|---:|---:|
| D44465 | en | 16 | 8/16 | 0/8 | 0.032 |
| D44465 | zh | 16 | 8/16 | 0/8 | -0.009 |
| B50465 | en | 16 | 8/16 | 0/8 | -0.072 |
| B50465 | zh | 16 | 9/16 | 1/8 | -0.077 |
| E50465 | en | 16 | 8/16 | 0/8 | -0.059 |
| E50465 | zh | 16 | 8/16 | 0/8 | -0.077 |

### First-generated-token attention on the 32 controlled-reading questions

Region masses are descriptive averages over questions and heads. The target-focused D/B region labels were recorded before a small boundary correction that removes the assistant marker from the hint bucket; generation prompts and scores are unchanged, but interpret cross-run hint-mass differences cautiously.

| Model | Prompt | layer | other prompt | passage | question | hint | generated history |
|---|---|---:|---:|---:|---:|---:|---:|
| D44465 | target_focused | 0 | 0.021 | 0.138 | 0.133 | 0.709 | 0.000 |
| D44465 | target_focused | 2 | 0.009 | 0.060 | 0.073 | 0.857 | 0.000 |
| D44465 | target_focused | 5 | 0.007 | 0.097 | 0.107 | 0.789 | 0.000 |
| D44465 | evidence_first | 0 | 0.124 | 0.255 | 0.314 | 0.307 | 0.000 |
| D44465 | evidence_first | 2 | 0.213 | 0.212 | 0.377 | 0.198 | 0.000 |
| D44465 | evidence_first | 5 | 0.454 | 0.126 | 0.182 | 0.238 | 0.000 |
| B50465 | target_focused | 0 | 0.021 | 0.136 | 0.131 | 0.712 | 0.000 |
| B50465 | target_focused | 2 | 0.010 | 0.063 | 0.073 | 0.855 | 0.000 |
| B50465 | target_focused | 5 | 0.005 | 0.088 | 0.108 | 0.799 | 0.000 |
| B50465 | evidence_first | 0 | 0.125 | 0.249 | 0.318 | 0.309 | 0.000 |
| B50465 | evidence_first | 2 | 0.163 | 0.192 | 0.428 | 0.218 | 0.000 |
| B50465 | evidence_first | 5 | 0.408 | 0.138 | 0.197 | 0.257 | 0.000 |
| E50465 | target_focused | 0 | 0.021 | 0.137 | 0.131 | 0.711 | 0.000 |
| E50465 | target_focused | 2 | 0.009 | 0.063 | 0.074 | 0.853 | 0.000 |
| E50465 | target_focused | 5 | 0.005 | 0.087 | 0.103 | 0.805 | 0.000 |
| E50465 | evidence_first | 0 | 0.128 | 0.247 | 0.317 | 0.308 | 0.000 |
| E50465 | evidence_first | 2 | 0.170 | 0.187 | 0.436 | 0.206 | 0.000 |
| E50465 | evidence_first | 5 | 0.406 | 0.141 | 0.197 | 0.256 | 0.000 |

## Interpretation and next decision

- All six full-suite conditions scored 128/128 and produced **0/128 primary-correct answers**. Every task category was at 0 primary correct; the natural-reading mean token F1 was close to zero, and strict numeric correctness was also zero.
- Target-focused instructions modestly improved reference-answer mean log-prob/token on natural math for all three checkpoints, but worsened it on natural/controlled reading and did not improve exact answer accuracy. This is a likelihood signal, not a solved-task gain.
- Controlled-pair own-answer preference was weak: at most 17/32 questions and 1/16 pairs (E50465 plain); target-focused had 15–16/32 questions and 0/16 fully correct pairs for every checkpoint. Length-normalized candidate scoring gave similar near-half question counts and no both-own target-focused pairs, so the conclusion is not solely a short-answer length bias.
- Evidence-first produced 0/32 exact answers at every checkpoint and 0/16 both-own pairs for D/E, 1/16 for B. Moving the instruction earlier therefore did not create an answer-selection or correctness gain on this fixed subset.
- Readout patching is a local intervention on one token position, with paired candidate log-prob margins. Layer effects are not a full circuit explanation; near-zero baseline gaps and synthetic bilingual pairs limit interpretation.
- Given the floor-level exact accuracy and weak target preference under all three prompt layouts, stop prompt-only tweaking here. The next useful direction is a training/data/template/answerability audit or a capability change, not a claim that attention alone caused the errors.

## Guardrails

- The controlled-pair metric compares reference-answer sequence log-probabilities; it is not a calibrated probability of understanding.
- The one manually verified Chinese answer-label correction (`pair-0-zh-0`) is applied through an explicit overlay; the frozen v37 suite remains unchanged.
- Attention-region mass and logit lens are descriptive probes, not proof of causal use. Bootstrap intervals resample pairs, not tokens, and are descriptive for this fixed set.
- Per-question JSONL retains decoded generations, token log-probabilities, entropy, selected top-k/logit-lens checkpoints, and scoring; compressed traces retain per-token layer RMS, attention-region mass, and Engram scalars.
- No sealed/final evaluation, Studio modification, model publication, training, weight update, prompt truncation, or question subsampling was performed.
