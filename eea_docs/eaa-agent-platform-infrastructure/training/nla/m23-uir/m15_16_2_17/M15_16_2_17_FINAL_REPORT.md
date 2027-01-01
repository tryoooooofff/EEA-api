# M15.16.2.17 — Final report

**Final mission status: PARTIALLY READY — MULTIPLE QUALITY GAPS**  
Repository preservation status: PARTIAL. No SFT, model training, quantization, conversion, or historical asset overwrite was performed. No PR was merged.

## Acceptance criteria — actual outcome

| Requirement | Result | Evidence / reason |
|---|---|---|
| ≥2,000 independently quality-reviewed bilingual natural instructions | **Not passed** | 52 agent-reviewed pilot records only; 40 agent-authored and 12 prior human-source GSM8K math questions; no independent human reviews. |
| Natural human data / provenance and licenses | **Partial** | 4,400 additional human-source Chinese/English context QA records acquired and mechanically reviewed but **all quarantined**; source attribution and human semantic/rights/safety review remain. No natural-conversation claims. |
| Full historical candidate audit | **Partial** | Per-row dispositions for prior 23,016, earlier 52/705 and 139,177 additional pool occurrences; most conservatively quarantined, not exhaustively semantically judged. |
| Independent 240+240 benchmark | **Not passed** | 32 open dev and 32 restricted candidate, vs 240 each. Different text sources, but public test-source exposure, same agent-built pipeline, no human reviewer, missing language/domain cells and shared math AST shapes mean **not an independent blind benchmark**. |
| Contamination checks | **Partial** | 21 accessible files / 274,359 question strings, exact and normalized character-5-gram near checks; no matching events for either candidate split. Cannot exclude unscanned contexts, paraphrases, all history or inaccessible pretraining shards. |
| Restrict/encrypt and preserve ciphertext | **Local check passed; remote evidence separate** | AES-256-GCM, separate local key, private manifest and authenticated decryption. See `CLEAN_RECOVERY_REPORT.md` and `remote_recovery_v17.json` for actual remote state. |
| Separate off-device key custody and second-device restore | **Not passed** | All three keys remain local-only. No connected secret manager, second device or independent custody was available. Clean same-machine download is not second-device proof. |
| Frozen tokenizer and mask/schema compatibility | **Passed for pilot only** | 52 records, existing tokenizer, prompt masking, response plus EOS loss and padding masking; 4,400 source-queue records remain outside training. |
| No training / sealed evaluation | **Passed** | CPU-only diagnostics ran on open dev; no new sealed inference or model selection. |

## Data outcome

The included pilot contains 20 Chinese-input and 32 English-input records, 2,214 tokenizer tokens (ZH 666, EN 1,548). Of these only 12 are genuinely human-authored source questions, all English GSM8K word problems; 40 are agent-authored. No translated or procedural material was silently counted. The new full-context queue has 2,200 traditional-Chinese DRCD and 2,200 English SQuAD records, 1,332,685 source context/question/answer tokens, **zero promoted**. Mechanical span checks cannot establish that a response answers the question; agent inspection found stale context, sensitive content and an unsupported question. `human_review_package.jsonl` contains 300 items awaiting actual human review.

Old synthetic data: 40 individual samples inherited as eligible for consideration, 56 rejected, 22,920 quarantined; none automatically joined the pilot. The 705 translations remain quarantined. Additional historical file occurrence dispositions are separately recorded; duplicate rows across files are not counted as new data. Details, attribution and caveats: `M15_16_2_17_DATA_QUALITY_REPORT.md`, source register, schemas and `LICENSING_AND_REUSE.md`.

## Benchmark and dev-only diagnostic

Open dev has 16 general + 16 math; restricted candidate has 16 ZH general + 16 EN math. The latter is unbalanced and uses public-source test questions; encrypted storage does not establish blind independence. On dev, original/adapted/A/B/F achieved math exact respectively 0/16, 0/16, 1/16, 0/16, 0/16. General exact-reference match was 0/16 for each, but all nonmatches are marked unresolved rather than automatically incorrect. The agent inspected all 80 general outputs; most were irrelevant or repetitive and a borderline partial response requires independent judgment. These tiny provisional results are not a reliable selection basis. Raw open-dev predictions and grouped results are supplied.

All 16 dev formulas and 59 source arithmetic annotations in 16 restricted math candidates were independently recomputed using SymPy; this does not validate the mapping from natural language to calculation. Whole-problem dependency graphs, numerical OOD and cross-language semantic paraphrases are not established. The dev typo-correction chronology after restricted-candidate creation is explicitly disclosed in the benchmark report. No restricted answers, labels or private hashes are published in this report.

## Security and recovery

The encrypted restricted copy and historical ciphertexts are separate from three local keys. The new private plaintext and its private SHA manifest are restricted locally; the corresponding archive contains its own authenticated private manifest. **No separately authorized key custodian or second-device restoration exists.** The actionable manual handoff is `SECURE_RECOVERY_HANDOFF.md`; never paste keys into chat, Git or logs. Remote ciphertext availability alone is not disaster recovery.

## Git and validation

Current fixed branch `arena/eb2fd297-eea`; starting commit `0d99191273121505130903398f69edb7b546dc23`. Separate directory was used because this session cannot create a different branch. Unrelated pre-existing changes were not included. Seven focused tests passed; loss-mask/schema, source-hash, candidate split and AEAD checks passed subject to the limitations above. The prior A/B/F checkpoint hashes and six historical data-pool hashes matched their recorded identities. Previous model recovery is documented in v15; no model was downloaded anew during this mission. Remote asset commit, sizes, SHA and fresh-download verification are recorded in the recovery report. No PR merge.

## Exactly one next action

**Resolve secure off-device key custody.** Have the authorized user complete the single separate-device key custody and recovery procedure in `SECURE_RECOVERY_HANDOFF.md`; independently reviewed data and a genuinely independent benchmark will still be required afterwards. Do not start SFT until all gates pass and a new training authorization is given.
