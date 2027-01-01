# M15.16.2.14B data provenance and overlap

## Partition classification

| Data | Classification |
|---|---|
| Recent CPU pilot dev, 128 sentences | Previously used repeatedly for LR/checkpoint selection |
| Recent CPU pilot held-out test, 128 sentences | Previously exposed in reported results |
| Earlier Kaggle validation windows | Previously used for selection and reported testing |
| This mission's authored language examples | Newly authored during this mission and exact/near checked against accessible prior CPU prose; original teacher/student pretraining overlap unknown |
| This mission's authored math questions | Newly authored and exactly verified, checked against accessible recent prose and 560 earlier repository math-training questions; Kaggle-generated and pretraining overlap unknown |

The language suite consists of 128 English and 128 Chinese texts, with four related examples per each of 32 bilingual authored scenarios. It covers short descriptive sentences, paragraphs, questions/answers, explanations, and mathematical language. The four examples per scenario are correlated, and Chinese/English scenarios are parallel: they are **not 256 independent topics**. Some surface templates repeat. All authored examples are private to this workspace in `sealed/language.jsonl`; they are not part of the previous CPU adaptation corpus. The suite was created before inspecting this mission's model outputs.

The mathematics suite contains 20 questions in each of four categories (basic arithmetic, larger numerical ranges, natural-language word problems, multi-step), balanced by English and Chinese (40 each). Answers are independently verified from an arithmetic expression by a restricted AST evaluator using exact `Fraction` arithmetic, and rows carry question, expected answer, category, family, range, provenance, verification and deduplication group. The small set uses repeated templates and is a retention diagnostic, not a representative or pretraining-uncontaminated benchmark. Questions, answers, construction source and raw predictions remain private in `sealed/`.

## Accessible-overlap checks

See `overlap_summary.json`: all 18,618 recent CPU corpus records were compared using NFKC, casefold and alphanumeric normalization. Exact matches and near matches with character 5-gram Jaccard >=0.8 were counted for the authored language and math prompts. The same check covers 560 historical questions from three accessible repository math training files, not inaccessible Kaggle-generated arithmetic examples. This high-threshold heuristic does not detect all paraphrases, shared templates, near-duplicate documents or operand pairs. No claim of full pretraining independence is possible.

Language next-token targets are also considered sealed: their texts and per-item losses are excluded from the public Git commit. Aggregate metrics contain no answer key. Private `sealed/` is ignored by Git and is present only in the user's workspace; no claim is made that it has been backed up to a private external store.

## Internal dependence and arithmetic verification

All math answers also passed a separate question-derived checker (`verify_math.py`): it extracts numeric literals from each question and applies family-specific arithmetic without reading the stored verification expression; 80/80 agreed with the stored exact `Fraction` answer. Both the generator and checker were written in this mission, so this does not replace an independent human review of semantic correctness.

The paragraph examples share a recurring final sentence and the mathematical-language examples share a recurring inventory template. This introduces within-category dependence beyond the 32 scenario clusters and limits confidence-interval generalization. English and Chinese paragraphs both worsened on this particular set; repeated text means those changes must be checked on genuinely diverse prose, not treated as a population-level result.

## Secondary natural-text diagnostic (post hoc)

After observing the primary authored-suite results, an additional pre-specified selection procedure was applied to public-source test splits, without selecting examples based on model predictions:

- English: Universal Dependencies English-EWT test, commit `491be069d36e378f67c29f183699eea88308ea42`, CC BY-SA 4.0; <https://github.com/UniversalDependencies/UD_English-EWT>. The 128 selected sentences come from 128 distinct identified documents.
- Chinese: Universal Dependencies Chinese-GSD test, commit `d01c0c04c7de341c85212f30c184d9b16a516ccc`, CC BY-SA 4.0; <https://github.com/UniversalDependencies/UD_Chinese-GSD>. The selected 128 are primarily traditional Chinese. Source document grouping was unavailable, so they cannot be assumed to represent 128 independent documents.

Both sets were restricted to 5–63 tokenizer tokens and filtered against **all** 18,618 recent CPU prose records for exact normalized and 5-gram Jaccard >= 0.8 similarity. English: 35 exact and 2 near candidates removed. Chinese: no exact or near candidates detected. Traditional/simplified variants and paraphrases can evade this filter. EWT is the same treebank family as some recent adaptation training data, and GSD is related to GSDSimp. No original pretraining overlap determination is possible; these are **external-source exploratory diagnostics, not guaranteed unseen or independent teacher-pretraining data**. Source IDs, raw text and per-item outputs are stored only under ignored `sealed/`. Aggregate metrics and attribution are public.

The accessible Kaggle arithmetic SFT generator scripts for stages 2–5 use operands broadly within 1–99, but their actual blocked lists and sampled training outputs are not available locally. In this mission's math suite, the first two numeric values of 20/20 basic, 20/20 word and 20/20 multi-step questions lie in 1–99; 0/20 large-range questions do. These are possible **range** overlaps, not evidence that the exact pairs or questions occurred in training. The large-range label means out of those particular scripts' typical training range, not out of the original foundation model's unknown pretraining distribution. The 95M arithmetic SFT experiment is a separate model branch and is not an ancestor of the present language Student.
