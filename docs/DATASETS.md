# Datasets and provenance policy

Every training, distillation, and evaluation dataset in the main pipeline must carry one of these licenses, all of which allow commercial use:

- `Apache-2.0`
- `MIT`
- `CC-BY-4.0`
- `CC-BY-SA-4.0`
- `ODC-By-1.0`
- `CC0-1.0`

Training and model-selection evaluation exclude non-commercial `NC` and `NC-SA` datasets.

Raw downloads, staged JSONL files, and audit reports go under `data/`, which is gitignored and never committed. Every staged source under `data/sources/` must have a `manifest.json`, and `scripts/verify_sources.py` checks it.

## 1. Evaluation suite

No pipeline stage uses evaluation splits for MLM warm-start, teacher-to-student distillation, or contrastive training.

| Track | Dataset and source | Scale and license | Role |
|---|---|---|---|
| Romanized Bengali retrieval | `Belebele bn` (`facebook/belebele`, `ben_Latn` queries against `ben_Beng` passages) and automated romanization of `MIRACL bn dev` queries (`miracl-bn-dev-synthetic-banglish-v2`) | `488` Belebele passages (`CC-BY-SA-4.0`) + `411` synthetic MIRACL queries over `297,265` passages (`Apache-2.0`) | Cross-script retrieval with held-out passages. `Belebele ben_Latn` is human transliteration assisted by IndicXlit, not organic Banglish; `miracl-bn-dev-synthetic-banglish-v2` is a diagnostic synthetic track (published README baseline scores used v1; remaining v2 orthography limits are frozen until a v3 retrain). |
| Cross-script bitext, in-domain | `Dakshina` `bn.romanized.rejoined.test` (`google-research-datasets/dakshina`) and the official BanglaTLit `test.csv` (`farhanishmam/BanglaTLit`) | `4,995` formal Wikipedia pairs (`CC-BY-SA-4.0`) + `2,500` natural social-media pairs (`MIT` repo; broken rows filtered out) | Measures cross-script alignment on formal encyclopedia text and informal social-media spelling. Dakshina `dev` and BanglaTLit `train` are in training while `test` splits stay held out; off-the-shelf baselines are zero-shot on these datasets. |
| Native Bangla and English retrieval | Native `MIRACL bn` `dev`, `Mr. TyDi bn test` (`castorini/mr-tydi`), `Belebele bn` (`ben_Beng`), `IndicQA bn` (`ai4bharat/IndicQA`, `250` passages), and strictly zero-shot held-out `wands-en` (`wayfair/WANDS`, `42,994` docs / `480` total queries; `96`-query eval fold, `95` scored with positives) | `Apache-2.0`, `CC-BY-SA-4.0`, `CC-BY-4.0`, `MIT` | Measures native Bengali and English retrieval quality and checks that cross-script training did not lower it. Training excludes all `42,994` `wands-en` docs and all `480` queries. |

## 2. Supervised training, reranker KD, and cross-script alignment

| Dataset | Source | Scale and license | Intended use |
|---|---|---|---|
| MIRACL `bn` `train` | `miracl/miracl` + `miracl/miracl-corpus` | `1,631` queries / `16,754` dense pos+neg qrels (`Apache-2.0`) | Primary Bengali query-passage supervision with hard negatives, plus Banglish query views in several styles for training only. When we train on `MIRACL train`, we report `MIRACL dev` as in-domain and `IndicQA` and `Belebele` as zero-shot out-of-domain evaluation. |
| Mr. TyDi `bn` + `en` `train` | `castorini/mr-tydi` | `2,592` `bn` contrastive rows + `3,503` `en` contrastive rows + `68,001` distill docs (`Apache-2.0`) | Human Wikipedia QA pairs for Bengali and English retrieval and anchor retention. |
| Amazon ESCI `en` (`esci-en`) | `amazon-science/esci-data` (US locale) | `1,213,325` staged products / `97,278` queries; `83,000` `v5-clean` rows (`40,000` contrastive + `30,000` product / `10,000` query distill + `3,000` anchors) + `54,494` graded `kd-r1` rows (`Apache-2.0`) | English product-search training. ESCI replaces WANDS in training. Deduplicated against all `42,994` WANDS docs and `480` WANDS queries (exact match in the released `v5-clean` artifact; exact + Jaccard >= 0.6 in `kd-r1` and in current `build_v5_dataset.py` code). |
| SWIM-IR monolingual `bn` | `nthakur/swim-ir-monolingual` (`bn` train) | `106,816` staged; `48,210` filtered `kd-r1` rows (`CC-BY-SA-4.0`) | Synthetic Bengali query-passage pool mined against leak-checked `miracl-bn-corpus` and soft-labeled by `BAAI/bge-reranker-v2-m3` (`Apache-2.0`). Google PaLM-2 generated the upstream queries. Verify commercial terms before an external weight release, or replace them with queries from a permissively licensed LLM. |
| Filtered TyDi QA `bn` `train` | `google-research-datasets/tydiqa` (`primary_task` train) | `10,757` staged; `238` strictly filtered net-new `kd-r1` rows (`Apache-2.0`) | Human Bengali passage-answer rows that pass held-out article-title filtering, `EvalDenyIndex` (both `title \| body` and raw body), and existing train-query deduplication. Raw TyDi QA train is never used directly (see rule 1 below). |
| Dakshina `bn` `dev` | `google-research-datasets/dakshina` | `4,991` human-romanized Wikipedia sentence pairs (`CC-BY-SA-4.0`) | Clean formal sentence alignment between Banglish and Bangla. `test` stays held out. |
| BanglaTLit `train` | `farhanishmam/BanglaTLit` | `38,762` natural social-media pairs between Banglish and Bangla (`MIT` repo) | Informal cross-script supervision (`27,866` cleaned rows in `v5-clean`). |
| BNLI, optional future source | `FarahHaque/BNLI-Dataset` | `23,067` (`CC-BY-4.0`) | Optional `(premise, entailment)` positives and `contradiction` hard negatives for reading-comprehension precision. Do not use `IndicXNLI` until you verify the upstream MNLI non-commercial terms. |

## 3. Unlabeled corpus for teacher-to-student distillation

Distillation trains the compact `bn-bpe-28k` student to match the `0.4 * intfloat/multilingual-e5-large + 0.6 * BAAI/bge-m3` teacher ensemble on Bangla, Banglish and code-mixed text, and English. The corpus is `data/prepared/hillclimb-v5-clean/distill_corpus.jsonl` with `236,500` rows plus `parallel_distill.jsonl` with `69,234` rows (synthetic parallel rows in the released `v5-clean` artifact were generated with the v1 romanizer; current `HEAD` uses v2). It draws on these sources:

- **Staged locally.** `banglatok-reuse/wikipedia-bn` (`129,785` docs, `CC-BY-SA-3.0`; excluded from permissive `v5-clean`), `openslr53-bn` (`218,703` transcripts, `CC-BY-SA-4.0`), `ecomreviews-bd` (`20,301` reviews across 292 product groups, `CC-BY-4.0`), `BanglaTLit-PT` (`202,908` docs, `MIT`), `BnSentMix` (`14,233` docs, `CC-BY-4.0`), `esci-en` (`40,000` sampled texts — `30,000` products + `10,000` queries — in `v5-clean` distill, `Apache-2.0`), and `mrtydi` (`55,000` `en` + `13,001` `bn` docs in `v5-clean`, `Apache-2.0`).
- **MIRACL `bn` corpus expansion (`miracl-bn-corpus`).** Current `scripts/build_distill_corpus.py` adds passages from `miracl-bn-corpus` (`297,265` Bengali Wikipedia passages, `Apache-2.0`; `119,564` in `v5-clean`) in seeded hash order. It skips every passage from an article judged in `MIRACL dev` or `Mr. TyDi bn test`, any passage matching the held-out deny index, duplicates, and passages outside `[40, 1500]` chars. Each row carries `article_id`. The released on-disk `v5-clean` artifact predates the `Mr. TyDi bn test` article filter, leaving 3 distill and 5 anchor `miracl-bn-corpus` hits (see Section 4).

## 4. Hard exclusions and anti-leakage rules

1. **Never train on raw/unfiltered `TyDi QA train`.** Its 80/20 split overlaps 100% of `MIRACL bn dev` queries (`411/411`). Any use of `TyDi QA train` (`scripts/fetch_tydiqa_bn.py`) must exclude all held-out article titles (`MIRACL dev` + `Mr. TyDi test`), check both `title | body` and raw passage body against `EvalDenyIndex`, and deduplicate against existing train queries.
2. **Never train on `FLORES+` or `FLORES-200`.** Their passages overlap 100% with `Belebele`.
3. **Never include NC or NC-SA datasets in training or in evaluation of permissive models.** Exclude `BanglishRev` (evaluation-only, NC-SA), `BanglaRQA` (`CC-BY-NC-SA-4.0`), `eyasir2047/NCTB-QA` (`CC-BY-NC-4.0`), `csebuetnlp/xnli_bn` (`CC-BY-NC-SA-4.0`), `MixSarc` (`CC-BY-NC-SA-4.0`), and `samanantar`, which is quarantined in `data/sources/research-only/`.
4. **Never use private `banglatok` data.** Do not access or copy the private speech transcripts of `banglatok` (`2,649` train plus held-out), its `2,330` synthetic Banglish rows derived from private data, or the combined `58k` and `28k` training JSONLs.
5. **Never use noisy or misnamed aggregators.** Exclude `BanglaDual`, which is 85% Wikipedia and overlaps BanglaTLit and Dakshina. Exclude `csebuetnlp/banglishbert`, which holds native Bengali and English, not romanized Banglish.
6. **Keep `wands-en` held out for zero-shot evaluation, and check the actual training files.** Preparation and sanitization load these held-out sets as exclusion lists: `MIRACL dev`, `Mr. TyDi test`, `IndicQA`, both `Belebele` query scripts, `Dakshina test`, `BanglaTLit test`, and the full `wands-en` catalog (`42,994` docs + `480` queries). `build_v4_dataset.py`, `build_v5_dataset.py`, `build_esci_graded.py`, and `sanitize_training_inputs.py` exclude every row whose query, positive, or text matches any `wands-en` document or query. For contrastive negatives matching `wands-en`: `build_v4_dataset.py`, `build_v5_dataset.py` parent filtering, `build_esci_graded.py` (skipping matching negatives and dropping the row only if fewer than 2 clean negatives remain), and `sanitize_training_inputs.py` strip or skip the matching negative and keep the row, whereas new ESCI contrastive rows in `build_v5_dataset.py` drop the whole row if any selected negative matches. `build_v4_dataset.py` and `build_v5_dataset.py` record `wands_fully_held_out: true` under `wands_eval_corpus_exclusion` in their manifests, while `sanitize_training_inputs.py` records `wands_exact_items`. `build_esci_graded.py` and current `build_v5_dataset.py` also exclude ESCI queries with token Jaccard >= 0.6 against WANDS queries (the released on-disk `v5-clean` artifact predates the Jaccard filter). `build_distill_corpus.py` output is an intermediate artifact: it applies only the shared deny index (which covers the WANDS eval fold), so it retains other `wands-en` rows until `build_v4_dataset.py` (or `sanitize_training_inputs.py`) removes them. Do not train on it directly. Exact matching ignores zero-width joiners and keeps Bengali combining marks.

After you add synthetic or separately assembled rows, run `scripts/sanitize_training_inputs.py` with `--distill`, `--parallel`, `--anchors`, and `--contrastive`. For a row derived from a known MIRACL Bengali Wikipedia article, supply its page ID as `article_id`. When `article_id` is absent, the sanitizer derives it from row IDs containing `miracl-bn-corpus:<article>#<n>`. The sanitizer rejects held-out article IDs and matches text against other staged passages from the same articles. The sanitizer cannot check article provenance for a rewrite that has no article ID and no detectable text overlap.

Use `--output-dir` to write filtered files and a checksum manifest without overwriting the inputs. Use `--check` to reject inputs that require filtering. Cleaning a split does not clean a checkpoint trained on the old split.

Running `scripts/sanitize_training_inputs.py --check` on the released on-disk `data/prepared/hillclimb-v5-clean/` currently flags 7 distill rows (`3` `miracl-bn-corpus`, `4` `mrtydi-bn-train-docs`), 58 parallel rows (`6` `dakshina-bn-dev`, `52` `miracl-bn-long-synth`), 5 anchor rows (`miracl-bn-corpus`), and 12 contrastive rows (`dakshina-bn-dev`) + 104 negatives. Of these, 10 `miracl-bn-long-synth` parallel rows and 1 `miracl-bn-corpus` anchor row have no text match and are caught only by the article ID in their row `id`. Every hit is an unjudged passage from an article judged in `mrtydi-bn-test`, with 0 `wands-en` matches; `mrtydi-bn-test` is not in the benchmark suite, so published README benchmark numbers and `wands-en` zero-shot claims are unaffected, and `v5-clean` should be rebuilt or sanitized before any new training run.

Select checkpoints on development data. Use a separate test split only after selection. Repeated scores on a test split that chose a checkpoint do not confirm that checkpoint independently.
