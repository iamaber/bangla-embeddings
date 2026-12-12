# Datasets and Provenance Policy

This project trains and evaluates retrieval models under a **strictly commercially permissive** dataset policy. Every training, distillation, and evaluation dataset included in the main pipeline must carry a permissive or share-alike open license (`Apache-2.0`, `MIT`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `ODC-By-1.0`, or `CC0-1.0`). Non-commercial (`NC` / `NC-SA`) datasets are excluded from both training and model-selection evaluation.

All raw downloads, staged JSONL files, annotation sheets, and audit reports live under `data/`, which is gitignored and never committed. Every staged source under `data/sources/` must have a `manifest.json` verified by `scripts/verify_sources.py` (and `data/verify_sources.py`).

## 1. Three-Tier Evaluation Suite

Evaluation splits are **never** used for MLM warm-start, teacher→student distillation, or contrastive training.

| Tier | Dataset & Source | Scale & License | Role |
|---|---|---|---|
| **Tier 1 (Hero): Natural Banglish→Bangla IR** | Human-retyped `MIRACL bn dev` + `Mr. TyDi bn test` over their Bengali Wikipedia corpora | `411` MIRACL `dev` + `111` Mr. TyDi `test` = `522` queries; `297,265` / `304,059` passages (`Apache-2.0`) | Primary benchmark for real-world Banglish queries retrieving Bengali passages using independent human qrels (`MIRACL test-a` qrels are withheld upstream on EvalAI). See [RETYPE_GUIDELINES.md](RETYPE_GUIDELINES.md). |
| **Tier 1b: Synthetic Control Track** | Automated romanization of `MIRACL bn dev` queries | `411` queries (`Apache-2.0`) | Diagnostic column only—kept strictly separate from Tier 1 to measure the synthetic-vs-natural Banglish gap. |
| **Tier 2: Human Cross-Script Bitext Retrieval** | `Dakshina` `bn.romanized.rejoined.test` (`google-research-datasets/dakshina`) + `BanglaTLit` official `test.csv` (`farhanishmam/BanglaTLit`) | `5,000` formal Wikipedia pairs (`CC-BY-SA-4.0`) + `~2,429` natural social pairs (`MIT` repo; filtered for broken rows) | Measures cross-script alignment across formal encyclopedic text and informal social-media orthography. |
| **Tier 3: Native Bangla & English Retention** | `MIRACL bn` native (`dev`), `Mr. TyDi bn test` (`castorini/mr-tydi`), `Belebele bn` (`facebook/belebele`: `ben_Beng` + `ben_Latn→ben_Beng`), `IndicQA bn` (`ai4bharat/IndicQA`), and held-out `wands-en` (`wayfair/WANDS`) | `Apache-2.0`, `CC-BY-SA-4.0`, `CC-BY-4.0`, `MIT` | Guards against catastrophic forgetting in native Bengali and English retrieval. **Note:** `Belebele ben_Latn` is explicitly tagged as IndicXlit-assisted human transliteration, not organic Banglish. |

## 2. Supervised Training & Cross-Script Alignment

| Dataset | Source | Scale & License | Intended Use |
|---|---|---|---|
| **MIRACL `bn` `train`** | `miracl/miracl` + `miracl/miracl-corpus` | `1,631` queries / `16,754` dense pos+neg qrels (`Apache-2.0`) | Primary Bengali query–passage supervision with hard negatives, plus training-only multi-style Banglish query views. *(When trained on `MIRACL train`, `MIRACL dev` is reported as in-domain while `IndicQA` and `Belebele` serve as zero-shot OOD eval.)* |
| **Dakshina `bn` `dev`** | `google-research-datasets/dakshina` | `5,000` human-romanized Wikipedia sentence pairs (`CC-BY-SA-4.0`) | Clean formal Banglish↔Bangla sentence alignment (`test` remains strictly held out). |
| **BanglaTLit `train`** | `farhanishmam/BanglaTLit` | `~38.7k` natural social Banglish↔Bangla pairs (`MIT` repo) | Informal cross-script supervision **only after** teacher-scoring / Margin-MSE noise filtering (raw pairs contain broken positives and false negatives). |
| **BNLI + IndicXNLI** | `FarahHaque/BNLI-Dataset` + `Divyanshu/indicxnli` | `23,067` (`CC-BY-4.0`) + `392,702` (`CC0-1.0`; verify upstream MNLI terms) | `(premise, entailment)` positives and `contradiction` hard negatives to harden negation and outcome-contrast sensitivity. |
| **BPCC (`ben_Beng`) + `tatoeba-bn-en` + `wands-en` train** | `ai4bharat/BPCC`, staged `banglatok-reuse/tatoeba-bn-en`, staged `wands-en` | Multi-million `en↔bn` (`CC0-1.0` / `CC-BY-4.0`), `5,928` (`CC-BY-2.0-FR`), `wands-en` train split (`MIT`) | English↔Bangla grounding and English product-search retention. |

## 3. Unlabeled Corpus for Teacher→Student Distillation

Used to distill the fine-tuned teacher into the compact `bn-bpe-28k` student across Bangla, Banglish/code-mixed, and English:

- **Already staged locally:** `banglatok-reuse/wikipedia-bn` (`129,785` docs, `CC-BY-SA-3.0`), `openslr53-bn` (`218,703` transcripts, `CC-BY-SA-4.0`), `ecomreviews-bd` (`20,301` reviews across 292 product groups, `CC-BY-4.0`).
- **Additional permissive Banglish & code-mixed pools:** `BanglaTLit-PT.txt` (`~245.7k` natural Banglish comments, deduped against `val`/`test`), `HuggingFaceFW/fineweb-2` (`ben_Latn`, `10,600` web documents, `ODC-By-1.0`), `Nishita2000/BnSentMix` (`~20k` natural code-mixed comments, `MIT`/`CC-BY-4.0`), `LanguageTechnologyLab/TB-OLID` (`5,000` natural Banglish comments, `CC-BY-4.0`).
- **MIRACL `bn` corpus expansion (`miracl-bn-corpus` label):** `scripts/build_distill_corpus.py` adds N passages from the staged `miracl-bn-corpus` (`297,265` Bengali Wikipedia passages, `Apache-2.0`) to an existing prepared `distill_corpus.jsonl` in seeded hash order. It skips every passage from a `MIRACL dev` judged article, any passage the held-out deny index matches, text already in the four training files, and passages shorter than 40 or longer than 1,500 characters. Each row carries `article_id`. The new manifest records exclusion counts by reason.

## 4. Hard Exclusions & Anti-Leakage Rules

1. **Never train on raw `TyDi QA train`:** Its 80/20 split directly produced `Mr. TyDi train` and `Mr. TyDi dev`, which became `MIRACL train` and `MIRACL dev`. Training on `TyDi QA train` leaks directly into `MIRACL dev`.
2. **Never train on `FLORES+` / `FLORES-200`:** Its passages have 100% overlap with `Belebele`.
3. **Never include NC / NC-SA datasets in training or permissive model evaluation:** Exclude `BanglishRev` (eval-only/NC-SA), `BanglaRQA` (`CC-BY-NC-SA-4.0`), `eyasir2047/NCTB-QA` (`CC-BY-NC-4.0`), `csebuetnlp/xnli_bn` (`CC-BY-NC-SA-4.0`), `MixSarc` (`CC-BY-NC-SA-4.0`), and `samanantar` (quarantined in `data/sources/research-only/`).
4. **Never touch `banglatok` private data:** Do not access or copy `banglatok`'s private speech transcripts (`2,649` train + held-out), its `2,330` private-derived synthetic Banglish rows, or the combined `58k`/`28k` training JSONLs.
5. **Never use noisy/misnamed aggregators:** Exclude `BanglaDual` (85% Wikipedia + overlaps BanglaTLit/Dakshina) and `csebuetnlp/banglishbert` (native Bengali + English, not Romanized Banglish).
6. **Check the actual training files.** Preparation and sanitization require MIRACL dev, Mr. TyDi test, IndicQA, both Belebele query scripts, Dakshina test, BanglaTLit test, and held-out WANDS queries. They reject exact and near-duplicate overlap. Exact matching ignores zero-width joiners without dropping Bengali combining marks. WANDS products relevant only to held-out queries are excluded. Products with positive training judgments can remain in the shared corpus.

After adding synthetic or separately assembled rows, run `scripts/sanitize_training_inputs.py` with `--distill`, `--parallel`, `--anchors`, and `--contrastive`. For a row derived from a known MIRACL Bengali Wikipedia article, supply its page ID as `article_id`. The sanitizer rejects held-out article IDs and matches text against other staged passages from the same articles. A rewrite with no article ID and no detectable text overlap cannot be checked for article provenance.

Use `--output-dir` to write filtered files and a checksum manifest without overwriting the inputs. Use `--check` to reject inputs that require filtering. A cleaned split does not make a checkpoint trained on the old split clean.

Select checkpoints on development data. Use a separate test split only after selection. Repeated scores on a test split used to choose a checkpoint are not independent confirmation.
