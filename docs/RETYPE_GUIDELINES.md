# Natural Banglish Query Retyping Guidelines

These guidelines govern the Tier 1 evaluation benchmark: native Bengali speakers re-typing held-out `MIRACL bn dev` (`411` queries) and `Mr. TyDi bn test` (`111` queries; used because `MIRACL test-a` qrels are withheld upstream on EvalAI) from Bengali script into natural, everyday Banglish (Romanized Bengali / code-mixed search queries).

## 1. Strict Rules (Do Not Violate)

1. **No automated tools or LLMs:** Do **not** use Avro Phonetic, Google Input Tools, IndicXlit, Ridmik, Google Translate, or any LLM to convert the Bengali text. Every `banglish_query` must be typed manually from scratch by a human speaker.
2. **Preserve exact search intent:** Keep the exact question, entity, date, number, negation (`na`, `noy`, `charai`), and constraint of the original `bn_query`. Do not broaden, narrow, or answer the query.
3. **Type naturally as in a real search box:** Write how you would naturally type that search to a friend or search engine on a phone or laptop. Natural spelling variation (`kobe`/`kbe`, `bhalo`/`valo`, `shuru`/`suru`, `ache`/`ase`, `hoyeche`/`hoise`) and natural English terms already common in Bengali search (e.g., `university`, `capital`, `president`, `award`, `release date`) are welcome when they feel natural—avoid forcing unnatural literal transliterations of common English loanwords, and avoid rewriting the entire query into pure English.
4. **Mix speaker backgrounds:** Split work across both Bangladeshi and West Bengal native speakers so spelling conventions are not mono-stylistic.
5. **Multi-annotator robustness subset:** Every row in `mrtydi-test` (`111` queries) should be typed independently by at least **two** annotators (using separate `annotator_id` values) so we can measure sensitivity to spelling variation without pooling annotator views together.

## 2. TSV Packet Schema

`scripts/export_miracl_retype_sheet.py` generates `data/annotation/miracl-bn-retype-packet.tsv` (`522` rows + header) with these tab-separated columns:

| Column | Description |
|---|---|
| `split` | Source split (`miracl-dev` or `mrtydi-test`). |
| `query_id` | Stable query ID (e.g., `miracl-bn-dev-123` or `mrtydi-bn-test-45`). Do not edit. |
| `bn_query` | Original normalized Bengali query. Do not edit. |
| `banglish_query` | Human-typed Banglish / code-mixed query (blank in the exported packet). |
| `annotator_id` | Anonymized speaker tag (e.g., `spk_bd_01`, `spk_wb_02`; no real names/emails). |
| `region` | Speaker dialect/region tag (`bd` or `wb`). |
| `notes` | Optional note (e.g., ambiguous entity, unreadable source query, or `skip` if broken). |

## 3. Examples

| Original `bn_query` | Good natural `banglish_query` | Why it works |
|---|---|---|
| `ঢাকা বিশ্ববিদ্যালয় কবে প্রতিষ্ঠিত হয়?` | `dhaka university kobe protisthito hoy` (or `dhaka university kobe establish hoyeche`) | Natural search phrasing, preserves entity + temporal intent. |
| `রবীন্দ্রনাথ ঠাকুর কোন উপন্যাসের জন্য নোবেল পুরস্কার পাননি?` | `rabindranath thakur kon uponnash er jonno nobel prize pan ni` | Preserves critical negation (`pan ni`) and exact question type. |
| `সুন্দরবন কোন দুটি দেশে অবস্থিত?` | `sundarban kon duita deshe obosthito` | Natural colloquial Banglish spelling while preserving count (`duita`). |
