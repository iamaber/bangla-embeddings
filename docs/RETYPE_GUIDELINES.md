# Natural Banglish query retyping guidelines

These guidelines govern the Tier 1 evaluation benchmark. Native Bengali speakers retype held-out queries from Bengali script into natural, everyday Banglish, meaning romanized Bengali or code-mixed search queries. The queries come from `MIRACL bn dev` (`411` queries) and `Mr. TyDi bn test` (`111` queries). We use `Mr. TyDi bn test` because the `MIRACL test-a` qrels are withheld upstream on EvalAI.

## 1. Strict rules

1. **No automated tools or LLMs.** Do not use Avro Phonetic, Google Input Tools, IndicXlit, Ridmik, Google Translate, or any LLM to convert the Bengali text. A human speaker types every `banglish_query` manually from scratch.
2. **Keep the exact search intent.** Keep the exact question, entity, date, number, negation (`na`, `noy`, `charai`), and constraint of the original `bn_query`. Do not broaden, narrow, or answer the query.
3. **Type as you would in a real search box.** Write the search the way you would type it to a friend or a search engine on a phone or laptop. Natural spelling variation is fine, for example `kobe`/`kbe`, `bhalo`/`valo`, `shuru`/`suru`, `ache`/`ase`, `hoyeche`/`hoise`. English terms that are already common in Bengali search are also fine, for example `university`, `capital`, `president`, `award`, `release date`. Do not force literal transliterations of common English loanwords. Do not rewrite the whole query in English.
4. **Mix speaker backgrounds.** Split the work between native speakers from Bangladesh and West Bengal, so the data covers both spelling conventions.
5. **Multi-annotator robustness subset.** At least two annotators type every row in `mrtydi-test` (`111` queries) independently, each with a separate `annotator_id`. This lets us measure sensitivity to spelling variation without pooling annotator views.

## 2. TSV packet schema

`scripts/export_miracl_retype_sheet.py` generates `data/annotation/miracl-bn-retype-packet.tsv` (`522` rows plus a header) with these tab-separated columns:

| Column | Description |
|---|---|
| `split` | Source split, `miracl-dev` or `mrtydi-test`. |
| `query_id` | Stable query ID, for example `miracl-bn-dev-123` or `mrtydi-bn-test-45`. Do not edit. |
| `bn_query` | Original normalized Bengali query. Do not edit. |
| `banglish_query` | Human-typed Banglish or code-mixed query. Blank in the exported packet. |
| `annotator_id` | Anonymized speaker tag, for example `spk_bd_01` or `spk_wb_02`. No real names or emails. |
| `region` | Speaker region tag, `bd` or `wb`. |
| `notes` | Optional note, for example an ambiguous entity, an unreadable source query, or `skip` if the row is broken. |

## 3. Examples

| Original `bn_query` | Good natural `banglish_query` | Why it works |
|---|---|---|
| `ঢাকা বিশ্ববিদ্যালয় কবে প্রতিষ্ঠিত হয়?` | `dhaka university kobe protisthito hoy` or `dhaka university kobe establish hoyeche` | Uses natural search phrasing and keeps the entity and the time intent. |
| `রবীন্দ্রনাথ ঠাকুর কোন উপন্যাসের জন্য নোবেল পুরস্কার পাননি?` | `rabindranath thakur kon uponnash er jonno nobel prize pan ni` | Keeps the negation `pan ni` and the exact question type. |
| `সুন্দরবন কোন দুটি দেশে অবস্থিত?` | `sundarban kon duita deshe obosthito` | Uses colloquial Banglish spelling and keeps the count `duita`. |
