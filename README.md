# Bangla Embeddings

Retrieval models for Bangla, Banglish, English, and code-mixed text. The first target is Banglish-to-Bangla retrieval: given a query written in Latin script, find the relevant Bengali-script text.

## First experiment

1. Measure multilingual-E5 with its original tokenizer on a held-out retrieval set.
2. Fine-tune it on labeled query–passage pairs, then compare a compact student using the v3 `bn-bpe-28k` tokenizer from [banglatok](https://github.com/iamaber/banglatok). Pin the tokenizer artifact by checksum before training.
3. Report Recall@10 by query language and script, alongside model size and retrieval latency. Keep synthetic romanization results separate from independently judged natural Banglish queries.

## Data

[MIRACL Bengali](https://huggingface.co/datasets/miracl/miracl/tree/main/miracl-v1.0-bn) provides general retrieval supervision. [BanglaTLit](https://github.com/farhanishmam/BanglaTLit) provides auxiliary transliteration pairs, not retrieval judgments. For product search, use a permission-cleared catalog and label real Bangla and Banglish queries against it.

Keep corpora, evaluation rows, datasets from the sibling `banglatok` checkout, and training outputs out of Git. Before using a source, record its version, license, provenance, and split in the experiment manifest. Do not reuse held-out queries, labels, or their romanized variants for training.
