"""Compare eval-path and training-path embeddings on a small MIRACL-bn dev slice.

For each teacher, encodes ~200 dev queries (with positives) and their judged passages
plus random corpus passages two ways: the frozen eval path (``load_encoder``) and the
training path (``load_hf`` + ``encode_texts`` under bf16 autocast, training prefixes).
Reports nDCG@10 / recall@10 / recall@100 for each and the per-text cosine between them
split by token length. Student checkpoints get the frozen-protocol score, passage
anisotropy, and (with a teacher head) the cosine to the teacher by length.

    modal run scripts/modal_run.py::run --gpu l4 --cmd 'python -m scripts.diagnose_teacher_space'
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.eval_retrieval import load_dataset, load_encoder  # noqa: E402
from scripts.metrics import evaluate_rankings  # noqa: E402
from scripts.train_teacher import encode_texts, load_hf  # noqa: E402

BGE = ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")
E5 = ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a")
BUCKETS = ((0, 64), (64, 128), (128, 256), (256, 512), (512, 10**9))
E5_PREFIX = ("query: ", "passage: ")
NO_PREFIX = ("", "")


def sample_slice(n_queries: int, n_random: int, seed: int):
    data = load_dataset("miracl-bn-dev")
    rng = random.Random(seed)
    with_pos = sorted(q for q, g in data.qrels.items() if any(v > 0 for v in g.values()))
    qids = sorted(rng.sample(with_pos, min(n_queries, len(with_pos))))
    judged = {d for q in qids for d in data.qrels[q]}
    others = sorted(set(data.documents) - judged)
    doc_ids = sorted(judged | set(rng.sample(others, n_random)))
    return (
        [data.queries[q] for q in qids],
        qids,
        [data.documents[d] for d in doc_ids],
        doc_ids,
        {q: data.qrels[q] for q in qids},
    )


def batched_sorted(texts, embed, batch_size):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
    out = None
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        vecs = embed([texts[i] for i in idx])
        if out is None:
            out = np.empty((len(texts), vecs.shape[1]), dtype=np.float32)
        out[idx] = vecs
    return out


def eval_path(model, pooling, prefixes, texts):
    embed, _ = load_encoder(model, device="cuda", dtype="bf16", max_length=512, pooling=pooling)
    return [
        batched_sorted([p + t for t in ts], embed, 64)
        for p, ts in zip(prefixes, texts, strict=True)
    ]


def train_path(model, revision, variants, texts):
    """``variants``: name -> (pooling, prefixes, max_length); returns name -> [q, d]."""
    import torch

    net, tok, _ = load_hf(model, revision, device="cuda")
    net.eval()

    def embed_fn(pooling, max_length):
        def embed(batch):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = encode_texts(
                    net, tok, batch, device="cuda", max_length=max_length, pooling=pooling
                )
            return out.float().cpu().numpy()

        return embed

    result = {
        name: [
            batched_sorted([p + t for t in ts], embed_fn(pooling, length), 64)
            for p, ts in zip(prefixes, texts, strict=True)
        ]
        for name, (pooling, prefixes, length) in variants.items()
    }
    net.to("cpu")
    torch.cuda.empty_cache()
    return result, tok


def retrieval(q, d, qids, doc_ids, qrels):
    scores = q @ d.T
    top = np.argsort(-scores, axis=1)[:, :100]
    r10 = evaluate_rankings(
        {qid: [doc_ids[i] for i in row[:10]] for qid, row in zip(qids, top, strict=True)}, qrels
    )
    r100 = evaluate_rankings(
        {qid: [doc_ids[i] for i in row] for qid, row in zip(qids, top, strict=True)}, qrels, k=100
    )
    pos = [
        max(scores[i, doc_ids.index(did)] for did, g in qrels[qid].items() if g > 0)
        for i, qid in enumerate(qids)
    ]
    return {
        "ndcg@10": round(r10["ndcg@10"], 4),
        "recall@10": round(r10["recall@10"], 4),
        "recall@100": round(r100["recall@100"], 4),
        "q_pos_cos": round(float(np.mean(pos)), 4),
        "q_doc_cos": round(float(scores.mean()), 4),
    }


def anisotropy(d, limit=2000):
    x = d[:limit]
    sims = x @ x.T
    n = len(x)
    return round(float((sims.sum() - np.trace(sims)) / (n * (n - 1))), 4)


def by_length(a, b, lengths):
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    out = {}
    for lo, hi in BUCKETS:
        mask = (lengths >= lo) & (lengths < hi)
        if mask.any():
            out[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {
                "n": int(mask.sum()),
                "mean_cos": round(float(cos[mask].mean()), 4),
                "min_cos": round(float(cos[mask].min()), 4),
            }
    return out


def token_lengths(tok, texts):
    return np.array([len(ids) for ids in tok(texts, add_special_tokens=True)["input_ids"]])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--random-docs", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--students",
        nargs="*",
        default=["checkpoints/a-data-s2", "checkpoints/f-bge-head-s2", "checkpoints/d-bge-rel-s2"],
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/diagnostics/teacher-space.json")
    )
    args = parser.parse_args(argv)
    queries, qids, docs, doc_ids, qrels = sample_slice(args.queries, args.random_docs, args.seed)
    texts = (queries, docs)
    print(f"slice: {len(queries)} queries, {len(docs)} passages", flush=True)
    report = {"slice": {"queries": len(queries), "passages": len(docs), "seed": args.seed}}

    def score(name, q, d):
        row = retrieval(q, d, qids, doc_ids, qrels) | {"anisotropy": anisotropy(d)}
        report.setdefault("retrieval", {})[name] = row
        print(name, row, flush=True)

    teachers = {
        "bge-m3": (BGE, "cls", NO_PREFIX),
        "e5-base": (E5, "mean", E5_PREFIX),
    }
    teacher_train = {}
    for name, ((model, revision), pooling, eval_prefixes) in teachers.items():
        ref = eval_path(model, pooling, eval_prefixes, texts)
        score(f"{name} eval-path", *ref)
        variants = {
            "train-path (prefix, 256)": (pooling, E5_PREFIX, 256),
            "train-path (prefix, 512)": (pooling, E5_PREFIX, 512),
            "train-path (no prefix, 256)": (pooling, NO_PREFIX, 256),
            "train-path (no prefix, 512)": (pooling, NO_PREFIX, 512),
        }
        embs, tok = train_path(model, revision, variants, texts)
        teacher_train[name] = embs["train-path (prefix, 256)"]
        q_len, d_len = token_lengths(tok, queries), token_lengths(tok, docs)
        report.setdefault("passage_token_lengths", {})[name] = {
            "p50": int(np.median(d_len)),
            "p90": int(np.percentile(d_len, 90)),
            "max": int(d_len.max()),
        }
        for variant, (q, d) in embs.items():
            score(f"{name} {variant}", q, d)
            report.setdefault("eval_vs_train_cos", {})[f"{name} {variant}"] = {
                "queries": by_length(ref[0], q, q_len),
                "passages": by_length(ref[1], d, d_len),
            }
        teacher_train[name + "-lengths"] = d_len

    # Weighted e5 + bge-m3 targets: cosine = (1 - w) * cos_e5 + w * cos_bge.
    ensembles = {}
    for weight in (0.25, 0.5, 0.75):
        parts = [
            np.concatenate(
                (
                    np.sqrt(1 - weight) * teacher_train["e5-base"][i],
                    np.sqrt(weight) * teacher_train["bge-m3"][i],
                ),
                axis=1,
            )
            for i in (0, 1)
        ]
        ensembles[weight] = [p / np.linalg.norm(p, axis=1, keepdims=True) for p in parts]
        score(f"e5-base+bge-m3 (bge weight {weight})", *ensembles[weight])

    for path in args.students:
        if not Path(path).is_dir():
            print(f"skip missing {path}", flush=True)
            continue
        name = Path(path).name
        score(f"{name} eval-path", *eval_path(path, "mean", E5_PREFIX, texts))
        train, _ = train_path(path, None, {"t": ("mean", E5_PREFIX, 256)}, texts)
        q, d = train["t"]
        score(f"{name} train-path (prefix, 256)", q, d)
        # Best orthogonal fit of this student to each ensemble target (fit on the slice).
        import torch

        from scripts.distill_student import aligned_projection

        for weight, (_, ens_d) in ensembles.items():
            proj, _ = aligned_projection(torch.from_numpy(ens_d), torch.from_numpy(d))
            fitted = ens_d @ proj.numpy()
            report.setdefault("student_vs_ensemble_cos", {})[f"{name} bge weight {weight}"] = round(
                float(np.mean(np.sum(fitted * d, axis=1) / np.linalg.norm(fitted, axis=1))), 4
            )
        head_file = Path(path) / "teacher_head.safetensors"
        if head_file.is_file():
            from safetensors.numpy import load_file

            weight = load_file(head_file)["weight"]
            hq, hd = q @ weight.T, d @ weight.T
            hq /= np.linalg.norm(hq, axis=1, keepdims=True)
            hd /= np.linalg.norm(hd, axis=1, keepdims=True)
            score(f"{name} head-space", hq, hd)
            target, lengths = teacher_train["bge-m3"], teacher_train["bge-m3-lengths"]
            report.setdefault("student_vs_teacher_cos", {})[f"{name} head vs bge-m3"] = by_length(
                hd, target[1], lengths
            )
        elif (Path(path) / "teacher_projection.safetensors").is_file():
            from safetensors.numpy import load_file

            weight = load_file(Path(path) / "teacher_projection.safetensors")["projection"]
            (tq, td), lengths = teacher_train["bge-m3"], teacher_train["bge-m3-lengths"]
            pq, pd = tq @ weight, td @ weight
            pq /= np.linalg.norm(pq, axis=1, keepdims=True)
            pd /= np.linalg.norm(pd, axis=1, keepdims=True)
            score(f"bge-m3 projected by {name}", pq, pd)
            report.setdefault("student_vs_teacher_cos", {})[f"{name} vs projected bge-m3"] = (
                by_length(d, pd, lengths)
            )
        else:
            target, lengths = teacher_train["e5-base"], teacher_train["e5-base-lengths"]
            report.setdefault("student_vs_teacher_cos", {})[f"{name} vs e5-base"] = by_length(
                d, target[1], lengths
            )
        # Relational agreement: correlation of passage-passage similarity with the teacher's.
        for teacher in ("bge-m3", "e5-base"):
            t = teacher_train[teacher][1][:1500]
            s = d[:1500]
            corr = np.corrcoef(
                (s @ s.T)[np.triu_indices(len(s), 1)], (t @ t.T)[np.triu_indices(len(t), 1)]
            )[0, 1]
            report.setdefault("relational_corr", {})[f"{name} vs {teacher}"] = round(float(corr), 4)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
