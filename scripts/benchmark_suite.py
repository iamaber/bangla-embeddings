"""Run the frozen retrieval benchmark suite with one encoder, or compare suite reports."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from banglatok_embed.hybrid import (  # noqa: E402
    BM25Index,
    corpus_has_bengali_script,
    is_cross_script_banglish,
)
from scripts.common import write_manifest  # noqa: E402
from scripts.eval_retrieval import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_PASSAGE_PREFIX,
    DEFAULT_QUERY_PREFIX,
    POOLING_CHOICES,
    add_encoder_arguments,
    add_hybrid_arguments,
    encode_documents,
    evaluate_dataset,
    load_dataset,
    load_encoder,
    resolve_model_selection,
)

OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmarks"
CANDIDATE_MODE = "full"

SummaryKey = Literal["banglish_human_mean_ndcg10", "bangla_native_mean_ndcg10", "wands_en_ndcg10"]
BANGLISH_HUMAN: SummaryKey = "banglish_human_mean_ndcg10"
BANGLA_NATIVE: SummaryKey = "bangla_native_mean_ndcg10"
WANDS_EN: SummaryKey = "wands_en_ndcg10"
SUMMARY_KEYS = (BANGLISH_HUMAN, BANGLA_NATIVE, WANDS_EN)
METRICS = (("ndcg@10", "nDCG@10"), ("recall@10", "Recall@10"), ("mrr@10", "MRR@10"))
COUNTERS = ("num_benchmarks", "errors", "work_items")


@dataclass(frozen=True)
class BenchmarkSpec:
    key: str
    source: str
    query_file: str | Path | None = None
    aggregate: SummaryKey | None = None
    synthetic: bool = False


FAST_SPECS = (
    BenchmarkSpec("banglatlit-bn-test", "banglatlit-bn-test", aggregate=BANGLISH_HUMAN),
    BenchmarkSpec("dakshina-bn-test", "dakshina-bn-test", aggregate=BANGLISH_HUMAN),
    BenchmarkSpec("belebele-bn", "belebele-bn", "queries.jsonl", aggregate=BANGLA_NATIVE),
    BenchmarkSpec("belebele-bn-latn", "belebele-bn", "queries_latn.jsonl"),
    BenchmarkSpec("indicqa-bn-eval", "indicqa-bn-eval", aggregate=BANGLA_NATIVE),
    BenchmarkSpec(
        "wands-en",
        "wands-en",
        REPO_ROOT / "data" / "prepared" / "wands_split" / "wands_eval" / "queries.jsonl",
        aggregate=WANDS_EN,
    ),
)
SUITES: dict[str, tuple[BenchmarkSpec, ...]] = {
    "fast": FAST_SPECS,
    "full": (
        *FAST_SPECS,
        BenchmarkSpec("miracl-bn-dev", "miracl-bn-dev", aggregate=BANGLA_NATIVE),
        BenchmarkSpec(
            "miracl-bn-dev-synthetic-banglish",
            "miracl-bn-dev",
            REPO_ROOT / "data" / "eval_synthetic" / "miracl-bn-dev-synthetic-banglish.jsonl",
            synthetic=True,
        ),
    ),
}


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _table(first_column: str, reports: Sequence[Mapping[str, Any]]) -> list[str]:
    columns = " | ".join(f"{report['tag']} ({report['suite']})" for report in reports)
    return [f"| {first_column} | {columns} |", "| --- |" + " ---: |" * len(reports)]


def _row(label: str, values: Sequence[Any]) -> str:
    return f"| {label} | " + " | ".join(_cell(value) for value in values) + " |"


def _summary_rows(reports: Sequence[Mapping[str, Any]]) -> Iterator[tuple[str, list[Any]]]:
    for key in SUMMARY_KEYS:
        protocols: dict[tuple[str, ...], list[int]] = {}
        for index, report in enumerate(reports):
            protocols.setdefault(tuple(report["aggregate_members"][key]), []).append(index)
        values = [report["summary"][key] for report in reports]
        if len(protocols) == 1:
            yield key, values
            continue
        for indices in protocols.values():
            suites = "/".join(dict.fromkeys(reports[index]["suite"] for index in indices))
            yield (
                f"{key} ({suites})",
                [value if index in indices else None for index, value in enumerate(values)],
            )


def render_markdown(reports: Sequence[Mapping[str, Any]]) -> str:
    lines = ["## Summary", "", *_table("Metric", reports)]
    lines += [_row(label, values) for label, values in _summary_rows(reports)]
    lines += [_row(name, [report[name] for report in reports]) for name in COUNTERS]
    if any(report.get("bm25_weight", 0.0) > 0.0 for report in reports):
        lines.append(_row("bm25_weight", [report.get("bm25_weight", 0.0) for report in reports]))
        lines.append(
            _row("bm25_gated_queries", [report.get("bm25_gated_queries", 0) for report in reports])
        )
    keys = dict.fromkeys(key for report in reports for key in report["benchmarks"])
    for metric, title in METRICS:
        lines += ["", f"## {title}", "", *_table("Benchmark", reports)]
        for key in keys:
            rows = [report["benchmarks"].get(key) for report in reports]
            synthetic = any(row["synthetic"] for row in rows if row is not None)
            label = f"{key} (synthetic)" if synthetic else key
            lines.append(_row(label, [None if row is None else row[metric] for row in rows]))
    return "\n".join(lines)


def log_wandb(report: Mapping[str, Any], *, project: str, group: str | None) -> str | None:
    import wandb

    metrics = {
        f"{name}/{metric}": row[metric]
        for name, row in report["benchmarks"].items()
        for metric, _ in METRICS
    }
    metrics |= {f"summary/{key}": value for key, value in report["summary"].items()}
    metrics |= {f"summary/{key}": report[key] for key in COUNTERS}
    run = wandb.init(
        project=project,
        group=group,
        name=report["tag"],
        job_type="eval",
        config={"suite": report["suite"], **report["model"], **report.get("hybrid", {})},
    )
    run.log(metrics)
    url = run.url
    run.finish()
    return url


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare", nargs="+", type=Path, metavar="REPORT", help="suite JSON reports to compare"
    )
    parser.add_argument("--suite", choices=tuple(SUITES), default="fast")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--pooling", choices=POOLING_CHOICES, default="mean")
    parser.add_argument("--query-prefix", default=DEFAULT_QUERY_PREFIX)
    parser.add_argument("--passage-prefix", default=DEFAULT_PASSAGE_PREFIX)
    add_encoder_arguments(parser)
    add_hybrid_arguments(parser)
    parser.add_argument("--tag", help="report filename stem")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--wandb-project", help="log metrics to this W&B project (off when omitted)"
    )
    parser.add_argument("--wandb-group", help="W&B group (experiment id)")
    args = parser.parse_args(argv)

    if args.compare:
        print(
            render_markdown([json.loads(path.read_text(encoding="utf-8")) for path in args.compare])
        )
        return

    args.model, model_label = resolve_model_selection(args.model)
    tag_stem = f"{model_label}__{args.suite}"
    if args.bm25_weight > 0.0:
        tag_stem += f"__bm25w{args.bm25_weight:g}"
        if not args.bm25_script_gate:
            tag_stem += "_nogate"
    default_tag = re.sub(r"[^\w.-]+", "-", tag_stem)
    tag = args.tag if args.tag is not None else default_tag
    if not re.fullmatch(r"[\w.-]+", tag) or tag in {".", ".."}:
        parser.error("--tag must be a filename stem (letters, numbers, _, -, .)")

    specs = SUITES[args.suite]
    embed, model_stats = load_encoder(
        args.model,
        device=args.device,
        dtype=args.dtype,
        max_length=args.max_length,
        pooling=args.pooling,
    )
    benchmarks: dict[str, dict[str, Any]] = {}
    doc_cache: dict[str, tuple[list[str], Any, float]] = {}
    bm25_cache: dict[str, BM25Index] = {}
    shared_sources = {
        spec.source
        for spec in specs
        if sum(1 for other in specs if other.source == spec.source) > 1
    }
    for spec in specs:
        dataset = load_dataset(spec.source, spec.query_file)
        corpus_key = (
            dataset.provenance.get("corpus_manifest_sha256")
            or dataset.provenance.get("source_manifest_sha256")
            or spec.source
        )
        cached = doc_cache.get(corpus_key)
        if cached is None and spec.source in shared_sources and dataset.documents:
            cached = encode_documents(
                dataset.documents,
                embed,
                passage_prefix=args.passage_prefix,
                batch_size=args.batch_size,
            )
            doc_cache[corpus_key] = cached
        cached_bm25 = bm25_cache.get(corpus_key) if args.bm25_weight > 0.0 else None
        if (
            args.bm25_weight > 0.0
            and cached_bm25 is None
            and cached is not None
            and dataset.documents
        ):
            corpus_has_bn = corpus_has_bengali_script(dataset.documents[did] for did in cached[0])
            if not args.bm25_script_gate or any(
                not is_cross_script_banglish(query, corpus_has_bn)
                for query in dataset.queries.values()
            ):
                cached_bm25 = BM25Index(
                    [dataset.documents[did] for did in cached[0]],
                    k1=args.bm25_k1,
                    b=args.bm25_b,
                )
                bm25_cache[corpus_key] = cached_bm25
        scores = evaluate_dataset(
            dataset,
            embed,
            candidate_mode=CANDIDATE_MODE,
            query_prefix=args.query_prefix,
            passage_prefix=args.passage_prefix,
            batch_size=args.batch_size,
            precomputed_docs=cached,
            bm25_weight=args.bm25_weight,
            bm25_k1=args.bm25_k1,
            bm25_b=args.bm25_b,
            bm25_script_gate=args.bm25_script_gate,
            precomputed_bm25=cached_bm25,
        )
        benchmarks[spec.key] = {
            **dataset.provenance,
            **scores,
            "candidate_mode": CANDIDATE_MODE,
            "synthetic": spec.synthetic,
            "aggregate": spec.aggregate,
        }
        del dataset
        print(f"{spec.key}: nDCG@10 {scores['ndcg@10']:.4f}", flush=True)

    members = {key: [spec.key for spec in specs if spec.aggregate == key] for key in SUMMARY_KEYS}
    hybrid_provenance = {
        "bm25_weight": float(args.bm25_weight),
        "bm25_k1": float(args.bm25_k1),
        "bm25_b": float(args.bm25_b),
        "bm25_script_gate": bool(args.bm25_script_gate),
        "bm25_gated_queries": sum(int(row["bm25_gated_queries"]) for row in benchmarks.values()),
    }
    report = {
        "tag": tag,
        "suite": args.suite,
        "summary": {
            key: fmean(benchmarks[name]["ndcg@10"] for name in names)
            for key, names in members.items()
        },
        "aggregate_members": members,
        "benchmarks": benchmarks,
        "model": {
            "name": args.model,
            "pooling": args.pooling,
            "query_prefix": args.query_prefix,
            "passage_prefix": args.passage_prefix,
            "batch_size": args.batch_size,
            "requested_device": args.device,
            "requested_dtype": args.dtype,
            **model_stats,
        },
        "hybrid": hybrid_provenance,
        **hybrid_provenance,
        "num_benchmarks": len(benchmarks),
        "errors": sum(row["errors"] for row in benchmarks.values()),
        "work_items": sum(row["work_items"] for row in benchmarks.values()),
    }
    path = args.output_dir / f"{tag}.json"
    write_manifest(path, report)
    print(f"\n{render_markdown([report])}\n\nReport: {path}")
    if args.wandb_project is not None:
        url = log_wandb(report, project=args.wandb_project, group=args.wandb_group)
        print(f"W&B: {url}")


if __name__ == "__main__":
    main()
