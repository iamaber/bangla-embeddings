"""Macro-averaged retrieval metrics for binary and graded relevance judgments."""

from collections.abc import Iterator, Mapping, Sequence
from heapq import nlargest
from itertools import islice
from math import log2


def _ranked_grades(ranking: Sequence[str], qrels: Mapping[str, int], k: int) -> Iterator[int]:
    seen: set[str] = set()
    for doc_id in islice(ranking, k):
        # A repeated document occupies a rank but cannot earn credit twice.
        yield 0 if doc_id in seen else qrels.get(doc_id, 0)
        seen.add(doc_id)


def recall_at_k(ranking: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    positives = sum(grade > 0 for grade in qrels.values())
    if not positives:
        return 0.0
    return sum(grade > 0 for grade in _ranked_grades(ranking, qrels, k)) / positives


def ndcg_at_k(ranking: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    def dcg(grades: Iterator[int] | list[int]) -> float:
        return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))

    ideal = dcg(nlargest(k, qrels.values()))
    return dcg(_ranked_grades(ranking, qrels, k)) / ideal if ideal else 0.0


def mrr_at_k(ranking: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    return next(
        (1 / rank for rank, grade in enumerate(_ranked_grades(ranking, qrels, k), 1) if grade > 0),
        0.0,
    )


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, int]], k: int = 10
) -> dict[str, float | int]:
    """Average over queries with positives; score missing rankings as empty.

    num_queries counts scored queries, excluding num_skipped_no_positive.
    """
    recall = ndcg = mrr = 0.0
    scored = 0
    skipped = len(rankings.keys() - qrels.keys())
    for query_id, grades in qrels.items():
        if not any(grade > 0 for grade in grades.values()):
            skipped += 1
            continue
        ranking = rankings.get(query_id, ())
        recall += recall_at_k(ranking, grades, k)
        ndcg += ndcg_at_k(ranking, grades, k)
        mrr += mrr_at_k(ranking, grades, k)
        scored += 1
    return {
        f"recall@{k}": recall / scored if scored else 0.0,
        f"ndcg@{k}": ndcg / scored if scored else 0.0,
        f"mrr@{k}": mrr / scored if scored else 0.0,
        "num_queries": scored,
        "num_skipped_no_positive": skipped,
    }
