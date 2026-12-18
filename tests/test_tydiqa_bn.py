"""Network-free tests for the TyDi QA Bengali row builder."""

from __future__ import annotations

from scripts import fetch_tydiqa_bn as tydi


def _passage(n: int) -> str:
    return f"বাংলা অনুচ্ছেদ নম্বর {n} " + "শব্দ " * 10


def test_extract_passages_uses_utf8_byte_offsets() -> None:
    first, second = "বাংলা ভাষা", "ঢাকা  শহর"
    text = f"{first}\n{second}"
    split = len(first.encode("utf-8"))
    passages = tydi.extract_passages(text, [0, split + 1], [split, len(text.encode("utf-8"))])
    assert passages == [first, "ঢাকা শহর"]


def test_build_row_picks_majority_positive_and_nearest_clean_negatives() -> None:
    passages = [_passage(i) for i in range(12)]
    passages[3] = "ছোট"  # too short to be a negative
    passages[6] = passages[4]  # duplicate of another negative
    passages[7] = "leak " + passages[7]  # denied by the eval index
    item = {
        "id": "abc",
        "query": "ঢাকা কোথায়?",
        "title": "ঢাকা",
        "url": "https://bn.wikipedia.org/wiki/ঢাকা",
        "passage_annotations": [5, 5, 2, -1],
    }
    item["passages"] = passages

    def deny(text: str) -> str | None:
        return "miracl-bn-dev:judged_doc" if "leak" in text else None

    row, stats = tydi.build_row(item, deny)

    assert row is not None
    assert row["positive"] == f"ঢাকা | {passages[5]}"
    # Distance order from 5: 4, 6(dup), 3(short), 7(denied), 8, 1, 9, 0, 10, 11; 2 is annotated.
    expected = [4, 8, 1, 9, 0, 10, 11]
    assert row["negatives"] == [f"ঢাকা | {passages[j]}" for j in expected]
    assert (row["lang"], row["source"], row["id"]) == (
        "bn",
        "tydiqa-bn-train",
        "tydiqa-bn-train:abc",
    )
    assert stats["negative_length"] == 1
    assert stats["negative_duplicate"] == 1
    assert stats["deny_negative:miracl-bn-dev:judged_doc"] == 1


def test_build_row_drops_unanswered_and_denied_positive() -> None:
    item = {
        "id": "x",
        "query": "q?",
        "title": "t",
        "url": "u",
        "passage_annotations": [-1, -1],
        "passages": [_passage(0), _passage(1)],
    }
    row, stats = tydi.build_row(item, lambda _text: None)
    assert row is None and stats["no_passage_answer"] == 1

    item["passage_annotations"] = [1, 0]  # tie -> lowest index
    row, stats = tydi.build_row(item, lambda text: "src:kind" if _passage(0) in text else None)
    assert row is None and stats["deny_positive:src:kind"] == 1
