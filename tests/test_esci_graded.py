"""Tests for graded ESCI candidate lists used in listwise reranker KD."""

from __future__ import annotations

from scripts.build_esci_graded import build_graded_row, build_rows, near_wands, token_set

PRODUCTS = {
    "e1": "Title: brass floor lamp | Brand: Lumo",
    "e2": "Title: brass floor lamp tall | Brand: Lumo",
    "e2dup": "title: Brass floor lamp tall | brand: lumo",
    "s1": "Title: steel floor lamp | Brand: Lumo",
    "s2": "Title: arc floor lamp | Brand: Brite",
    "c1": "Title: linen lamp shade | Brand: Lumo",
    "i1": "Title: ceramic coffee mug | Brand: Brewly",
    "i2": "Title: leaked eval passage | Brand: X",
}
JUDGED = {
    "E": ["e1", "e2"],
    "I": ["i1", "i2", "e2dup"],
    "C": ["c1"],
    "S": ["s2", "s1"],
}


def test_build_graded_row_orders_by_label_and_skips_exact_and_unclean() -> None:
    row, reason = build_graded_row(
        "7",
        "brass floor lamp",
        JUDGED,
        PRODUCTS,
        seed=1,
        is_clean=lambda text: "leaked" not in text,
    )
    assert reason == "ok" and row is not None
    assert row["positive"] in {PRODUCTS["e1"], PRODUCTS["e2"]}
    assert row["grades"] == [2, 2, 1, 0]
    assert set(row["negatives"][:2]) == {PRODUCTS["s1"], PRODUCTS["s2"]}
    assert row["negatives"][2:] == [PRODUCTS["c1"], PRODUCTS["i1"]]
    assert (row["lang"], row["source"]) == ("en", "esci-graded")
    again, _ = build_graded_row(
        "7", "brass floor lamp", JUDGED, PRODUCTS, seed=1, is_clean=lambda t: "leaked" not in t
    )
    assert again == row

    capped, _ = build_graded_row(
        "7", "q", JUDGED, PRODUCTS, seed=1, is_clean=lambda t: True, max_negatives=3
    )
    assert capped is not None and capped["grades"] == [2, 2, 1]

    none, reason = build_graded_row(
        "7", "q", {"E": ["e1"], "I": ["i1"]}, PRODUCTS, seed=1, is_clean=lambda t: True
    )
    assert none is None and reason == "too_few_negatives"


def test_near_wands_matches_equal_and_high_jaccard_token_sets() -> None:
    wands = [token_set("Bar Stool with Backrest")]
    assert near_wands(token_set("backrest bar stool with"), wands)
    assert near_wands(token_set("bar stool with backrest black"), wands)  # 4/5
    assert not near_wands(token_set("bar stool"), wands)  # 2/4


def test_build_rows_applies_guards_and_drops_easy_v5_overlap() -> None:
    queries = {"1": "bar stool with backrest", "2": "Brass Floor Lamp", "3": "brass floor lamp!"}
    queries |= {"4": "coffee mug"}
    judged = {
        "1": JUDGED,
        "2": JUDGED,
        "3": JUDGED,
        "4": {"E": ["e1"], "I": ["i1", "i2"]},
    }
    rows, counts, stats = build_rows(
        queries,
        judged,
        PRODUCTS,
        seed=3,
        sample=10,
        max_negatives=7,
        is_clean=lambda text: True,
        wands_queries=[token_set("bar stool with backrest")],
        v5_queries={"coffee mug"},
        v5_positives=set(),
    )
    assert counts["after_wands_query_jaccard"] == 3
    assert counts["after_dedupe_query"] == 2
    assert counts["dropped_v5_overlap_irrelevant_only"] == 1
    assert [r["query"].casefold().rstrip("!") for r in rows] == ["brass floor lamp"]
    assert stats["negatives_by_label"] == {"S": 2, "C": 1, "I": 2}
