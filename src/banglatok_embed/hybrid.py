"""Script-gated BM25 and dense linear score fusion for hybrid retrieval."""

from __future__ import annotations

import math
import re
import unicodedata
from array import array
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

DEFAULT_BM25_K1: float = 1.5
DEFAULT_BM25_B: float = 0.75
TOKEN_RE: re.Pattern[str] = re.compile(r"[\w\u0980-\u09ff]+", re.UNICODE)
BENGALI_SCRIPT_RE: re.Pattern[str] = re.compile(r"[\u0980-\u09ff]")
_EMPTY_FLOAT32 = np.empty(0, dtype=np.float32)


def _validate_nonneg_finite(name: str, value: float, *, upper: float | None = None) -> None:
    bad = isinstance(value, bool) or not math.isfinite(value) or value < 0.0
    if upper is not None:
        if bad or value > upper:
            raise ValueError(f"{name} must be finite and in [0, {upper:g}], got {value!r}")
    elif bad:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def validate_bm25_params(
    *, weight: float = 0.0, k1: float = DEFAULT_BM25_K1, b: float = DEFAULT_BM25_B
) -> None:
    """Validate BM25 fusion hyperparameters."""
    _validate_nonneg_finite("bm25_weight", weight)
    _validate_nonneg_finite("bm25_k1", k1)
    _validate_nonneg_finite("bm25_b", b, upper=1.0)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase NFC Unicode and Bengali-script terms."""
    return TOKEN_RE.findall(unicodedata.normalize("NFC", text).lower()) if text else []


def has_bengali_script(text: str) -> bool:
    """Return True if text contains at least one Bengali-block character."""
    return bool(BENGALI_SCRIPT_RE.search(text))


def corpus_has_bengali_script(documents: Iterable[str]) -> bool:
    """Return True if any document in the corpus contains Bengali script."""
    return any(has_bengali_script(doc) for doc in documents)


def is_cross_script_banglish(query: str, corpus_has_bengali: bool) -> bool:
    """Return True when a non-Bengali query searches a Bengali-script corpus."""
    return bool(corpus_has_bengali) and not has_bengali_script(query)


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the top-k indices sorted by descending score, breaking ties by smaller index."""
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    split = scores.size - k
    if split <= 0:
        return np.argsort(-scores, kind="stable")
    partition = np.argpartition(scores, (split - 1, split))
    selected = partition[split:]
    cutoff = scores[selected[0]]
    if scores[partition[split - 1]] == cutoff:
        above = selected[scores[selected] > cutoff]
        tied = np.flatnonzero(scores == cutoff)[: k - above.size]
        selected = np.concatenate((above, tied))
    return selected[np.lexsort((selected, -scores[selected]))]


class BM25Index:
    """Fast inverted-index Okapi BM25 scorer using pure Python and NumPy."""

    def __init__(
        self, documents: Sequence[str], *, k1: float = DEFAULT_BM25_K1, b: float = DEFAULT_BM25_B
    ) -> None:
        validate_bm25_params(k1=k1, b=b)
        self.k1, self.b = float(k1), float(b)
        self.num_docs = len(documents)
        self.corpus_has_bengali = False
        self.avgdl = 0.0
        self._id_dtype: np.dtype[np.integer] = np.dtype(
            np.int32 if self.num_docs < 2**31 else np.int64
        )
        self._empty_ids = np.empty(0, dtype=self._id_dtype)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}
        if not self.num_docs:
            return
        doc_code = "I" if self.num_docs < 2**32 else "Q"
        doc_buf_dtype = np.uintc if doc_code == "I" else np.ulonglong
        doc_lengths = np.empty(self.num_docs, dtype=np.int32)
        raw_doc_ids: dict[str, array] = {}
        raw_tfs: dict[str, array] = {}

        for doc_idx, text in enumerate(documents):
            self.corpus_has_bengali = self.corpus_has_bengali or has_bengali_script(text)
            tokens = tokenize(text)
            doc_lengths[doc_idx] = len(tokens)
            for term, tf in Counter(tokens).items():
                raw_doc_ids.setdefault(term, array(doc_code)).append(doc_idx)
                raw_tfs.setdefault(term, array("I")).append(tf)

        if not (total_tokens := int(doc_lengths.sum(dtype=np.int64))):
            return
        self.avgdl = total_tokens / self.num_docs
        doc_norm = self.k1 * (1.0 - self.b + self.b * (doc_lengths.astype(np.float64) / self.avgdl))
        k1_plus_1, n = self.k1 + 1.0, float(self.num_docs)

        while raw_doc_ids:
            term, ids_arr = raw_doc_ids.popitem()
            doc_ids = np.frombuffer(ids_arr, dtype=doc_buf_dtype).astype(self._id_dtype, copy=True)
            tfs = np.frombuffer(raw_tfs.pop(term), dtype=np.uintc).astype(np.float64)
            idf = math.log1p((n - doc_ids.size + 0.5) / (doc_ids.size + 0.5))
            weights = (idf * (tfs * k1_plus_1) / (tfs + doc_norm[doc_ids])).astype(np.float32)
            doc_ids.setflags(write=False)
            weights.setflags(write=False)
            self._postings[term] = (doc_ids, weights)
            self._idf[term] = idf

    @property
    def vocab_size(self) -> int:
        return len(self._postings)

    def idf(self, term: str) -> float:
        return self._idf.get(unicodedata.normalize("NFC", term).lower(), 0.0)

    def _matched_postings(self, query: str) -> list[tuple[np.ndarray, np.ndarray, int]]:
        if not self._postings:
            return []
        return [
            (*posting, qtf)
            for term, qtf in Counter(tokenize(query)).items()
            if (posting := self._postings.get(term)) is not None
        ]

    def _prepare_buffer(self, buf: np.ndarray | None, *, name: str) -> np.ndarray:
        if buf is None:
            return np.zeros(self.num_docs, dtype=np.float32)
        if buf.shape != (self.num_docs,) or buf.dtype != np.float32:
            raise ValueError(
                f"{name} must have shape {(self.num_docs,)} and dtype float32, "
                f"got {buf.shape} / {buf.dtype}"
            )
        buf.fill(0.0)
        return buf

    @staticmethod
    def _accumulate(scores: np.ndarray, matched: list[tuple[np.ndarray, np.ndarray, int]]) -> None:
        for doc_ids, weights, qtf in matched:
            scores[doc_ids] += weights if qtf == 1 else weights * np.float32(qtf)

    def score_query(self, query: str, *, out: np.ndarray | None = None) -> np.ndarray:
        """Compute BM25 scores for ``query`` against all indexed documents."""
        scores = self._prepare_buffer(out, name="out")
        self._accumulate(scores, self._matched_postings(query))
        return scores

    def score_query_sparse(
        self, query: str, *, buf: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(doc_ids, scores, max_score)`` for documents with positive BM25 score."""
        matched = self._matched_postings(query)
        if not matched:
            return self._empty_ids, _EMPTY_FLOAT32, 0.0
        if len(matched) == 1:
            doc_ids, weights, qtf = matched[0]
            values = weights.copy() if qtf == 1 else weights * np.float32(qtf)
            return doc_ids, values, float(values.max())
        scores = self._prepare_buffer(buf, name="buf")
        self._accumulate(scores, matched)
        nz_ids = np.flatnonzero(scores)
        if nz_ids.size == 0:
            return self._empty_ids, _EMPTY_FLOAT32, 0.0
        nz_values = scores[nz_ids]
        return nz_ids.astype(self._id_dtype, copy=False), nz_values, float(nz_values.max())

    def score_candidates(self, query: str, candidate_indices: np.ndarray) -> np.ndarray:
        """Compute BM25 scores for ``query`` restricted to ``candidate_indices``."""
        indices = np.asarray(candidate_indices, dtype=np.intp)
        if indices.ndim != 1:
            raise ValueError(f"candidate_indices must be 1D, got shape {indices.shape}")
        if indices.size == 0:
            return np.zeros(0, dtype=np.float32)
        if indices.min() < 0 or indices.max() >= self.num_docs:
            raise IndexError("candidate_indices contains out-of-bounds document index")
        matched = self._matched_postings(query)
        if not matched:
            return np.zeros(indices.size, dtype=np.float32)
        if indices.size >= self.num_docs // 4:
            scores = np.zeros(self.num_docs, dtype=np.float32)
            self._accumulate(scores, matched)
            return scores[indices]
        out = np.zeros(indices.size, dtype=np.float32)
        for doc_ids, weights, qtf in matched:
            pos = np.searchsorted(doc_ids, indices)
            valid = pos < doc_ids.size
            if not np.any(valid):
                continue
            valid_pos = pos[valid]
            hits = doc_ids[valid_pos] == indices[valid]
            if np.any(hits):
                term_w = weights[valid_pos[hits]]
                out[np.flatnonzero(valid)[hits]] += term_w if qtf == 1 else term_w * np.float32(qtf)
        return out


def fuse_scores(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    *,
    bm25_weight: float,
    gated: bool = False,
    max_bm25: float | None = None,
) -> np.ndarray:
    """Fuse dense cosine scores and BM25 scores via linear max-normalized addition."""
    validate_bm25_params(weight=bm25_weight)
    dense_arr, bm25_arr = np.asarray(dense_scores), np.asarray(bm25_scores)
    if dense_arr.shape != bm25_arr.shape:
        raise ValueError(
            f"dense_scores shape {dense_arr.shape} != bm25_scores shape {bm25_arr.shape}"
        )
    if gated or bm25_weight == 0.0 or dense_arr.size == 0:
        return dense_arr
    if max_bm25 is not None:
        _validate_nonneg_finite("max_bm25", max_bm25)
    peak = float(np.max(bm25_arr)) if max_bm25 is None else float(max_bm25)
    if not math.isfinite(peak) or peak <= 0.0:
        return dense_arr
    dtype = np.result_type(dense_arr, np.float32)
    return dense_arr.astype(dtype, copy=False) + dtype.type(bm25_weight) * (
        bm25_arr.astype(dtype, copy=False) / dtype.type(peak)
    )


def chunked_hybrid_top_k(
    queries: np.ndarray,
    documents: np.ndarray,
    query_texts: Sequence[str] | None = None,
    bm25_index: BM25Index | None = None,
    *,
    bm25_weight: float = 0.0,
    k: int = 10,
    script_gate: bool = True,
    gated: Sequence[bool] | None = None,
    chunk_size: int = 16_384,
    query_chunk_size: int = 128,
) -> np.ndarray:
    """Compute exact top-k dense or hybrid document indices without materializing QxD."""
    if k < 1 or chunk_size < 1 or query_chunk_size < 1:
        raise ValueError("k and chunk sizes must be positive")
    validate_bm25_params(weight=bm25_weight)
    if query_texts is not None and len(query_texts) != len(queries):
        raise ValueError(f"query_texts length {len(query_texts)} != queries length {len(queries)}")
    if bm25_index is not None and bm25_index.num_docs != len(documents):
        raise ValueError(
            f"bm25_index has {bm25_index.num_docs} documents, expected {len(documents)}"
        )
    if gated is not None and len(gated) != len(queries):
        raise ValueError(f"gated length {len(gated)} != queries length {len(queries)}")
    if bm25_weight > 0.0 and (query_texts is None or bm25_index is None):
        raise ValueError("query_texts and bm25_index are required when bm25_weight > 0")

    k = min(k, len(documents))
    result = np.empty((len(queries), k), dtype=np.intp)
    if not k or not len(queries):
        return result

    use_bm25 = bm25_weight > 0.0
    score_dtype = (
        np.result_type(queries, documents, np.float32)
        if use_bm25
        else np.result_type(queries, documents)
    )
    bm25_buf = np.empty(len(documents), dtype=np.float32) if use_bm25 else None

    for qstart in range(0, len(queries), query_chunk_size):
        query_block = queries[qstart : qstart + query_chunk_size]
        block_size = len(query_block)
        best_ids = result[qstart : qstart + block_size]
        best_scores = np.empty(best_ids.shape, dtype=score_dtype)

        block_sparse: list[tuple[np.ndarray, np.ndarray] | None] = [None] * block_size
        if use_bm25:
            assert query_texts is not None and bm25_index is not None
            weight_scalar = score_dtype.type(bm25_weight)
            for row in range(block_size):
                q_idx = qstart + row
                query_text = query_texts[q_idx]
                is_gated = (
                    bool(gated[q_idx])
                    if gated is not None
                    else (
                        script_gate
                        and is_cross_script_banglish(query_text, bm25_index.corpus_has_bengali)
                    )
                )
                if is_gated:
                    continue
                nz_ids, nz_vals, max_bm25 = bm25_index.score_query_sparse(query_text, buf=bm25_buf)
                if max_bm25 > 0.0 and nz_ids.size > 0:
                    nz_bonus = weight_scalar * (
                        nz_vals.astype(score_dtype, copy=False) / score_dtype.type(max_bm25)
                    )
                    block_sparse[row] = (nz_ids, nz_bonus)

        cursors = [0] * block_size
        seen = 0
        for start in range(0, len(documents), chunk_size):
            end = min(start + chunk_size, len(documents))
            scores = query_block @ documents[start:end].T
            if use_bm25:
                scores = scores.astype(score_dtype, copy=False)
            for row, row_scores in enumerate(scores):
                sparse = block_sparse[row]
                if sparse is not None:
                    nz_ids, nz_bonus = sparse
                    lo = cursors[row]
                    if lo < nz_ids.size:
                        hi = lo + int(np.searchsorted(nz_ids[lo:], end, side="left"))
                        if hi > lo:
                            row_scores[nz_ids[lo:hi] - start] += nz_bonus[lo:hi]
                        cursors[row] = hi
                local = top_indices(row_scores, k)
                ids, values = local + start, row_scores[local]
                if seen:
                    ids = np.concatenate((best_ids[row, :seen], ids))
                    values = np.concatenate((best_scores[row, :seen], values))
                    order = np.lexsort((ids, -values))[:k]
                    ids, values = ids[order], values[order]
                best_ids[row, : ids.size] = ids
                best_scores[row, : values.size] = values
            seen = min(k, seen + scores.shape[1])

    return result
