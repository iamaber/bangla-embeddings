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


def validate_bm25_params(
    *,
    weight: float = 0.0,
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> None:
    """Validate BM25 fusion hyperparameters."""
    if isinstance(weight, bool) or not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"bm25_weight must be finite and >= 0, got {weight!r}")
    if isinstance(k1, bool) or not math.isfinite(k1) or k1 < 0.0:
        raise ValueError(f"bm25_k1 must be finite and >= 0, got {k1!r}")
    if isinstance(b, bool) or not math.isfinite(b) or not (0.0 <= b <= 1.0):
        raise ValueError(f"bm25_b must be finite and in [0, 1], got {b!r}")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase NFC Unicode and Bengali-script terms."""
    if not text:
        return []
    return TOKEN_RE.findall(unicodedata.normalize("NFC", text).lower())


def has_bengali_script(text: str) -> bool:
    """Return True if text contains at least one Bengali-block character."""
    return bool(BENGALI_SCRIPT_RE.search(text))


def corpus_has_bengali_script(documents: Iterable[str]) -> bool:
    """Return True if any document in the corpus contains Bengali script."""
    return any(has_bengali_script(doc) for doc in documents)


def is_cross_script_banglish(query: str, corpus_has_bengali: bool) -> bool:
    """Return True when a non-Bengali query searches a Bengali-script corpus.

    Latin-script Banglish queries searching Bengali-script documents are gated to
    ``bm25_weight = 0.0`` so lexical noise cannot degrade cross-script dense ranking.
    """
    return bool(corpus_has_bengali) and not has_bengali_script(query)


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the top-k indices sorted by descending score, breaking ties by smaller index."""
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
        self,
        documents: Sequence[str],
        *,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ) -> None:
        validate_bm25_params(k1=k1, b=b)
        self.k1: float = float(k1)
        self.b: float = float(b)
        self.num_docs: int = len(documents)
        self.corpus_has_bengali: bool = False
        self.avgdl: float = 0.0
        self._id_dtype: np.dtype[np.integer] = (
            np.dtype(np.int32) if self.num_docs < 2**31 else np.dtype(np.int64)
        )
        self._empty_ids: np.ndarray = np.empty(0, dtype=self._id_dtype)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}

        if self.num_docs == 0:
            return

        doc_code = "I" if self.num_docs < 2**32 else "Q"
        doc_buf_dtype = np.uintc if doc_code == "I" else np.ulonglong
        doc_lengths = np.empty(self.num_docs, dtype=np.int32)
        raw_doc_ids: dict[str, array] = {}
        raw_tfs: dict[str, array] = {}
        bengali_found = False

        for doc_idx, text in enumerate(documents):
            if not bengali_found and has_bengali_script(text):
                bengali_found = True
            tokens = tokenize(text)
            doc_lengths[doc_idx] = len(tokens)
            if not tokens:
                continue
            for term, tf in Counter(tokens).items():
                ids_arr = raw_doc_ids.get(term)
                if ids_arr is None:
                    raw_doc_ids[term] = array(doc_code, (doc_idx,))
                    raw_tfs[term] = array("I", (tf,))
                else:
                    ids_arr.append(doc_idx)
                    raw_tfs[term].append(tf)

        self.corpus_has_bengali = bengali_found
        total_tokens = int(doc_lengths.sum(dtype=np.int64))
        if total_tokens == 0:
            return

        self.avgdl = total_tokens / self.num_docs
        doc_norm = self.k1 * (
            1.0 - self.b + self.b * (doc_lengths.astype(np.float64) / self.avgdl)
        )
        k1_plus_1 = self.k1 + 1.0
        n = float(self.num_docs)

        while raw_doc_ids:
            term, ids_arr = raw_doc_ids.popitem()
            tfs_arr = raw_tfs.pop(term)
            doc_ids = np.frombuffer(ids_arr, dtype=doc_buf_dtype).astype(self._id_dtype, copy=True)
            tfs = np.frombuffer(tfs_arr, dtype=np.uintc).astype(np.float64)
            df = float(doc_ids.size)
            idf = math.log1p((n - df + 0.5) / (df + 0.5))
            weights = (idf * (tfs * k1_plus_1) / (tfs + doc_norm[doc_ids])).astype(np.float32)
            doc_ids.setflags(write=False)
            weights.setflags(write=False)
            self._postings[term] = (doc_ids, weights)
            self._idf[term] = idf

    @property
    def vocab_size(self) -> int:
        return len(self._postings)

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    def _matched_postings(self, query: str) -> list[tuple[np.ndarray, np.ndarray, int]]:
        if self.num_docs == 0 or not self._postings:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        matched: list[tuple[np.ndarray, np.ndarray, int]] = []
        for term, qtf in Counter(tokens).items():
            posting = self._postings.get(term)
            if posting is not None:
                matched.append((posting[0], posting[1], qtf))
        return matched

    def score_query(self, query: str, *, out: np.ndarray | None = None) -> np.ndarray:
        """Compute BM25 scores for ``query`` against all indexed documents."""
        if out is None:
            scores = np.zeros(self.num_docs, dtype=np.float32)
        else:
            if out.shape != (self.num_docs,) or out.dtype != np.float32:
                raise ValueError(
                    f"out must have shape {(self.num_docs,)} and dtype float32, "
                    f"got {out.shape} / {out.dtype}"
                )
            out.fill(0.0)
            scores = out
        for doc_ids, weights, qtf in self._matched_postings(query):
            if qtf == 1:
                scores[doc_ids] += weights
            else:
                scores[doc_ids] += weights * np.float32(qtf)
        return scores

    def score_query_sparse(
        self,
        query: str,
        *,
        buf: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(doc_ids, scores, max_score)`` for documents with positive BM25 score."""
        matched = self._matched_postings(query)
        if not matched:
            return self._empty_ids, _EMPTY_FLOAT32, 0.0
        if len(matched) == 1:
            doc_ids, weights, qtf = matched[0]
            values = weights.copy() if qtf == 1 else weights * np.float32(qtf)
            return doc_ids, values, float(values.max())
        if buf is None:
            scores = np.zeros(self.num_docs, dtype=np.float32)
        else:
            if buf.shape != (self.num_docs,) or buf.dtype != np.float32:
                raise ValueError(
                    f"buf must have shape {(self.num_docs,)} and dtype float32, "
                    f"got {buf.shape} / {buf.dtype}"
                )
            buf.fill(0.0)
            scores = buf
        for doc_ids, weights, qtf in matched:
            if qtf == 1:
                scores[doc_ids] += weights
            else:
                scores[doc_ids] += weights * np.float32(qtf)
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
            for doc_ids, weights, qtf in matched:
                if qtf == 1:
                    scores[doc_ids] += weights
                else:
                    scores[doc_ids] += weights * np.float32(qtf)
            return scores[indices]
        out = np.zeros(indices.size, dtype=np.float32)
        for doc_ids, weights, qtf in matched:
            pos = np.searchsorted(doc_ids, indices)
            valid = pos < doc_ids.size
            if not np.any(valid):
                continue
            valid_pos = pos[valid]
            hits = doc_ids[valid_pos] == indices[valid]
            if not np.any(hits):
                continue
            out_idx = np.flatnonzero(valid)[hits]
            term_weights = weights[valid_pos[hits]]
            if qtf == 1:
                out[out_idx] += term_weights
            else:
                out[out_idx] += term_weights * np.float32(qtf)
        return out


def fuse_scores(
    dense_scores: np.ndarray,
    bm25_scores: np.ndarray,
    *,
    bm25_weight: float,
    gated: bool = False,
    max_bm25: float | None = None,
) -> np.ndarray:
    """Fuse dense cosine scores and BM25 scores via linear max-normalized addition.

    For non-gated queries with ``bm25_weight > 0`` and positive ``max_bm25``:
        ``score = dense_scores + bm25_weight * (bm25_scores / max_bm25)``
    Otherwise returns ``dense_scores`` unchanged.
    """
    validate_bm25_params(weight=bm25_weight)
    dense_arr = np.asarray(dense_scores)
    bm25_arr = np.asarray(bm25_scores)
    if dense_arr.shape != bm25_arr.shape:
        raise ValueError(
            f"dense_scores shape {dense_arr.shape} != bm25_scores shape {bm25_arr.shape}"
        )
    if gated or bm25_weight == 0.0 or dense_arr.size == 0:
        return dense_arr
    if max_bm25 is not None and (
        isinstance(max_bm25, bool) or not math.isfinite(max_bm25) or max_bm25 < 0.0
    ):
        raise ValueError(f"max_bm25 must be finite and >= 0, got {max_bm25!r}")
    peak = float(np.max(bm25_arr)) if max_bm25 is None else float(max_bm25)
    if not math.isfinite(peak) or peak <= 0.0:
        return dense_arr
    score_dtype = np.result_type(dense_arr, np.float32)
    dense_cast = dense_arr.astype(score_dtype, copy=False)
    bm25_cast = bm25_arr.astype(score_dtype, copy=False)
    return dense_cast + score_dtype.type(bm25_weight) * (bm25_cast / score_dtype.type(peak))


def chunked_hybrid_top_k(
    queries: np.ndarray,
    documents: np.ndarray,
    query_texts: Sequence[str],
    bm25_index: BM25Index,
    *,
    bm25_weight: float,
    k: int = 10,
    script_gate: bool = True,
    gated: Sequence[bool] | None = None,
    chunk_size: int = 16_384,
    query_chunk_size: int = 128,
) -> np.ndarray:
    """Compute exact top-k hybrid document indices without materializing a QxD matrix."""
    if k < 1 or chunk_size < 1 or query_chunk_size < 1:
        raise ValueError("k and chunk sizes must be positive")
    validate_bm25_params(weight=bm25_weight)
    if len(query_texts) != len(queries):
        raise ValueError(
            f"query_texts length {len(query_texts)} != queries length {len(queries)}"
        )
    if bm25_index.num_docs != len(documents):
        raise ValueError(
            f"bm25_index has {bm25_index.num_docs} documents, expected {len(documents)}"
        )
    if gated is not None and len(gated) != len(queries):
        raise ValueError(f"gated length {len(gated)} != queries length {len(queries)}")

    k = min(k, len(documents))
    result = np.empty((len(queries), k), dtype=np.intp)
    if not k or not len(queries):
        return result

    score_dtype = (
        np.result_type(queries, documents, np.float32)
        if bm25_weight > 0.0
        else np.result_type(queries, documents)
    )
    bm25_buf = np.empty(len(documents), dtype=np.float32) if bm25_weight > 0.0 else None

    for qstart in range(0, len(queries), query_chunk_size):
        query_block = queries[qstart : qstart + query_chunk_size]
        block_size = len(query_block)
        best_ids = result[qstart : qstart + block_size]
        best_scores = np.empty(best_ids.shape, dtype=score_dtype)

        block_sparse: list[tuple[np.ndarray, np.ndarray] | None] = []
        if bm25_weight > 0.0:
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
                    block_sparse.append(None)
                    continue
                nz_ids, nz_vals, max_bm25 = bm25_index.score_query_sparse(
                    query_text, buf=bm25_buf
                )
                if max_bm25 <= 0.0 or nz_ids.size == 0:
                    block_sparse.append(None)
                    continue
                nz_bonus = weight_scalar * (
                    nz_vals.astype(score_dtype, copy=False) / score_dtype.type(max_bm25)
                )
                block_sparse.append((nz_ids, nz_bonus))
        else:
            block_sparse = [None] * block_size

        cursors = [0] * block_size
        seen = 0
        for start in range(0, len(documents), chunk_size):
            end = min(start + chunk_size, len(documents))
            scores = query_block @ documents[start:end].T
            if bm25_weight > 0.0:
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
                ids = local + start
                values = row_scores[local]
                if seen:
                    ids = np.concatenate((best_ids[row, :seen], ids))
                    values = np.concatenate((best_scores[row, :seen], values))
                    order = np.lexsort((ids, -values))[:k]
                    ids, values = ids[order], values[order]
                best_ids[row, : ids.size] = ids
                best_scores[row, : values.size] = values
            seen = min(k, seen + scores.shape[1])

    return result
