"""Token-level binary candidate search with exact L4F7 MaxSim ranking."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .field_embedder import ContinuousFieldEmbedder


def _encode_sign(vectors: np.ndarray) -> np.ndarray:
    rows = np.asarray(vectors, dtype=np.float32)
    positive = rows > 0
    codes = np.zeros((rows.shape[0], (rows.shape[1] + 63) // 64), dtype=np.uint64)
    for bit in range(rows.shape[1]):
        codes[:, bit // 64] |= positive[:, bit].astype(np.uint64) << np.uint64(bit % 64)
    return codes


def _hamming_distances(codes: np.ndarray, query_code: np.ndarray) -> np.ndarray:
    differences = np.bitwise_xor(codes, query_code)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(differences).sum(axis=1, dtype=np.uint16)
    return np.unpackbits(differences.view(np.uint8), axis=1).sum(axis=1, dtype=np.uint16)


class BQLite:
    """Index a snapshot of chunks. Search returns (input row, exact MaxSim score)."""

    def __init__(
        self, model: ContinuousFieldEmbedder, texts: Sequence[str], *, sim_floor: float = 0.28,
    ) -> None:
        if not np.isfinite(sim_floor) or not -1.0 <= sim_floor < 1.0:
            raise ValueError("sim_floor must be finite and in [-1, 1)")
        model.load()
        encoder = model.field_encoder
        if encoder is None or not encoder.has_semantic_lexicon or encoder.vocab_E is None:
            raise ValueError("BQLite requires an L4F7 model with a semantic lexicon")
        self._encoder = encoder
        self._vocab = encoder.vocab_E
        self._sim_floor = sim_floor
        token_ids = [encoder._maxsim_token_ids(text) for text in texts]
        sizes = np.asarray([ids.size for ids in token_ids], dtype=np.intp)
        self._offsets = np.concatenate(([0], np.cumsum(sizes)))
        self._nonempty = np.flatnonzero(sizes)
        self._starts = self._offsets[self._nonempty]
        flat_ids = np.concatenate(token_ids) if token_ids else np.empty(0, dtype=np.int32)
        self._vocab_ids, postings = np.unique(flat_ids, return_inverse=True)
        self._postings = postings.astype(np.int32)
        dimensions = self._vocab.shape[1]
        self._codes = (
            _encode_sign(self._vocab[self._vocab_ids])
            if self._vocab_ids.size else np.empty((0, (dimensions + 63) // 64), dtype=np.uint64)
        )

        # Hamming distance estimates the angle of each token pair. Use the same
        # score floor as exact MaxSim after taking each query token's best match.
        similarities = np.cos(np.pi * np.arange(dimensions + 1) / dimensions)
        self._score_by_distance = (
            np.maximum(similarities - sim_floor, 0.0) / max(1.0 - sim_floor, 1e-6)
        ).astype(np.float32)

    @property
    def index_bytes(self) -> int:
        """Bytes held by index arrays, excluding the shared L4F7 model."""
        return sum(array.nbytes for array in (
            self._offsets, self._nonempty, self._starts, self._vocab_ids,
            self._postings, self._codes, self._score_by_distance,
        ))

    def search(
        self, query: str, *, k: int = 5, candidate_count: int = 24,
    ) -> list[tuple[int, float]]:
        """Use binary MaxSim to shortlist chunks, then rank them by exact MaxSim."""
        if candidate_count < 1:
            raise ValueError("candidate_count must be positive")
        count = len(self._offsets) - 1
        k = min(k, count)
        if k <= 0:
            return []
        query_ids, weights = self._encoder._maxsim_query(query)
        if not query_ids.size or not self._nonempty.size:
            return [(row, 0.0) for row in range(k)]

        candidates = np.arange(count)
        candidate_count = min(count, max(k, candidate_count))
        vectors = self._vocab[query_ids]
        if candidate_count < count:
            approximate = np.zeros(count, dtype=np.float32)
            for code, weight in zip(_encode_sign(vectors), weights):
                distances = _hamming_distances(self._codes, code)
                nearest = np.minimum.reduceat(distances[self._postings], self._starts)
                approximate[self._nonempty] += self._score_by_distance[nearest] * weight
            candidates = np.argsort(-approximate, kind="stable")[:candidate_count]

        documents = (
            self._vocab_ids[self._postings[self._offsets[row]:self._offsets[row + 1]]]
            for row in candidates
        )
        scores = self._encoder._maxsim_scores_from_token_ids(
            vectors, weights, documents, self._sim_floor,
        )
        order = np.lexsort((candidates, -scores))[:k]
        return [(int(candidates[i]), float(scores[i])) for i in order]
