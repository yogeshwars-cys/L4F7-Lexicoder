"""field_embedder.py

Vocab-Distilled Continuous-Field Layer-by-Layer Embedder (Field L4F7) trained on
all-MiniLM-L6-v2 hidden states with 1/n harmonic layer divisions.

Architecture (zero transformer at runtime):
  1. Distilled Whole-Word + WordPiece Semantic Lexicon:
     General English whole words + MiniLM WordPiece subwords distilled from
     all-MiniLM-L6-v2 into compact int8 vectors (projected onto a 192-d semantic
     subspace and reconstructed to 384-d on load) with smooth Zipf/IDF weights.
  2. Dual Continuous Harmonic Field Representation (R^{1024}):
     - Semantic Field Potential: IDF-weighted pooled distilled semantic vector (384-d).
     - Semantic Coordinate Field Phi_sem(x_sem): top-16 semantic coordinates excite
       multi-scale Random Fourier modes so synonyms activate the same continuous
       ridges (384-d).
     - Lexical Coordinate Field Phi_lex(x_lex): words, content bigrams, and
       boundary char 3-grams mapped to continuous torus coordinates [0, 2pi)^8
       for OOV, exact codes, and morphology continuity (256-d).
  3. 6-Layer 1/n Harmonic Cascade:
     Contracts the 1024-d continuous field progressively down to 384-d using 1/n
     divisions (n = 1..6), fitting a ridge operator at each layer against MiniLM's
     layer-n representation and applying a 1/n-scaled residual update along the field.
  4. Token-Field Late Interaction (`maxsim_scores`):
     Thresholded MaxSim over distilled token vectors eliminates long-chunk dilution
     on zero-overlap paraphrases while keeping unanswerable queries near zero.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import hashlib
import math
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

DEFAULT_FIELD_MODEL_PATH = Path(__file__).resolve().parent / "assets" / "field" / "field_embedder.npz"
DEFAULT_DISTILLED_VOCAB_PATH = Path(__file__).resolve().parent / "assets" / "field" / "minilm_distilled_vocab.npz"
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")
_WORD_OR_HYPHEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_WS_RE = re.compile(r"\s+")

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "no",
    "not", "of", "on", "or", "our", "she", "so", "that", "the", "their",
    "them", "there", "they", "this", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "whom", "why", "will", "with", "you", "your",
})


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        n = float(np.linalg.norm(arr))
        return arr / n if n > 1e-12 else arr
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    return arr / norms


def _harmonic_dims(d_start: int, d_end: int, n_layers: int) -> list[int]:
    """Compute progressive 1/n harmonic dimension divisions from d_start down to d_end.

    Step k removes a fraction proportional to 1/k of the remaining span so early
    layers contract broad ambient noise while deeper layers make finer 1/n refinements.
    """
    weights = np.array([1.0 / k for k in range(1, n_layers + 1)], dtype=np.float64)
    cum = np.cumsum(weights) / float(weights.sum())
    dims = []
    for k in range(n_layers):
        if k == n_layers - 1:
            dims.append(int(d_end))
        else:
            raw = d_start - (d_start - d_end) * cum[k]
            d = max(int(d_end), int(round(raw / 16.0) * 16))
            dims.append(d)
    return dims


def _token_coords(token: str, coord_dim: int) -> np.ndarray:
    """Deterministic continuous coordinate x(t) in [0, 2pi)^{coord_dim}."""
    digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=coord_dim * 2).digest()
    u16 = np.frombuffer(digest, dtype=np.uint16).astype(np.float32)
    return (u16 / 65535.0) * (2.0 * np.pi)


def extract_field_terms(text: str) -> list[tuple[str, float]]:
    """Extract (term, weight) pairs: words, content bigrams, and boundary char 3-grams."""
    low = str(text or "").lower()
    collapsed = _WS_RE.sub(" ", low).strip()
    if not collapsed:
        return []
    toks = _TOKEN_RE.findall(low)
    terms: dict[str, float] = {}
    for t, c in Counter(t for t in toks if len(t) >= 2).items():
        terms[f"w:{t}"] = float(c)
    ct = [t for t in toks if len(t) >= 4]
    if len(ct) >= 2:
        for pair, c in Counter(zip(ct, ct[1:])).items():
            terms[f"b:{pair[0]}_{pair[1]}"] = 0.85 * c
    padded = f"<{collapsed}>"
    n_g = len(padded) - 2
    if n_g > 0:
        for g, c in Counter(padded[i : i + 3] for i in range(n_g)).items():
            if g.strip():
                terms[f"g:{g}"] = 0.35 * c
    # Sublinear TF scaling: 1 + log1p(v) using C math.log1p (10x faster than np.log1p scalar)
    _log1p = math.log1p
    return [(k, 1.0 + _log1p(v)) for k, v in terms.items()]


def tokenize_lexicon_ids(
    text: str,
    vocab: dict[str, int],
    *,
    max_tokens: int = 256,
    drop_stopwords: bool = False,
) -> list[int]:
    """Whole-word-first tokenizer with hyphen-part and WordPiece fallback.

    Matches whole English words in `vocab` directly (preserving composed semantics
    for multi-WordPiece words like 'penicillin', 'bedtime', 'preschool', 'year-old'),
    then decomposes hyphenated compounds and falls back to greedy WordPiece subwords.
    """
    ids: list[int] = []
    for raw in _WORD_OR_HYPHEN_RE.findall(str(text or "").lower()):
        if len(ids) >= max_tokens:
            break
        if drop_stopwords and raw in _STOPWORDS:
            continue
        tid = vocab.get(raw)
        if tid is not None:
            ids.append(tid)
            continue
        # Handle hyphenated compounds like "4-year-old" -> try "year-old" and parts
        parts = raw.split("-") if "-" in raw else [raw]
        if len(parts) >= 2:
            # Check adjacent hyphen pairs (e.g. "year-old" in "4-year-old")
            matched_pair = False
            for i in range(len(parts) - 1):
                pair = f"{parts[i]}-{parts[i + 1]}"
                ptid = vocab.get(pair)
                if ptid is not None and len(ids) < max_tokens:
                    ids.append(ptid)
                    matched_pair = True
            if matched_pair:
                # Also emit any informative non-stopword parts not covered
                for p in parts:
                    if len(p) >= 2 and not (drop_stopwords and p in _STOPWORDS):
                        pid = vocab.get(p)
                        if pid is not None and len(ids) < max_tokens:
                            ids.append(pid)
                continue
        for word in parts:
            if not word or (drop_stopwords and word in _STOPWORDS):
                continue
            wid = vocab.get(word)
            if wid is not None:
                ids.append(wid)
                continue
            start = 0
            n = len(word)
            while start < n and len(ids) < max_tokens:
                end = n
                found_id = None
                while start < end:
                    sub = word[start:end] if start == 0 else "##" + word[start:end]
                    stid = vocab.get(sub)
                    if stid is not None:
                        found_id = stid
                        break
                    end -= 1
                if found_id is None:
                    break
                ids.append(found_id)
                start = end
    return ids


class ContinuousFieldEncoder:
    """Maps text to a continuous multi-scale semantic + lexical field vector in R^{D_0}."""

    def __init__(
        self,
        omega: np.ndarray,           # (coord_dim, n_freq) float32 lexical hash frequencies
        phase: np.ndarray,           # (n_freq,) float32 lexical phases
        idf_table: np.ndarray,       # (idf_slots,) float32 smooth IDF lookup
        *,
        vocab_E: np.ndarray | None = None,      # (V, 384) float32 unit-norm distilled vectors
        vocab_w: np.ndarray | None = None,      # (V,) float32 Zipf/IDF weights
        vocab_map: dict[str, int] | None = None,
        sem_basis: np.ndarray | None = None,    # (384, sem_coord_dim) float32
        sem_omega: np.ndarray | None = None,    # (sem_coord_dim, sem_n_freq) float32
        sem_phase: np.ndarray | None = None,    # (sem_n_freq,) float32
        channel_weights: tuple[float, float, float] = (0.55, 0.25, 0.20),
    ):
        self.omega = np.ascontiguousarray(omega, dtype=np.float32)
        self.phase = np.ascontiguousarray(phase, dtype=np.float32)
        self.idf_table = np.ascontiguousarray(idf_table, dtype=np.float32)
        self.coord_dim = int(self.omega.shape[0])
        self.n_freq = int(self.omega.shape[1])
        self.lex_field_dim = self.n_freq * 2

        self.vocab_E = None if vocab_E is None else np.ascontiguousarray(vocab_E, dtype=np.float32)
        self.vocab_w = None if vocab_w is None else np.ascontiguousarray(vocab_w, dtype=np.float32)
        self.vocab_map: dict[str, int] = vocab_map or {}
        self.sem_basis = None if sem_basis is None else np.ascontiguousarray(sem_basis, dtype=np.float32)
        self.sem_omega = None if sem_omega is None else np.ascontiguousarray(sem_omega, dtype=np.float32)
        self.sem_phase = None if sem_phase is None else np.ascontiguousarray(sem_phase, dtype=np.float32)
        self.channel_weights = tuple(float(x) for x in channel_weights)

        if self.has_semantic_lexicon:
            assert self.vocab_E is not None and self.sem_omega is not None and self.sem_phase is not None
            self.sem_dim = int(self.vocab_E.shape[1])
            self.sem_field_dim = int(self.sem_omega.shape[1]) * 2
            self.field_dim = self.sem_dim + self.sem_field_dim + self.lex_field_dim
            # Precompute semantic Fourier field modes [cos, sin] once at load time
            # so runtime encoding is a pure BLAS lookup-dot with zero trig calls.
            assert self.sem_basis is not None
            self._vocab_coords = np.ascontiguousarray(self.vocab_E @ self.sem_basis, dtype=np.float32)
            sproj = self._vocab_coords @ self.sem_omega + self.sem_phase[None, :]
            self._vocab_sem_field: np.ndarray | None = np.ascontiguousarray(
                np.concatenate([np.cos(sproj), np.sin(sproj)], axis=1),
                dtype=np.float32,
            )
        else:
            self.sem_dim = 0
            self.sem_field_dim = 0
            self.field_dim = self.lex_field_dim
            self._vocab_coords = None
            self._vocab_sem_field = None

        self._coord_cache: dict[str, tuple[np.ndarray, float]] = {}
        # Contiguous cache of IDF-scaled lexical Fourier vectors for single-CSR BLAS matmul
        self._lex_id: dict[str, int] = {}
        self._lex_mat: np.ndarray = np.empty((0, self.lex_field_dim), dtype=np.float32)

    @property
    def has_semantic_lexicon(self) -> bool:
        return (
            self.vocab_E is not None
            and self.vocab_w is not None
            and len(self.vocab_map) > 0
            and self.sem_basis is not None
            and self.sem_omega is not None
            and self.sem_phase is not None
        )

    @classmethod
    def create_random(
        cls,
        *,
        field_dim: int = 1024,
        coord_dim: int = 8,
        idf_slots: int = 16384,
        seed: int = 20261127,
        vocab_E: np.ndarray | None = None,
        vocab_w: np.ndarray | None = None,
        vocab_map: dict[str, int] | None = None,
        sem_basis: np.ndarray | None = None,
        sem_field_dim: int = 384,
        lex_field_dim: int = 256,
    ) -> "ContinuousFieldEncoder":
        rng = np.random.default_rng(seed)
        if vocab_E is not None and vocab_w is not None and vocab_map and sem_basis is not None:
            assert lex_field_dim % 2 == 0 and sem_field_dim % 2 == 0
            n_lex_freq = lex_field_dim // 2
            lex_scales = np.concatenate([
                np.full(n_lex_freq // 3, 0.6, dtype=np.float32),
                np.full(n_lex_freq // 3, 1.4, dtype=np.float32),
                np.full(n_lex_freq - 2 * (n_lex_freq // 3), 2.8, dtype=np.float32),
            ])
            omega = (rng.standard_normal((coord_dim, n_lex_freq)).astype(np.float32)) * lex_scales[None, :]
            phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_lex_freq,)).astype(np.float32)

            sem_coord_dim = int(sem_basis.shape[1])
            n_sem_freq = sem_field_dim // 2
            sem_scales = np.concatenate([
                np.full(n_sem_freq // 3, 0.8, dtype=np.float32),
                np.full(n_sem_freq // 3, 1.8, dtype=np.float32),
                np.full(n_sem_freq - 2 * (n_sem_freq // 3), 3.2, dtype=np.float32),
            ])
            sem_omega = (rng.standard_normal((sem_coord_dim, n_sem_freq)).astype(np.float32)) * sem_scales[None, :]
            sem_phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_sem_freq,)).astype(np.float32)
            idf_table = np.ones((idf_slots,), dtype=np.float32)
            return cls(
                omega, phase, idf_table,
                vocab_E=vocab_E,
                vocab_w=vocab_w,
                vocab_map=vocab_map,
                sem_basis=sem_basis,
                sem_omega=sem_omega,
                sem_phase=sem_phase,
            )

        assert field_dim % 2 == 0
        n_freq = field_dim // 2
        scales = np.concatenate([
            np.full(n_freq // 3, 0.6, dtype=np.float32),
            np.full(n_freq // 3, 1.4, dtype=np.float32),
            np.full(n_freq - 2 * (n_freq // 3), 2.8, dtype=np.float32),
        ])
        omega = (rng.standard_normal((coord_dim, n_freq)).astype(np.float32)) * scales[None, :]
        phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_freq,)).astype(np.float32)
        idf_table = np.ones((idf_slots,), dtype=np.float32)
        return cls(omega, phase, idf_table)

    def _term_coord_and_idf(self, term: str) -> tuple[np.ndarray, float]:
        cached = self._coord_cache.get(term)
        if cached is not None:
            return cached
        coord = _token_coords(term, self.coord_dim)
        slot = int.from_bytes(hashlib.blake2b(term.encode("utf-8", errors="ignore"), digest_size=4).digest(), "little") % len(self.idf_table)
        amp = float(self.idf_table[slot])
        if len(self._coord_cache) < 65536:
            self._coord_cache[term] = (coord, amp)
        return coord, amp

    def _populate_lex_cache(self, missing_terms: list[str]) -> None:
        if not missing_terms:
            return
        n_miss = len(missing_terms)
        coords = np.empty((n_miss, self.coord_dim), dtype=np.float32)
        idfs = np.empty((n_miss,), dtype=np.float32)
        idf_len = len(self.idf_table)
        idf_tbl = self.idf_table
        cdim = self.coord_dim
        for i, term in enumerate(missing_terms):
            raw_b = term.encode("utf-8", errors="ignore")
            digest = hashlib.blake2b(raw_b, digest_size=cdim * 2).digest()
            coords[i] = (np.frombuffer(digest, dtype=np.uint16).astype(np.float32) / 65535.0) * (2.0 * np.pi)
            slot = int.from_bytes(hashlib.blake2b(raw_b, digest_size=4).digest(), "little") % idf_len
            idfs[i] = float(idf_tbl[slot])
        proj = coords @ self.omega + self.phase[None, :]
        vecs = np.concatenate([np.cos(proj), np.sin(proj)], axis=1).astype(np.float32)
        vecs *= idfs[:, None]
        if len(self._lex_id) + n_miss > 65536:
            self._lex_id.clear()
            self._lex_mat = np.empty((0, self.lex_field_dim), dtype=np.float32)
        base = len(self._lex_id)
        for i, term in enumerate(missing_terms):
            self._lex_id[term] = base + i
        self._lex_mat = np.vstack([self._lex_mat, vecs]) if base > 0 else vecs

    def _encode_lex_field_one(self, text: str) -> np.ndarray:
        terms = extract_field_terms(text)
        if not terms:
            return np.zeros((self.lex_field_dim,), dtype=np.float32)
        lex_id = self._lex_id
        missing = [t for t, _ in terms if t not in lex_id]
        if missing:
            self._populate_lex_cache(missing)
        idx = np.fromiter((lex_id[t] for t, _ in terms), dtype=np.int32, count=len(terms))
        w = np.fromiter((tf_w for _, tf_w in terms), dtype=np.float32, count=len(terms))
        return _l2_normalize(w @ self._lex_mat[idx])

    def encode_field_one(self, text: str) -> np.ndarray:
        return self.encode_field_batch([text])[0]

    def encode_field_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.field_dim), dtype=np.float32)
        n_docs = len(texts)
        lex_id = self._lex_id
        per_doc_terms = [extract_field_terms(t) for t in texts]
        missing_set: set[str] = set()
        for terms in per_doc_terms:
            for term, _ in terms:
                if term not in lex_id:
                    missing_set.add(term)
        if missing_set:
            self._populate_lex_cache(list(missing_set))

        # Single sparse CSR @ dense BLAS matmul for ALL lexical field vectors in the batch
        cols_l: list[int] = []
        vals_l: list[float] = []
        ptr_l = [0]
        for terms in per_doc_terms:
            for term, tf_w in terms:
                cols_l.append(lex_id[term])
                vals_l.append(tf_w)
            ptr_l.append(len(cols_l))

        if cols_l:
            W_lex = sparse.csr_matrix(
                (np.asarray(vals_l, dtype=np.float32), np.asarray(cols_l, dtype=np.int32), np.asarray(ptr_l, dtype=np.int32)),
                shape=(n_docs, len(lex_id)),
            )
            lex_fields = _l2_normalize(np.asarray(W_lex @ self._lex_mat, dtype=np.float32))
        else:
            lex_fields = np.zeros((n_docs, self.lex_field_dim), dtype=np.float32)

        if not self.has_semantic_lexicon:
            return lex_fields

        sem_pots, sem_fields = self.semantic_fields(texts)
        s1, s2, s3 = (float(np.sqrt(x)) for x in self.channel_weights)
        out = np.concatenate([s1 * sem_pots, s2 * sem_fields, s3 * lex_fields], axis=1).astype(np.float32)
        return _l2_normalize(out)

    def semantic_fields(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Pool and normalize the two semantic channels used by DFL and DFL-NN."""
        if not self.has_semantic_lexicon:
            raise ValueError("Semantic pooling requires a DFL model with a semantic lexicon")
        assert self.vocab_E is not None and self.vocab_w is not None and self._vocab_sem_field is not None
        n_docs = len(texts)
        vocab_map = self.vocab_map
        vocab_w = self.vocab_w
        # Single sparse CSR @ dense BLAS matmul for BOTH sem_pot and sem_field
        cols_s: list[int] = []
        vals_s: list[float] = []
        ptr_s = [0]
        _log = math.log
        for t in texts:
            ids = tokenize_lexicon_ids(t, vocab_map)
            if ids:
                cnt = Counter(ids)
                for tid, c in cnt.items():
                    cols_s.append(tid)
                    vals_s.append(float(vocab_w[tid]) * (1.0 + _log(c)))
            ptr_s.append(len(cols_s))

        if cols_s:
            W_sem = sparse.csr_matrix(
                (np.asarray(vals_s, dtype=np.float32), np.asarray(cols_s, dtype=np.int32), np.asarray(ptr_s, dtype=np.int32)),
                shape=(n_docs, len(vocab_w)),
            )
            sem_pots = _l2_normalize(np.asarray(W_sem @ self.vocab_E, dtype=np.float32))
            sem_fields = _l2_normalize(np.asarray(W_sem @ self._vocab_sem_field, dtype=np.float32))
        else:
            sem_pots = np.zeros((n_docs, self.sem_dim), dtype=np.float32)
            sem_fields = np.zeros((n_docs, self.sem_field_dim), dtype=np.float32)

        return sem_pots, sem_fields

    def maxsim_scores(
        self,
        query: str,
        texts: list[str],
        *,
        sim_floor: float = 0.28,
    ) -> np.ndarray:
        """Thresholded token-level semantic-field MaxSim over distilled lexicon vectors.

        Eliminates long-chunk dilution on zero-overlap paraphrases while suppressing
        background noise below `sim_floor` to preserve clean abstention gaps.
        """
        if not texts or not self.has_semantic_lexicon:
            return np.zeros((len(texts),), dtype=np.float32)
        assert self.vocab_E is not None
        query_ids, weights = self._maxsim_query(query)
        if not query_ids.size:
            return np.zeros((len(texts),), dtype=np.float32)
        return self._maxsim_scores_from_token_ids(
            self.vocab_E[query_ids], weights,
            (self._maxsim_token_ids(text) for text in texts), sim_floor,
        )

    def _maxsim_token_ids(self, text: str, *, query: bool = False) -> np.ndarray:
        ids = tokenize_lexicon_ids(text, self.vocab_map, drop_stopwords=True)
        if query and not ids:
            ids = tokenize_lexicon_ids(text, self.vocab_map, drop_stopwords=False)
        return np.unique(np.asarray(ids, dtype=np.int32))

    def _maxsim_query(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        assert self.vocab_w is not None
        ids = self._maxsim_token_ids(query, query=True)
        weights = np.maximum(self.vocab_w[ids], 0.15)
        return ids, weights / (float(weights.sum()) + 1e-9)

    def _maxsim_scores_from_token_ids(
        self,
        query_vectors: np.ndarray,
        weights: np.ndarray,
        documents: Iterable[np.ndarray],
        sim_floor: float,
    ) -> np.ndarray:
        assert self.vocab_E is not None
        inv_span = 1.0 / max(1.0 - sim_floor, 1e-6)
        scores = []
        for ids in documents:
            if not ids.size:
                scores.append(0.0)
                continue
            document_vectors = self.vocab_E[ids]
            max_s = (query_vectors @ document_vectors.T).max(axis=1)
            # Soft threshold: ignore unrelated background cosines <= sim_floor
            gated = np.maximum(max_s - sim_floor, 0.0) * inv_span
            scores.append(float((gated * weights).sum()))
        return np.asarray(scores, dtype=np.float32)


class ContinuousFieldEmbedder:
    """Layer-by-layer 1/n-division Field L4F7 embedder aligned to MiniLM layers 1..6."""

    def __init__(self, model_path: Path = DEFAULT_FIELD_MODEL_PATH):
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self.field_encoder: ContinuousFieldEncoder | None = None
        self.layer_dims: list[int] = []
        self.divisors: list[float] = []
        self._P: list[np.ndarray] = []
        self._W: list[np.ndarray] = []
        self._b: list[np.ndarray] = []
        self.layer_metrics: list[dict[str, float]] = []
        self.dim = 384

    @property
    def is_loaded(self) -> bool:
        return self.field_encoder is not None and len(self._W) > 0

    def load(self) -> None:
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Continuous field model not found: {self.model_path}")
            z = np.load(self.model_path, allow_pickle=False)
            vocab_E = None
            vocab_w = None
            vocab_map = None
            sem_basis = None
            sem_omega = None
            sem_phase = None

            if "vocab_q" in z and "vocab_scales" in z and "vocab_tokens" in z:
                vq = z["vocab_q"].astype(np.float32)
                vs = z["vocab_scales"].astype(np.float32)
                E_low = (vq / 127.0) * vs[:, None]
                if "vocab_proj" in z:
                    vproj = z["vocab_proj"].astype(np.float32)  # (rank, 384)
                    vocab_E = _l2_normalize(E_low @ vproj)
                else:
                    vocab_E = _l2_normalize(E_low)
                vocab_w = z["vocab_w"].astype(np.float32)
                vocab_map = {str(tok): idx for idx, tok in enumerate(z["vocab_tokens"].tolist()) if tok}
                sem_basis = z["sem_basis"].astype(np.float32)
                sem_omega = z["sem_omega"].astype(np.float32)
                sem_phase = z["sem_phase"].astype(np.float32)

            cw = tuple(float(x) for x in z["channel_weights"].tolist()) if "channel_weights" in z else (0.55, 0.25, 0.20)
            self.field_encoder = ContinuousFieldEncoder(
                omega=z["omega"].astype(np.float32),
                phase=z["phase"].astype(np.float32),
                idf_table=z["idf_table"].astype(np.float32),
                vocab_E=vocab_E,
                vocab_w=vocab_w,
                vocab_map=vocab_map,
                sem_basis=sem_basis,
                sem_omega=sem_omega,
                sem_phase=sem_phase,
                channel_weights=cw,
            )
            self.layer_dims = [int(x) for x in z["layer_dims"].tolist()]
            self.divisors = [float(x) for x in z["divisors"].tolist()]
            n_layers = len(self.layer_dims)
            self._P = [np.ascontiguousarray(z[f"P_{i}"].astype(np.float32)) for i in range(n_layers)]
            self._W = [np.ascontiguousarray(z[f"W_{i}"].astype(np.float32)) for i in range(n_layers)]
            self._b = [np.ascontiguousarray(z[f"b_{i}"].astype(np.float32)) for i in range(n_layers)]
            self.dim = int(self._b[-1].shape[0])

    def forward_layers(self, texts: list[str]) -> tuple[np.ndarray, list[np.ndarray]]:
        """Run the full 1/n layer-by-layer cascade, returning (final_384, [layer_1..L_384])."""
        if not self.is_loaded:
            self.load()
        assert self.field_encoder is not None
        if not texts:
            empty = np.zeros((0, self.dim), dtype=np.float32)
            return empty, [empty for _ in self._W]

        h = self.field_encoder.encode_field_batch(texts)
        sem_est = np.zeros((len(texts), self.dim), dtype=np.float32)
        trajectory: list[np.ndarray] = []

        for n_idx in range(len(self._W)):
            h_next = _l2_normalize(h @ self._P[n_idx])
            feat = h_next if n_idx == 0 else np.concatenate([h_next, sem_est], axis=1)
            delta = feat @ self._W[n_idx] + self._b[n_idx]
            step = self.divisors[n_idx]
            if n_idx == 0:
                sem_est = _l2_normalize(delta)
            else:
                sem_est = _l2_normalize(sem_est + step * delta)
            trajectory.append(sem_est)
            h = h_next

        return sem_est.astype(np.float32), trajectory

    def embed(self, text: str) -> np.ndarray:
        vecs, _ = self.forward_layers([text])
        return vecs[0]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        vecs, _ = self.forward_layers(texts)
        return vecs

    def maxsim_scores(self, query: str, texts: list[str], *, sim_floor: float = 0.28) -> np.ndarray:
        if not self.is_loaded:
            self.load()
        assert self.field_encoder is not None
        return self.field_encoder.maxsim_scores(query, texts, sim_floor=sim_floor)

    def compare_ridges(self, texts: list[str]) -> dict[str, Any]:
        """Compare layer-by-layer ridge outputs along the continuous field for `texts`."""
        _, traj = self.forward_layers(texts)
        if not traj or len(texts) == 0:
            return {"layers": 0, "consecutive_cosine": [], "layer_to_final_cosine": []}
        final = traj[-1]
        consec = []
        to_final = []
        for i in range(len(traj)):
            to_final.append(round(float((traj[i] * final).sum(axis=1).mean()), 4))
            if i > 0:
                consec.append(round(float((traj[i - 1] * traj[i]).sum(axis=1).mean()), 4))
        return {
            "layers": len(traj),
            "layer_dims": list(self.layer_dims),
            "divisors": [round(d, 4) for d in self.divisors],
            "consecutive_cosine": consec,
            "layer_to_final_cosine": to_final,
        }


class DistilledVocabEncoder:
    """Backwards-compatible static 384-d distilled MiniLM vocab encoder."""

    def __init__(self, model_path: Path = DEFAULT_DISTILLED_VOCAB_PATH):
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self._E: np.ndarray | None = None
        self._zipf: np.ndarray | None = None
        self._vocab: dict[str, int] = {}
        self.dim = 384

    @property
    def is_loaded(self) -> bool:
        return self._E is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            if not self.model_path.is_file():
                raise FileNotFoundError(f"Distilled vocab weights not found: {self.model_path}")
            z = np.load(self.model_path, allow_pickle=False)
            E_q = z["E_q"].astype(np.float32)
            scales = z["scales"].astype(np.float32)
            self._E = np.ascontiguousarray((E_q / 127.0) * scales[:, None])
            self._zipf = np.ascontiguousarray(z["zipf_w"].astype(np.float32))
            self._vocab = {str(tok): idx for idx, tok in enumerate(z["vocab"].tolist()) if tok}
            self.dim = int(self._E.shape[1])

    def _wordpiece_ids(self, text: str, max_tokens: int = 256) -> list[int]:
        return tokenize_lexicon_ids(text, self._vocab, max_tokens=max_tokens)

    def embed(self, text: str) -> np.ndarray:
        if not self.is_loaded:
            self.load()
        assert self._E is not None and self._zipf is not None
        ids = self._wordpiece_ids(text)
        if not ids:
            return np.zeros((self.dim,), dtype=np.float32)
        w = self._zipf[ids]
        v = (self._E[ids] * w[:, None]).sum(axis=0)
        return _l2_normalize(v).astype(np.float32, copy=False)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not self.is_loaded:
            self.load()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i] = self.embed(t)
        return out

    def maxsim_scores(self, query: str, texts: list[str]) -> np.ndarray:
        if not self.is_loaded:
            self.load()
        assert self._E is not None and self._zipf is not None
        if not texts:
            return np.zeros((0,), dtype=np.float32)
        E_unit = _l2_normalize(self._E)
        qids = [i for i in self._wordpiece_ids(query) if self._zipf[i] > 0.5]
        if not qids:
            return np.zeros((len(texts),), dtype=np.float32)
        Q = E_unit[qids]
        qw = self._zipf[qids]
        qw = qw / (float(qw.sum()) + 1e-9)
        scores = np.zeros((len(texts),), dtype=np.float32)
        for idx, doc in enumerate(texts):
            dids = [i for i in set(self._wordpiece_ids(doc)) if self._zipf[i] > 0.5]
            if not dids:
                continue
            D = E_unit[dids]
            max_s = (Q @ D.T).max(axis=1)
            scores[idx] = float((max_s * qw).sum())
        return scores
