"""Experimental FP32 CUDA backend for the continuous-field DFL encoder."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Iterable

import numpy as np
import torch

from .field_embedder import ContinuousFieldEmbedder, extract_field_terms, tokenize_lexicon_ids


def _unit(rows: torch.Tensor) -> torch.Tensor:
    return rows / torch.linalg.vector_norm(rows, dim=1, keepdim=True).clamp_min(1e-12)


class CudaDFL:
    """Run the numerical stages on CUDA and reuse DFL's CPU text parsing."""

    def __init__(self, model: ContinuousFieldEmbedder, *, cache_rows: int = 65_536):
        if not torch.cuda.is_available():
            raise RuntimeError("CudaDFL requires PyTorch with an available CUDA device")
        if cache_rows < 1:
            raise ValueError("cache_rows must be positive")
        model.load()
        field = model.field_encoder
        if field is None or not field.has_semantic_lexicon:
            raise ValueError("CudaDFL requires a DFL model with a semantic lexicon")
        assert field.vocab_E is not None and field._vocab_sem_field is not None
        assert field.vocab_w is not None
        self._device = torch.device("cuda", torch.cuda.current_device())
        self._field = field
        self._cache_rows = cache_rows
        self.dim = model.dim
        self._lex_ids: dict[str, int] = {}
        self._lex_table = torch.empty(
            (cache_rows, field.lex_field_dim), device=self._device, dtype=torch.float32,
        )
        self._omega = self._to_device(field.omega)
        self._phase = self._to_device(field.phase)
        self._semantic_table = torch.cat(
            [self._to_device(field.vocab_E), self._to_device(field._vocab_sem_field)], dim=1,
        )
        self._layers = [
            (self._to_device(p), self._to_device(w), self._to_device(b), scale)
            for p, w, b, scale in zip(model._P, model._W, model._b, model.divisors)
        ]
        self._channel_scales = tuple(math.sqrt(weight) for weight in field.channel_weights)

    def _to_device(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(device=self._device)

    def _append_lexical_features(self, terms: list[str]) -> None:
        field = self._field
        raw = [term.encode("utf-8", errors="ignore") for term in terms]
        digest_bytes = b"".join(hashlib.blake2b(term, digest_size=2 * field.coord_dim).digest() for term in raw)
        coords = np.frombuffer(digest_bytes, dtype=np.uint16).reshape(-1, field.coord_dim).astype(np.float32)
        coords = (coords / 65535.0) * (2.0 * np.pi)
        slots = np.fromiter((
            int.from_bytes(hashlib.blake2b(term, digest_size=4).digest(), "little") % len(field.idf_table)
            for term in raw
        ), dtype=np.intp, count=len(raw))
        angles = self._to_device(coords) @ self._omega + self._phase
        features = torch.cat((torch.cos(angles), torch.sin(angles)), dim=1)
        features *= self._to_device(field.idf_table[slots])[:, None]
        base = len(self._lex_ids)
        self._lex_table[base:base + len(terms)] = features
        self._lex_ids.update((term, base + row) for row, term in enumerate(terms))

    def _pool(
        self, rows: Iterable[Iterable[tuple[int, float]]], table: torch.Tensor, row_count: int,
    ) -> torch.Tensor:
        offsets = [0]
        columns = []
        values = []
        for row in rows:
            for column, value in row:
                columns.append(column)
                values.append(value)
            offsets.append(len(columns))
        if not values:
            return table.new_zeros((row_count, table.shape[1]))
        weights = torch.sparse_csr_tensor(
            self._to_device(np.asarray(offsets, dtype=np.int32)),
            self._to_device(np.asarray(columns, dtype=np.int32)),
            self._to_device(np.asarray(values, dtype=np.float32)),
            size=(row_count, len(table)),
        )
        return torch.sparse.mm(weights, table)

    def _semantic_fields(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        field = self._field
        assert field.vocab_w is not None
        semantic = (
            ((token, float(field.vocab_w[token]) * (1.0 + math.log(count)))
             for token, count in Counter(tokenize_lexicon_ids(text, field.vocab_map)).items())
            for text in texts
        )
        pooled = self._pool(semantic, self._semantic_table, len(texts))
        potential, modes = pooled.split((field.sem_dim, field.sem_field_dim), dim=1)
        return _unit(potential), _unit(modes)

    def _encode_fields(self, texts: list[str]) -> torch.Tensor:
        field = self._field
        lexical = [extract_field_terms(text) for text in texts]
        required = dict.fromkeys(term for row in lexical for term, _ in row)
        missing = [term for term in required if term not in self._lex_ids]
        if len(self._lex_ids) + len(missing) > self._cache_rows:
            self._lex_ids.clear()
            missing = list(required)
        if len(missing) > len(self._lex_table):
            self._lex_table = self._lex_table.new_empty((len(missing), field.lex_field_dim))
        if missing:
            self._append_lexical_features(missing)
        lexical_rows = (((self._lex_ids[term], weight) for term, weight in row) for row in lexical)
        lex = _unit(self._pool(lexical_rows, self._lex_table[:len(self._lex_ids)], len(texts)))

        sem_potential, sem_field = self._semantic_fields(texts)
        a, b, c = self._channel_scales
        return _unit(torch.cat((a * sem_potential, b * sem_field, c * lex), dim=1))

    @torch.inference_mode()
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        h = self._encode_fields(texts)
        estimate = None
        for p, w, bias, scale in self._layers:
            h = _unit(h @ p)
            features = h if estimate is None else torch.cat((h, estimate), dim=1)
            delta = features @ w + bias
            estimate = _unit(delta if estimate is None else estimate + scale * delta)
        assert estimate is not None
        return estimate.cpu().numpy()

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]
