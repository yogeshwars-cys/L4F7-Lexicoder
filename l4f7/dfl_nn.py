"""CPU inference for the DFL-NN student checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .field_embedder import ContinuousFieldEmbedder, _l2_normalize

DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent / "assets" / "field" / "dfl-student-nq-pilot.npz"


class DFLNN:
    """Encode text with the DFL semantic fields and the trained student MLP."""

    def __init__(
        self,
        model: ContinuousFieldEmbedder | None = None,
        *,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    ) -> None:
        model = model if model is not None else ContinuousFieldEmbedder()
        with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
            metadata = json.loads(checkpoint["metadata"].item())
            self._input_weights = checkpoint["0.weight"]
            self._input_bias = checkpoint["0.bias"]
            self._output_weights = checkpoint["2.weight"]
            self._output_bias = checkpoint["2.bias"]

        with model.model_path.open("rb") as source:
            model_hash = hashlib.file_digest(source, "sha256").hexdigest()
        if model_hash != metadata["dfl_model_sha256"]:
            raise ValueError("DFL-NN checkpoint was trained with a different DFL model")

        model.load()
        field = model.field_encoder
        if field is None or not field.has_semantic_lexicon:
            raise ValueError("DFL-NN requires a DFL model with a semantic lexicon")
        self._field = field
        self.dim = model.dim

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        features = np.concatenate(self._field.semantic_fields(texts), axis=1)
        hidden = features @ self._input_weights.T + self._input_bias
        hidden *= expit(hidden)
        return _l2_normalize(hidden @ self._output_weights.T + self._output_bias)
