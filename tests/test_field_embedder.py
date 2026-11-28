"""Tests for the Continuous-Field 1/n Layer-by-Layer MiniLM Embedder."""

from __future__ import annotations

import numpy as np

from l4f7.dfl_nn import DFLNN
from l4f7.field_embedder import ContinuousFieldEmbedder, DistilledVocabEncoder, _harmonic_dims


def test_harmonic_1_over_n_dimension_schedule():
    dims = _harmonic_dims(1024, 384, 6)
    assert len(dims) == 6
    assert dims[-1] == 384
    assert all(dims[i] >= dims[i + 1] for i in range(len(dims) - 1))


def test_continuous_field_embedder_loads_and_compares_ridges():
    fe = ContinuousFieldEmbedder()
    fe.load()
    assert fe.is_loaded is True
    assert len(fe.layer_dims) == 6
    assert abs(fe.divisors[0] - 1.0) < 1e-6
    assert abs(fe.divisors[5] - (1.0 / 6.0)) < 1e-6

    samples = [
        "Meera Raghunathan works at Halcyon Freight in Bengaluru.",
        "Annual base salary is INR 34,80,000.",
    ]
    final, traj = fe.forward_layers(samples)
    assert final.shape == (2, 384)
    assert len(traj) == 6
    assert abs(float(np.linalg.norm(final[0])) - 1.0) < 1e-4

    cmp = fe.compare_ridges(samples)
    assert cmp["layers"] == 6
    assert len(cmp["consecutive_cosine"]) == 5
    assert abs(cmp["layer_to_final_cosine"][-1] - 1.0) < 1e-3

    np.testing.assert_allclose(fe.embed(samples[0]), final[0], rtol=1e-4, atol=2e-6)


def test_distilled_minilm_vocab_encoder_zero_transformer():
    model = DistilledVocabEncoder()
    vecs = model.embed_batch([
        "Meera Raghunathan works at Halcyon Freight in Bengaluru.",
        "Operations manager at Halcyon Freight in Bengaluru.",
    ])
    assert vecs.shape == (2, 384)
    assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-4
    assert float(vecs[0] @ vecs[1]) > 0.50


def test_dfl_nn_loads_checkpoint_and_embeds_text():
    model = DFLNN()
    texts = ["Computer network security", "Mountain valley", ""]
    vectors = model.embed_batch(texts)
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(model.embed(texts[0]), vectors[0], atol=1e-6)
    assert not np.allclose(vectors[0], vectors[1])
    assert model.embed_batch([]).shape == (0, 384)
