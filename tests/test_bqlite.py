import numpy as np
import pytest

from l4f7.bqlite import BQLite
from l4f7.field_embedder import ContinuousFieldEmbedder


@pytest.fixture(scope="module")
def model():
    embedder = ContinuousFieldEmbedder()
    embedder.load()
    return embedder


def test_binary_shortlist_preserves_row_mapping_around_empty_chunks(model):
    texts = ["", "apple banana orange", "", "computer network security", "mountain valley"]
    query = "computer network security"
    index = BQLite(model, texts)
    expected = model.maxsim_scores(query, texts)
    assert np.argmax(expected) == 3
    assert index.search(query, k=1, candidate_count=2) == [(3, float(expected[3]))]

    ordered = np.argsort(-expected, kind="stable")
    assert index.search(query, k=len(texts)) == [(int(i), float(expected[i])) for i in ordered]
    assert index.search("", k=2) == [(0, 0.0), (1, 0.0)]


def test_empty_index_and_chunks_without_tokens(model):
    assert BQLite(model, []).search("apple") == []
    assert BQLite(model, ["", ""]).search("apple") == [(0, 0.0), (1, 0.0)]
