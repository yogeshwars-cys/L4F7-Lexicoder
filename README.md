# L4F7 DFL, DFL-NN, and BQLite

L4F7 DFL encodes text with a continuous-field model distilled from MiniLM. DFL-NN pools the same semantic token features and uses a 768 → 256 → 384 network for dense embeddings. BQLite packs the DFL token vectors into sign codes, shortlists document chunks by Hamming distance, and reranks them with exact token MaxSim.

The DFL model, distilled token vocabulary, and trained DFL-NN checkpoint are included.

## Run locally

Use Python 3.11 or later. Run these commands from the repository root.

```powershell
python -m pip install numpy scipy
python -m benchmarks.bench_bqlite --candidate-count 24 --repeats 4
```

The BQLite benchmark uses the included fixtures and runs with NumPy. The CUDA parity and DFL-NN training benchmarks require CUDA-enabled PyTorch, `threadpoolctl`, and a cached BEIR Natural Questions corpus. See the [benchmark commands and results](benchmarks/README.md).

## Encode and search

```python
from l4f7.bqlite import BQLite
from l4f7.dfl_nn import DFLNN
from l4f7.field_embedder import ContinuousFieldEmbedder

chunks = ["The network drops its connection.", "The train leaves at dawn."]
query = "How do I troubleshoot network disconnects?"

dfl = ContinuousFieldEmbedder()
dfl_vectors = dfl.embed_batch(chunks)          # (2, 384)
student_vectors = DFLNN(dfl).embed_batch(chunks)  # (2, 384)

index = BQLite(dfl, chunks)
hits = index.search(query, k=1)  # (input row, exact MaxSim score) pairs
```

## Source

| Path | Contents |
|---|---|
| [`l4f7/`](l4f7/) | DFL CPU and CUDA encoders, DFL-NN CPU inference, and BQLite |
| [`l4f7/assets/field/`](l4f7/assets/field/) | DFL weights, distilled vocabulary, and DFL-NN checkpoint trained on NQ |
| [`benchmarks/`](benchmarks/) | Benchmark runners, fixtures, and reported measurements |

For DFL teacher training, see `python -m l4f7.train_field_embedder --help`. That workflow requires PyTorch, Sentence Transformers, and training text supplied with `--sample-docs` or `--documents`.
