# L4F7 DFL (BQLite) benchmarks

These measurements cover [L4F7 DFL, DFL-NN, and BQLite](../README.md). DFL-NN generates dense vectors for ingest. BQLite uses the shared DFL token lexicon and exact MaxSim for the final ranking.

## BQLite retrieval

The [Meera](fixtures/meera/answer_key.json) and [Policy](fixtures/policy/ground_truth.json) fixture contains 129 chunks and 45 queries, including three unanswerable questions. Needle hits use annotated chunks. Policy hits use annotated source documents. H@k counts questions with a relevant result in the top k. Timings stop at ranked results.

| Retrieval path | Query p50 / p95 | Meera H@1 / H@5 | Policy H@1 / H@5 |
|---|---:|---:|---:|
| Original MaxSim | 132.9 / 166.2 ms | 20/25 · 24/25 | 15/17 · 17/17 |
| Indexed exact MaxSim | 43.3 / 57.4 ms | 20/25 · 24/25 | 15/17 · 17/17 |
| **BQLite, binary top 24 + exact MaxSim** | **18.2 / 24.8 ms** | **20/25 · 24/25** | **15/17 · 17/17** |

With NumPy, BQLite ran **2.4× faster at p50** than indexed exact MaxSim and matched its ordered top five on **43/45** queries. The index built in **23.5 ms** with the model loaded and used **150.4 KiB**, excluding the shared model.

## Dense embedding and the DFL-NN student

| NQ 100K embedding | Time | Measurement |
|---|---:|---|
| Original DFL, four CPU workers | 206 s | Full corpus |
| **DFL-NN, RTX 3050 Laptop GPU** | **31.8 s** | Full corpus |
| FP32 MiniLM, RTX 3050 Laptop GPU | ~230 s | Extrapolated from 4,096 passages |
| FP32 MiniLM, four CPU threads | ~8,515 s | Extrapolated from 512 passages |

The table measures embedding with the model loaded.

The exact CUDA port reached **350 passages/s** versus **160 passages/s** for one CPU worker on 4,096 passages. The ordered top ten matched on **64/64** queries. The student has **295,552** trainable parameters and a **1.10 MB** checkpoint. Packaging it with the shared token assets would take about **14.8 MB**, versus **21.3 MB** for original DFL. On one laptop CPU worker, the student embedded fixture chunks in **0.25 ms/chunk** versus **2.18 ms/chunk** for original DFL.

| Dense retrieval on 4,096 held-out NQ passages, 64 queries | Passages/s | H@1 | H@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| CUDA DFL teacher | 337 | 35/64 | 53/64 | 0.654 |
| CUDA DFL-NN | 2,941 | 36/64 | 54/64 | 0.666 |
| Cached MiniLM vectors | — | 61/64 | 64/64 | 0.977 |

The student was trained on 12,288 NQ passages and 1,024 questions. With exact cosine and the same 64 held-out questions over **87,712 passages outside student training**, DFL-NN reached **35/64 H@10 and 0.394 nDCG@10** versus **63/64 and 0.798** for cached MiniLM.

## NQ 1M scale check

All paths searched the same million passages and 64 sampled questions.

| Retrieval path | Search time | H@10 | nDCG@10 |
|---|---:|---:|---:|
| DFL + BQLite, raw query | 3.45 s p50 / 5.86 s p95 | 29/64 | 0.311 |
| Cached MiniLM + exact cosine | 4.44 s for the batch of 64 | 47/64 | 0.490 |

The streaming BQLite index built in **279 s** and held **208 MiB** of index arrays. Its binary pass scanned **47.9 million postings per query token**, about **240 million lookups** at the median query length.

## Reproduce the desktop pilots

Run from the repository root. The BQLite command uses the included fixtures. The two CUDA commands need CUDA-enabled PyTorch, `threadpoolctl`, and a local BEIR Natural Questions cache. The cache is a JSON object with `corpus` (an array of objects with `title` and `text`), `corpus_ids` (matching row IDs), `query_ids`, `queries` (query ID to text), and `qrels` (query ID to relevant corpus IDs). The student pilot uses 12,288 training passages, 1,024 training queries, 4,096 held-out passages, and 64 held-out queries.

```powershell
python -m benchmarks.bench_bqlite --candidate-count 24 --repeats 4
python -m benchmarks.bench_dfl_cuda --corpus path/to/data.json --passages 4096 --repeats 2
python -m benchmarks.bench_dfl_student --corpus path/to/data.json
```

Pass `--checkpoint` with a fresh path to save the trained student. The saved pilot checkpoint is bundled for CPU inference with `DFLNN`.
