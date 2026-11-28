"""Compare stock DFL and its experimental CUDA backend on cached NQ passages."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from l4f7.dfl_cuda import CudaDFL
from l4f7.field_embedder import ContinuousFieldEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="Path to a cached BEIR NQ corpus JSON")
    parser.add_argument("--passages", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    data = json.loads(args.corpus.read_text(encoding="utf-8"))
    if not 10 <= args.passages <= len(data["corpus"]) or min(args.batch, args.repeats) < 1:
        parser.error("use 10 to corpus-size passages, a positive batch size, and positive repeats")
    rng = random.Random(42)
    sample = rng.sample(data["corpus"], args.passages)
    texts = [f'{doc.get("title") or ""} {doc.get("text") or ""}'.strip() for doc in sample]
    qids = rng.sample(data["query_ids"], min(64, len(data["query_ids"])))
    queries = [data["queries"][qid] for qid in qids]
    del data, sample

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ContinuousFieldEmbedder()
    model.load()
    gpu = CudaDFL(model)
    field = model.field_encoder
    assert field is not None

    def reset() -> None:
        field._lex_id.clear()
        field._lex_mat = np.empty((0, field.lex_field_dim), dtype=np.float32)

    def cpu_encode(batch: list[str]) -> np.ndarray:
        if len(field._lex_id) > 36_000:
            reset()
        try:
            return model.embed_batch(batch)
        except KeyError:
            reset()
            return model.embed_batch(batch)

    methods: dict[str, Callable[[list[str]], np.ndarray]] = {
        "CPU": cpu_encode,
        "CUDA": gpu.embed_batch,
    }
    print(f"{torch.cuda.get_device_name()} | {len(texts)} passages | {len(queries)} queries | batch {args.batch}", flush=True)
    for encode in methods.values():
        encode(texts[:min(64, len(texts))])

    elapsed: dict[str, list[float]] = {name: [] for name in methods}
    vectors = {}
    for repeat in range(args.repeats):
        names = list(methods) if repeat % 2 == 0 else list(reversed(methods))
        for name in names:
            encode = methods[name]
            started = perf_counter()
            vectors[name] = np.concatenate([encode(texts[i:i + args.batch]) for i in range(0, len(texts), args.batch)])
            elapsed[name].append(perf_counter() - started)
            print(f"{name} pass {repeat + 1} | {elapsed[name][-1]:.3f} s", flush=True)

    for name, times in elapsed.items():
        rate = len(texts) * len(times) / sum(times)
        print(f"{name} | {rate:.1f} passages/s | {100_000 / rate:.1f} s per 100K at this rate")

    cpu, cuda = vectors["CPU"], vectors["CUDA"]
    a, b = cpu.astype(np.float64), cuda.astype(np.float64)
    cosine = np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    cpu_scores = cpu_encode(queries) @ cpu.T
    cuda_scores = gpu.embed_batch(queries) @ cuda.T
    cpu_top = np.argsort(-cpu_scores, axis=1, kind="stable")[:, :10]
    cuda_top = np.argsort(-cuda_scores, axis=1, kind="stable")[:, :10]
    print(f"Minimum vector cosine {cosine.min():.12f} | max coordinate delta {np.max(np.abs(cpu - cuda)):.3g}")
    print(f"Identical ordered top ten {np.all(cpu_top == cuda_top, axis=1).sum()}/{len(queries)}")
    assert float(cosine.min()) > 0.99999
    assert np.isfinite(cuda_scores).all()

    # Force lexical rollovers and exercise an empty string on the same model.
    small = CudaDFL(model, cache_rows=16)
    for texts_to_check in ([""], texts[:2], texts[2:4], texts[:2]):
        np.testing.assert_allclose(small.embed_batch(texts_to_check), cpu_encode(texts_to_check), rtol=1e-3, atol=2e-5)
    assert small.embed_batch([]).shape == (0, model.dim)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
