"""Distill DFL's dense vectors into a small token-feature MLP and score it on NQ."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from l4f7.dfl_cuda import CudaDFL
from l4f7.field_embedder import ContinuousFieldEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="Path to a cached BEIR NQ corpus JSON")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.checkpoint is not None and args.checkpoint.exists():
        parser.error("checkpoint path already exists")

    data = json.loads(args.corpus.read_text(encoding="utf-8"))
    rng = random.Random(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    query_ids = data["query_ids"]
    eval_ids = [query_ids[i] for i in sorted(rng.sample(range(min(1000, len(query_ids))), 64))]
    held_out = set(eval_ids)
    train_ids = rng.sample([qid for qid in query_ids if qid not in held_out], 1024)
    relevant = {qid: set(data["qrels"][qid]) for qid in eval_ids}
    gold = set().union(*relevant.values())
    corpus_ids = data["corpus_ids"]
    gold_rows = {i for i, cid in enumerate(corpus_ids) if cid in gold}
    assert len(gold_rows) == len(gold)
    distractor_count = 4096 - len(gold_rows)
    selected = rng.sample(
        [i for i in range(len(corpus_ids)) if i not in gold_rows], distractor_count + 12288,
    )
    eval_rows = sorted(gold_rows.union(selected[:distractor_count]))

    def text(row: int) -> str:
        item = data["corpus"][row]
        return f'{item.get("title") or ""} {item.get("text") or ""}'.strip()

    train_texts = [text(i) for i in selected[distractor_count:]] + [data["queries"][qid] for qid in train_ids]
    eval_texts = [text(i) for i in eval_rows]
    eval_queries = [data["queries"][qid] for qid in eval_ids]
    eval_corpus_ids = [corpus_ids[i] for i in eval_rows]
    del data, corpus_ids

    model = ContinuousFieldEmbedder()
    teacher = CudaDFL(model)

    def token_features(batch: list[str]) -> torch.Tensor:
        return torch.cat(teacher._semantic_fields(batch), dim=1)

    inputs, outputs = [], []
    with torch.inference_mode():
        for start in range(0, len(train_texts), 512):
            batch = train_texts[start:start + 512]
            inputs.append(token_features(batch))
            outputs.append(torch.from_numpy(teacher.embed_batch(batch)).cuda())
            if len(inputs) % 8 == 0:
                print(f"Prepared {min(start+512, len(train_texts)):,}/{len(train_texts):,} teacher targets", flush=True)
        features = torch.cat(inputs)
        targets = torch.cat(outputs)
    features, targets = features.clone(), targets.clone()
    del inputs, outputs

    student = nn.Sequential(nn.Linear(features.shape[1], 256), nn.SiLU(), nn.Linear(256, model.dim)).cuda()
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.002, weight_decay=0.01)
    started = perf_counter()
    for epoch in range(24):
        indices = torch.randperm(len(features), device="cuda")
        for batch in indices.split(512):
            vectors = F.normalize(student(features[batch]), dim=1)
            loss = 1 - (vectors * targets[batch]).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 8 == 0:
            print(f"Epoch {epoch+1}/24 | final batch cosine {1-loss.item():.4f}", flush=True)
    torch.cuda.synchronize()
    fit_seconds = perf_counter() - started
    student.eval()

    @torch.inference_mode()
    def encode_student(texts: list[str]) -> np.ndarray:
        return F.normalize(student(token_features(texts)), dim=1).cpu().numpy()

    results = {}
    positions = {}
    embeddings = {}
    query_embeddings = {}
    for label, encode in (("DFL CUDA", teacher.embed_batch), ("Student CUDA", encode_student)):
        started = perf_counter()
        vectors = np.concatenate([encode(eval_texts[i:i + 512]) for i in range(0, len(eval_texts), 512)])
        seconds = perf_counter() - started
        queries = encode(eval_queries)
        rows = np.argsort(-(queries @ vectors.T), axis=1, kind="stable")[:, :10]
        hit1, hit10, ndcg = 0, 0, 0.0
        for qid, top in zip(eval_ids, rows):
            hits = [eval_corpus_ids[row] in relevant[qid] for row in top]
            ideal = sum(1 / math.log2(j + 2) for j in range(min(10, len(relevant[qid]))))
            hit1 += int(hits[0])
            hit10 += int(any(hits))
            ndcg += sum(hit / math.log2(j + 2) for j, hit in enumerate(hits)) / ideal
        results[label] = dict(seconds=seconds, passages_per_second=len(vectors) / seconds,
                              hit1=hit1, hit10=hit10, ndcg10=ndcg / len(rows))
        positions[label], embeddings[label], query_embeddings[label] = rows, vectors, queries
        print(label, json.dumps(results[label]), flush=True)

    a, b = positions["DFL CUDA"], positions["Student CUDA"]
    validation = {
        "train_passages": 12288, "train_queries": len(train_ids),
        "eval_passages": len(eval_rows), "eval_queries": len(eval_ids),
        "parameters": sum(p.numel() for p in student.parameters()), "training_seconds": fit_seconds,
        "same_top1": int((a[:, 0] == b[:, 0]).sum()),
        "top10_overlap": sum(len(set(x) & set(y)) for x, y in zip(a, b)),
        "median_passage_cosine": float(np.median((embeddings["DFL CUDA"] * embeddings["Student CUDA"]).sum(1))),
        "median_query_cosine": float(np.median((query_embeddings["DFL CUDA"] * query_embeddings["Student CUDA"]).sum(1))),
    }
    print(json.dumps(validation), flush=True)

    if args.checkpoint is not None:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        info = dict(validation=validation, results=results, feature_dim=features.shape[1],
                    hidden_dim=256, output_dim=model.dim,
                    dfl_model_sha256=hashlib.sha256(model.model_path.read_bytes()).hexdigest())
        with args.checkpoint.open("xb") as target:
            np.savez_compressed(target, metadata=json.dumps(info),
                                **{name: value.detach().cpu().numpy() for name, value in student.state_dict().items()})
        print(f"Saved {args.checkpoint}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
