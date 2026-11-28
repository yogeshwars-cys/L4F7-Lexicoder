"""Run BQLite against the Meera and Policy retrieval fixture."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from l4f7.bqlite import BQLite
from l4f7.chunking import chunk_text
from l4f7.field_embedder import ContinuousFieldEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-count", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.candidate_count < 5 or args.repeats < 1:
        parser.error("candidate count must be at least 5 and repeats must be positive")

    fixtures = Path(__file__).resolve().parent / "fixtures"
    personal = fixtures / "meera"
    policy = fixtures / "policy"
    meera = json.loads((personal / "answer_key.json").read_text(encoding="utf-8"))
    truth = json.loads((policy / "ground_truth.json").read_text(encoding="utf-8"))
    paths = [personal / meera["document"], *(policy / name for name in truth["documents"])]
    chunks = [
        chunk for path in paths
        for chunk in chunk_text(path.name, path.read_text(encoding="utf-8"))
    ]
    texts = [chunk.content for chunk in chunks]
    cases = [("Meera", needle["question"], set(needle["chunks"])) for needle in meera["needles"]]
    for item in truth["questions"]:
        sources = set(item["source_documents"])
        rows = {row for row, chunk in enumerate(chunks) if chunk.file_name in sources}
        cases.append(("Policy" if sources else "Unanswerable", item["question"], rows))

    model = ContinuousFieldEmbedder()
    model.load()
    started = perf_counter_ns()
    index = BQLite(model, texts)
    build_ms = (perf_counter_ns() - started) / 1e6

    def direct(query: str) -> list[tuple[int, float]]:
        scores = model.maxsim_scores(query, texts)
        rows = np.argsort(-scores, kind="stable")[:5]
        return [(int(row), float(scores[row])) for row in rows]

    methods = {
        "MaxSim": direct,
        "Indexed exact MaxSim": lambda query: index.search(query, candidate_count=len(texts)),
        "BQLite": lambda query: index.search(query, candidate_count=args.candidate_count),
    }
    rankings = {name: {} for name in methods}
    elapsed = {name: [] for name in methods}
    rng = random.Random(42)
    for run in methods.values():
        run(cases[0][1])
    for repeat in range(args.repeats):
        order = list(range(len(cases)))
        rng.shuffle(order)
        for case_id in order:
            query = cases[case_id][1]
            scheduled = list(methods.items())
            rng.shuffle(scheduled)
            for name, run in scheduled:
                started = perf_counter_ns()
                hits = run(query)
                elapsed[name].append((perf_counter_ns() - started) / 1e6)
                if repeat == 0:
                    rankings[name][case_id] = hits

    if rankings["Indexed exact MaxSim"] != rankings["MaxSim"]:
        raise AssertionError("indexed exact MaxSim must match the text scorer")
    print(f"BQLite (NumPy) | {len(texts)} chunks | {len(cases)} queries | {args.repeats} repeats")
    print(f"Index build {build_ms:.2f} ms with model loaded | {index.index_bytes / 1024:.1f} KiB")
    print(f"Binary shortlist {args.candidate_count} | Scores and latencies end at ranked row IDs")
    for name, ranking in rankings.items():
        p50, p95 = np.percentile(elapsed[name], [50, 95])
        agreement = sum(hits == rankings["MaxSim"][i] for i, hits in ranking.items())
        print(f"{name} | p50/p95 {p50:.3f}/{p95:.3f} ms | exact top-five match {agreement}/{len(cases)}")
        for group in ("Meera", "Policy"):
            results = [
                (ranking[i], relevant) for i, (label, _, relevant) in enumerate(cases)
                if label == group
            ]
            h1 = sum(bool(hits) and hits[0][0] in relevant for hits, relevant in results)
            h5 = sum(any(row in relevant for row, _ in hits) for hits, relevant in results)
            print(f"  {group} H@1 {h1}/{len(results)} | H@5 {h5}/{len(results)}")


if __name__ == "__main__":
    main()
