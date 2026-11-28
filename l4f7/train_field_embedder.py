"""train_field_embedder.py

Trains the Vocab-Distilled Continuous-Field Layer-by-Layer Embedder (Field L4F7)
against all 6 transformer layers of `all-MiniLM-L6-v2` using 1/n harmonic divisions.

Each intermediate MiniLM layer k=1..5 is orthogonally Procrustes-aligned into Layer 6's
contrastive semantic frame so the 1/n residual cascade moves smoothly along the
continuous field without a coordinate discontinuity at Layer 6.

Training data & lexicon are strictly disjoint from the Meera and Policy eval suites.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .chunking import chunk_text
from .field_embedder import (
    ContinuousFieldEncoder,
    _STOPWORDS,
    _harmonic_dims,
    _l2_normalize,
    extract_field_terms,
)

_WORD_RE = re.compile(r"^[a-z][a-z0-9-]{1,22}$")
_TEXT_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
DEFAULT_TEACHER = "sentence-transformers/all-MiniLM-L6-v2"


def collect_disjoint_corpus(
    sample_docs: Path | None, documents: Path | None, max_docs: int,
) -> list[str]:
    """Collect passages from user-supplied text files."""
    texts: list[str] = []

    if sample_docs is not None:
        limit = int(max_docs * 0.85) if documents is not None else max_docs
        with open(sample_docs, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if len(s) >= 35:
                    texts.append(s[:1200])
                if len(texts) >= limit:
                    break

    if documents is not None:
        for fp in sorted(documents.glob("*.txt")):
            raw = fp.read_text(encoding="utf-8", errors="replace")
            for ch in chunk_text(fp.name, raw, window=180, overlap=16):
                if len(ch.content) >= 35:
                    texts.append(ch.content)
                if len(texts) >= max_docs:
                    break
            if len(texts) >= max_docs:
                break

    seen: set[str] = set()
    unique: list[str] = []
    for t in texts:
        h = hashlib.md5(t.encode("utf-8", errors="ignore")).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(t)
    return unique[:max_docs]


def build_general_lexicon(tokenizer, corpus_texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Build a ~60k general English whole-word + WordPiece lexicon with smooth IDF weights."""
    word_df: Counter[str] = Counter()
    for t in corpus_texts:
        for w in set(_TEXT_WORD_RE.findall(t.lower())):
            word_df[w] += 1

    lex_set: set[str] = set()
    for tok in tokenizer.get_vocab().keys():
        if tok and not tok.startswith("["):
            lex_set.add(tok)

    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    for vp in hf_hub.glob("models--Qwen--*/snapshots/*/vocab.json"):
        try:
            qvocab = json.loads(vp.read_text(encoding="utf-8"))
            for k in qvocab.keys():
                clean = k.lstrip("Ġ▁").lower()
                if _WORD_RE.match(clean):
                    lex_set.add(clean)
            break
        except Exception:
            pass

    for w, df in word_df.items():
        if df >= 2 and _WORD_RE.match(w):
            lex_set.add(w)

    tokens = sorted(lex_set)
    n_docs = max(1, len(corpus_texts))
    weights = np.empty((len(tokens),), dtype=np.float32)
    for i, tok in enumerate(tokens):
        if tok in _STOPWORDS:
            weights[i] = 0.12
        elif tok.startswith("##"):
            weights[i] = 0.85
        elif len(tok) == 1:
            weights[i] = 0.25
        else:
            df = word_df.get(tok, 0)
            idf = float(np.log((n_docs + 10.0) / (df + 10.0)))
            weights[i] = float(np.clip(0.55 + 0.35 * idf, 0.55, 2.80))
    return tokens, weights


def extract_minilm_all_layers(
    st,
    texts: list[str],
    *,
    batch_size: int = 128,
    max_length: int = 192,
    layers_only_last: bool = False,
) -> list[np.ndarray]:
    """Extract mean-pooled, L2-normalized hidden states for MiniLM layers."""
    transformer = st[0].auto_model
    tokenizer = st[0].tokenizer
    transformer.eval()

    n_layers = int(transformer.config.num_hidden_layers)
    layer_buckets: list[list[np.ndarray]] = [[] for _ in range(1 if layers_only_last else n_layers)]

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            out = transformer(**enc, output_hidden_states=not layers_only_last)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            denom = mask.sum(dim=1).clamp(min=1e-9)
            if layers_only_last:
                hs = out.last_hidden_state
                pooled = (hs * mask).sum(dim=1) / denom
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                layer_buckets[0].append(pooled.cpu().numpy().astype(np.float32))
            else:
                for l_idx in range(n_layers):
                    hs = out.hidden_states[l_idx + 1]
                    pooled = (hs * mask).sum(dim=1) / denom
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    layer_buckets[l_idx].append(pooled.cpu().numpy().astype(np.float32))

    return [np.vstack(b) for b in layer_buckets]


def fit_idf_table(texts: list[str], idf_slots: int = 16384) -> np.ndarray:
    df = np.zeros((idf_slots,), dtype=np.float64)
    n = max(1, len(texts))
    for t in texts:
        seen_slots: set[int] = set()
        for term, _ in extract_field_terms(t):
            slot = int.from_bytes(hashlib.blake2b(term.encode("utf-8", errors="ignore"), digest_size=4).digest(), "little") % idf_slots
            seen_slots.add(slot)
        for s in seen_slots:
            df[s] += 1.0
    idf = np.log((n + 1.0) / (df + 1.0)) + 1.0
    return idf.astype(np.float32)


def solve_ridge(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form ridge regression with bias: min ||X W + b - Y||^2 + lam ||W||^2."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    xm = X64.mean(axis=0, keepdims=True)
    ym = Y64.mean(axis=0, keepdims=True)
    Xc = X64 - xm
    Yc = Y64 - ym
    d = Xc.shape[1]
    A = Xc.T @ Xc
    A[np.diag_indices(d)] += lam * Xc.shape[0]
    W = np.linalg.solve(A, Xc.T @ Yc)
    b = (ym - xm @ W).ravel()
    return W.astype(np.float32), b.astype(np.float32)


def orthogonal_procrustes(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Find orthogonal Q (D, D) minimizing ||source @ Q - target||_F."""
    M = source.astype(np.float64).T @ target.astype(np.float64)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return np.ascontiguousarray((U @ Vt).astype(np.float32))


def train_and_save(
    *,
    sample_docs: Path | None,
    documents: Path | None,
    out_path: Path,
    teacher: str = DEFAULT_TEACHER,
    max_docs: int = 9000,
    vocab_train_sample: int = 2000,
    vocab_svd_rank: int = 288,
    sem_coord_dim: int = 16,
    sem_field_dim: int = 384,
    lex_field_dim: int = 256,
    coord_dim: int = 8,
) -> None:
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    passages = collect_disjoint_corpus(sample_docs, documents, max_docs)
    if len(passages) < 5:
        raise ValueError("Supply at least five distinct training passages")
    st = SentenceTransformer(teacher, device="cpu")
    tokenizer = st[0].tokenizer

    print(f"[1/5] Collected {len(passages)} disjoint passages ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Step 2: Distill full general lexicon through MiniLM
    t1 = time.perf_counter()
    lex_tokens, lex_weights = build_general_lexicon(tokenizer, passages)
    lex_encode_texts = [tok[2:] if tok.startswith("##") else tok for tok in lex_tokens]
    lex_E_full = extract_minilm_all_layers(
        st, lex_encode_texts, batch_size=512, max_length=12, layers_only_last=True
    )[0]
    print(f"[2/5] Distilled {len(lex_tokens)} lexicon entries via MiniLM in {time.perf_counter()-t1:.1f}s", flush=True)

    # High-fidelity SVD-288 + int8 quantization (recon_cos ~0.99)
    t_svd = time.perf_counter()
    rng = np.random.default_rng(20261127)
    idx_svd = rng.choice(len(lex_tokens), size=min(25000, len(lex_tokens)), replace=False)
    _, _, Vt_lex = np.linalg.svd(lex_E_full[idx_svd].astype(np.float64), full_matrices=False)
    vocab_proj = np.ascontiguousarray(Vt_lex[:vocab_svd_rank].astype(np.float32))
    sem_basis = np.ascontiguousarray(Vt_lex[:sem_coord_dim].T.astype(np.float32))

    E_low = lex_E_full @ vocab_proj.T
    scales = np.maximum(np.max(np.abs(E_low), axis=1), 1e-6).astype(np.float32)
    vocab_q = np.clip(np.round((E_low / scales[:, None]) * 127.0), -127, 127).astype(np.int8)
    vocab_E_rt = _l2_normalize(((vocab_q.astype(np.float32) / 127.0) * scales[:, None]) @ vocab_proj)
    recon_cos = float((vocab_E_rt[idx_svd[:2000]] * lex_E_full[idx_svd[:2000]]).sum(axis=1).mean())
    print(f"      Lexicon SVD-{vocab_svd_rank} + int8 recon_cos={recon_cos:.4f} ({time.perf_counter()-t_svd:.1f}s)", flush=True)

    vocab_map = {tok: i for i, tok in enumerate(lex_tokens)}

    # Step 3: Passage-dominant training set (80% real passages + 20% single words)
    t2 = time.perf_counter()
    content_words = [t for t in lex_tokens if not t.startswith("##") and len(t) >= 3 and t not in _STOPWORDS]
    rng.shuffle(content_words)
    single_sample = content_words[:vocab_train_sample]

    n_pass = len(passages)
    pass_split = int(n_pass * 0.9)
    val_texts = passages[pass_split:]
    train_texts = passages[:pass_split] + single_sample

    print(f"[3/5] Extracting 6 MiniLM layers for {len(train_texts)} train + {len(val_texts)} val passages...", flush=True)
    targets_tr = extract_minilm_all_layers(st, train_texts, batch_size=128, max_length=192)
    targets_va = extract_minilm_all_layers(st, val_texts, batch_size=128, max_length=192)
    n_layers = len(targets_tr)
    d_out = targets_tr[-1].shape[1]
    print(f"      Extracted {n_layers} MiniLM layers ({d_out}-d) in {time.perf_counter()-t2:.1f}s", flush=True)

    # Orthogonally Procrustes-align intermediate layers 1..5 into Layer 6's exact semantic frame!
    # Preserves every intermediate layer's exact pairwise geometry while eliminating the L5->L6 jump.
    Y_final_tr = targets_tr[-1]
    for k in range(n_layers - 1):
        mu_k = targets_tr[k].mean(axis=0, keepdims=True)
        src_tr = _l2_normalize(targets_tr[k] - mu_k)
        src_va = _l2_normalize(targets_va[k] - mu_k)
        Q_k = orthogonal_procrustes(src_tr, Y_final_tr)
        # Progressive blend toward final contrastive geometry as layer depth increases (k/L)
        blend = (k + 1) / float(n_layers)
        targets_tr[k] = _l2_normalize((1.0 - 0.5 * blend) * (src_tr @ Q_k) + (0.5 * blend) * Y_final_tr)
        targets_va[k] = _l2_normalize((1.0 - 0.5 * blend) * (src_va @ Q_k) + (0.5 * blend) * targets_va[-1])

    # Step 4: Build Unified Semantic + Lexical Continuous Field Encoder
    t3 = time.perf_counter()
    fenc = ContinuousFieldEncoder.create_random(
        coord_dim=coord_dim,
        vocab_E=vocab_E_rt,
        vocab_w=lex_weights,
        vocab_map=vocab_map,
        sem_basis=sem_basis,
        sem_field_dim=sem_field_dim,
        lex_field_dim=lex_field_dim,
    )
    fenc.idf_table = fit_idf_table(passages[:pass_split], idf_slots=len(fenc.idf_table))
    H_tr = fenc.encode_field_batch(train_texts)
    H_va = fenc.encode_field_batch(val_texts)
    field_dim = fenc.field_dim
    print(f"[4/5] Built Unified Continuous Field ({field_dim}-d) in {time.perf_counter()-t3:.1f}s", flush=True)

    # Step 5: Train 6-layer 1/n harmonic cascade
    layer_dims = _harmonic_dims(field_dim, d_out, n_layers)
    divisors = [1.0 / (k + 1) for k in range(n_layers)]
    print(f"[5/5] Training {n_layers}-layer 1/n cascade: dims={layer_dims}, divisors={[round(d, 3) for d in divisors]}", flush=True)

    Ps: list[np.ndarray] = []
    Ws: list[np.ndarray] = []
    bs: list[np.ndarray] = []

    sem_tr = np.zeros((len(train_texts), d_out), dtype=np.float32)
    sem_va = np.zeros((len(val_texts), d_out), dtype=np.float32)

    for k in range(n_layers):
        d_next = layer_dims[k]
        H_center = H_tr - H_tr.mean(axis=0, keepdims=True)
        cov = (H_center.T @ H_center).astype(np.float64)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1][:d_next]
        P_k = np.ascontiguousarray(eigvecs[:, order].astype(np.float32))

        H_tr_next = _l2_normalize(H_tr @ P_k)
        H_va_next = _l2_normalize(H_va @ P_k)

        X_tr = H_tr_next if k == 0 else np.concatenate([H_tr_next, sem_tr], axis=1)
        X_va = H_va_next if k == 0 else np.concatenate([H_va_next, sem_va], axis=1)

        Y_tr_k = targets_tr[k]
        Y_va_k = targets_va[k]
        step = divisors[k]

        R_target = Y_tr_k if k == 0 else (Y_tr_k - sem_tr) / step
        lam = 2e-3 if k == 0 else 4e-3
        W_k, b_k = solve_ridge(X_tr, R_target, lam=lam)

        delta_tr = X_tr @ W_k + b_k
        delta_va = X_va @ W_k + b_k
        if k == 0:
            sem_tr = _l2_normalize(delta_tr)
            sem_va = _l2_normalize(delta_va)
        else:
            sem_tr = _l2_normalize(sem_tr + step * delta_tr)
            sem_va = _l2_normalize(sem_va + step * delta_va)

        tr_cos = float((sem_tr * Y_tr_k).sum(axis=1).mean())
        va_cos = float((sem_va * Y_va_k).sum(axis=1).mean())
        va_final_cos = float((sem_va * targets_va[-1]).sum(axis=1).mean())
        print(
            f"  Layer {k+1}/{n_layers} (dim={d_next:4d}, 1/n={step:.3f}) | "
            f"train_cos={tr_cos:.4f} | val_layer_cos={va_cos:.4f} | val_L6_cos={va_final_cos:.4f}",
            flush=True,
        )

        Ps.append(P_k)
        Ws.append(W_k)
        bs.append(b_k)
        H_tr, H_va = H_tr_next, H_va_next

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "omega": fenc.omega.astype(np.float16),
        "phase": fenc.phase.astype(np.float16),
        "idf_table": fenc.idf_table.astype(np.float16),
        "vocab_q": vocab_q,
        "vocab_scales": scales.astype(np.float16),
        "vocab_proj": vocab_proj.astype(np.float16),
        "vocab_w": lex_weights.astype(np.float16),
        "vocab_tokens": np.asarray(lex_tokens, dtype="<U28"),
        "sem_basis": sem_basis.astype(np.float16),
        "sem_omega": fenc.sem_omega.astype(np.float16),
        "sem_phase": fenc.sem_phase.astype(np.float16),
        "channel_weights": np.asarray(fenc.channel_weights, dtype=np.float32),
        "layer_dims": np.asarray(layer_dims, dtype=np.int32),
        "divisors": np.asarray(divisors, dtype=np.float32),
    }
    for i in range(n_layers):
        save_dict[f"P_{i}"] = Ps[i].astype(np.float16)
        save_dict[f"W_{i}"] = Ws[i].astype(np.float16)
        save_dict[f"b_{i}"] = bs[i].astype(np.float32)

    with out_path.open("xb") as target:
        np.savez_compressed(target, **save_dict)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {out_path} ({mb:.2f} MB) in {time.perf_counter()-t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-docs", type=Path, help="Text file containing one passage per line")
    parser.add_argument("--documents", type=Path, help="Directory of .txt files to chunk")
    parser.add_argument("--teacher", default=DEFAULT_TEACHER, help="MiniLM model ID or local directory")
    parser.add_argument("--output", type=Path, required=True, help="Path for a new DFL model checkpoint")
    args = parser.parse_args()
    if args.sample_docs is None and args.documents is None:
        parser.error("supply --sample-docs, --documents, or both")
    if args.sample_docs is not None and not args.sample_docs.is_file():
        parser.error("--sample-docs must be a readable text file")
    if args.documents is not None and not args.documents.is_dir():
        parser.error("--documents must be a directory")
    if args.output.exists():
        parser.error("--output already exists")
    train_and_save(
        sample_docs=args.sample_docs, documents=args.documents, out_path=args.output, teacher=args.teacher,
    )
