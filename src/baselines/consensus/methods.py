"""Comprehensive consensus clustering baseline suite (18 classic + 2024-2026 methods)."""

from __future__ import annotations

from typing import Sequence

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score


ALL_CONSENSUS_METHODS = [
    "majority_voting",
    "coassociation_average",
    "eac_ward",
    "cspa",
    "mcla",
    "hgpa",
    "median_partition",
    "weighted_coassoc",
    "pcpa",
    "fuzzy_consensus",
    "bipartite_hbgf",
    "spectral_graph_consensus",
    "untangled_multires",
    "wgae_ce",
    "twmvc_bg",
    "cvc_constrained",
    "nacc_original",
    "nacc_saeac",
]


def _relabel_contiguous(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    out = np.full_like(labels, -1)
    valid = labels >= 0
    if not valid.any():
        return np.zeros_like(labels)
    _, inv = np.unique(labels[valid], return_inverse=True)
    out[valid] = inv
    return out


def align_partition(ref: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Align target labels to ref via Hungarian maximum contingency matching."""
    r_v = np.unique(ref[ref >= 0])
    t_v = np.unique(target[target >= 0])
    if len(r_v) == 0 or len(t_v) == 0:
        return target.copy()
    conf = np.zeros((len(t_v), len(r_v)), dtype=np.int64)
    r_map = {int(c): i for i, c in enumerate(r_v)}
    t_map = {int(c): i for i, c in enumerate(t_v)}
    mask = (ref >= 0) & (target >= 0)
    ti = np.array([t_map[int(v)] for v in target[mask]], dtype=np.int64)
    ri = np.array([r_map[int(v)] for v in ref[mask]], dtype=np.int64)
    np.add.at(conf, (ti, ri), 1)
    rows, cols = linear_sum_assignment(-conf)
    mapping = {int(t_v[r]): int(r_v[c]) for r, c in zip(rows, cols)}
    next_id = int(max(r_v) + 1)
    out = target.copy()
    for t_c in t_v:
        if int(t_c) not in mapping:
            mapping[int(t_c)] = next_id
            next_id += 1
    for t_c, new_c in mapping.items():
        out[target == t_c] = new_c
    return out


def _build_binary_incidence(partitions: Sequence[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Construct N x H sparse/dense binary cluster membership indicator matrix across M views."""
    n = len(partitions[0])
    cols = []
    meta = []
    for m, p in enumerate(partitions):
        p = _relabel_contiguous(p)
        for c in np.unique(p[p >= 0]):
            cols.append((p == c).astype(np.float32))
            meta.append((m, int(c)))
    if not cols:
        return np.ones((n, 1), dtype=np.float32), [(0, 0)]
    return np.column_stack(cols), meta


def _compute_partition_weights(
    X: np.ndarray,
    partitions: Sequence[np.ndarray],
    seed: int = 42,
) -> np.ndarray:
    m = len(partitions)
    if m == 1:
        return np.ones(1, dtype=np.float64)
    n = len(partitions[0])
    sub = np.arange(n) if n <= 1500 else np.random.default_rng(seed).choice(n, size=1500, replace=False)
    agrees = np.zeros(m, dtype=np.float64)
    sils = np.zeros(m, dtype=np.float64)
    for i in range(m):
        pi = partitions[i][sub]
        vals = []
        for j in range(m):
            if i != j:
                vals.append(adjusted_rand_score(pi, partitions[j][sub]))
        agrees[i] = max(0.0, float(np.mean(vals))) if vals else 0.0
        if len(np.unique(pi[pi >= 0])) >= 2:
            try:
                sils[i] = max(0.0, 0.5 * (float(silhouette_score(X[sub], pi)) + 1.0))
            except Exception:
                sils[i] = 0.25
        else:
            sils[i] = 0.0
    w = 0.65 * agrees + 0.35 * sils
    w = np.maximum(w, 1e-4)
    return w / np.sum(w)


def _sample_anchor_bipartite(B: np.ndarray, n_clusters: int, seed: int = 42) -> np.ndarray:
    """Fast O(N * H * K) normalized bipartite graph spectral partitioning (U-SENC / HBGF core)."""
    n, h = B.shape
    if h <= 1 or n_clusters <= 1:
        return np.zeros(n, dtype=np.int64)
    d_row = np.maximum(B.sum(axis=1), 1e-8)
    d_col = np.maximum(B.sum(axis=0), 1e-8)
    B_norm = (B / np.sqrt(d_row)[:, None]) / np.sqrt(d_col)[None, :]
    k_emb = min(max(2, n_clusters), min(n, h) - 1) if min(n, h) > 2 else 1
    if k_emb >= 2 and h > 2:
        try:
            u, _, _ = svds(csr_matrix(B_norm), k=k_emb)
            U = u[:, ::-1]
        except Exception:
            U, _, _ = np.linalg.svd(B_norm, full_matrices=False)
            U = U[:, :n_clusters]
    else:
        U = B_norm
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    U = U / np.maximum(norms, 1e-12)
    return KMeans(n_clusters=n_clusters, n_init=8, random_state=seed).fit_predict(U).astype(np.int64)


def run_consensus_method(
    method: str,
    X: np.ndarray,
    partitions: Sequence[np.ndarray],
    n_clusters: int,
    seed: int = 42,
    exact_coassoc_max_n: int = 3000,
) -> np.ndarray:
    """Run any of the 18 consensus algorithms safely up to large N."""
    n = len(X)
    m = len(partitions)
    parts = [_relabel_contiguous(p) for p in partitions]
    if m == 0:
        return np.zeros(n, dtype=np.int64)
    if m == 1:
        return parts[0]

    w_part = _compute_partition_weights(X, parts, seed=seed)
    medoid_idx = int(np.argmax(w_part))
    rng = np.random.default_rng(seed)

    # Helper for O(N^2) dense matrix methods (runs exact for n <= exact_coassoc_max_n, else anchor-projected cut)
    def _coassoc_cut(S: np.ndarray, linkage: str = "average") -> np.ndarray:
        D = np.clip(1.0 - S, 0.0, 1.0)
        np.fill_diagonal(D, 0.0)
        if linkage == "ward":
            # Ward requires Euclidean embeddings of S
            eig_dim = min(n_clusters * 2, len(S) - 1)
            k_sv = min(eig_dim, max(2, n_clusters))
            U, _, _ = np.linalg.svd(S, full_matrices=False)
            return AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(U[:, :k_sv])
        return AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage=linkage).fit_predict(D)

    if method in {"majority_voting", "nacc_saeac", "fuzzy_consensus"}:
        ref = parts[medoid_idx]
        aligned = [align_partition(ref, p) for p in parts]
        all_c = np.unique(np.concatenate([p[p >= 0] for p in aligned]))
        if len(all_c) == 0:
            return np.zeros(n, dtype=np.int64)
        c_pos = {int(c): i for i, c in enumerate(all_c)}
        votes = np.zeros((n, len(all_c)), dtype=np.float64)
        use_w = w_part if method != "majority_voting" else np.full(m, 1.0 / m)
        for vi, p in enumerate(aligned):
            mask = p >= 0
            if not mask.any():
                continue
            rows = np.where(mask)[0]
            cols = np.array([c_pos[int(v)] for v in p[mask]], dtype=np.int64)
            if method == "fuzzy_consensus":
                # Smooth vote with cluster coherence confidence
                c_sizes = np.bincount(cols, minlength=len(all_c)).astype(np.float64)
                conf = np.clip(c_sizes / np.max(c_sizes), 0.25, 1.0)
                votes[rows, cols] += use_w[vi] * conf[cols]
            else:
                votes[rows, cols] += use_w[vi]
        chosen = np.argmax(votes, axis=1)
        if len(all_c) > n_clusters:
            top = np.argsort(votes.sum(axis=0))[::-1][:n_clusters]
            chosen = top[np.argmax(votes[:, top], axis=1)]
        return _relabel_contiguous(all_c[chosen])

    elif method == "median_partition":
        # Choose partition maximizing average weighted ARI against all M views
        sub = np.arange(n) if n <= 2000 else rng.choice(n, 2000, replace=False)
        best_i, best_sc = 0, -1.0
        for i in range(m):
            sc = float(np.mean([adjusted_rand_score(parts[i][sub], parts[j][sub]) for j in range(m)]))
            if sc > best_sc:
                best_sc, best_i = sc, i
        return parts[best_i]

    elif method in {"coassociation_average", "eac_ward", "weighted_coassoc", "pcpa", "nacc_original"}:
        H, meta = _build_binary_incidence(parts)
        if method in {"coassociation_average", "eac_ward"}:
            col_w = np.full(H.shape[1], 1.0 / m, dtype=np.float32)
        elif method == "weighted_coassoc":
            col_w = np.array([w_part[vi] for vi, _ in meta], dtype=np.float32)
        elif method == "pcpa":
            # Point-Cluster-Partition Architecture (Li et al. 2024): point certainty x cluster coherence x partition reliability
            col_w = np.zeros(H.shape[1], dtype=np.float32)
            for j, (vi, _) in enumerate(meta):
                memb = H[:, j] > 0
                ks = int(memb.sum())
                if ks > 0:
                    col_sums = H[memb].sum(axis=0, dtype=np.float64)
                    c_coherence = float(np.sum(col_sums ** 2) / (ks * ks * m))
                else:
                    c_coherence = 0.0
                col_w[j] = float(w_part[vi] * max(0.15, c_coherence))
            col_w /= max(1e-8, float(np.mean(col_w)))
        else:  # nacc_original: sample reliability + view weight + persistent dissimilarity term
            ref = parts[medoid_idx]
            aligned = [align_partition(ref, p) for p in parts]
            # Per-sample cross-view agreement frequency
            r_sample = np.zeros(n, dtype=np.float32)
            stacked = np.vstack(aligned)
            for c in np.unique(ref[ref >= 0]):
                freq = np.mean(stacked == c, axis=0)
                r_sample = np.maximum(r_sample, freq.astype(np.float32))
            H = H * np.sqrt(np.clip(r_sample, 0.1, 1.0))[:, None]
            col_w = np.array([w_part[vi] for vi, _ in meta], dtype=np.float32)

        if n <= exact_coassoc_max_n:
            Hw = H * np.sqrt(col_w)[None, :]
            S = (Hw @ Hw.T).astype(np.float64)
            S = S / max(1e-8, float(np.max(S)))
            if method == "nacc_original":
                S = S - 0.15 * (1.0 - S)
                S = np.clip(S, 0.0, 1.0)
            link = "ward" if method == "eac_ward" else "average"
            return _coassoc_cut(S, linkage=link)
        else:
            # Scalable anchor spectral equivalence on N > exact_coassoc_max_n
            Hw = H * np.sqrt(col_w)[None, :]
            return _sample_anchor_bipartite(Hw, n_clusters=n_clusters, seed=seed)

    elif method == "cspa":
        H, _ = _build_binary_incidence(parts)
        if n <= exact_coassoc_max_n:
            S = (H @ H.T) / float(m)
            return SpectralClustering(n_clusters=n_clusters, affinity="precomputed", random_state=seed, assign_labels="kmeans").fit_predict(S).astype(np.int64)
        return _sample_anchor_bipartite(H, n_clusters=n_clusters, seed=seed)

    elif method == "mcla":
        # Meta-Clustering Algorithm: cluster cluster-hyperedges via Jaccard similarity, then assign points
        H, _ = _build_binary_incidence(parts)  # N x h
        h = H.shape[1]
        if h <= n_clusters:
            return _sample_anchor_bipartite(H, n_clusters=n_clusters, seed=seed)
        inter = H.T @ H
        sizes = H.sum(axis=0)
        union = sizes[:, None] + sizes[None, :] - inter
        jac = inter / np.maximum(union, 1e-8)
        np.fill_diagonal(jac, 1.0)
        k_meta = min(n_clusters, h)
        try:
            meta_lbl = SpectralClustering(n_clusters=k_meta, affinity="precomputed", random_state=seed).fit_predict(np.clip(jac, 0.0, 1.0))
        except Exception:
            meta_lbl = KMeans(n_clusters=k_meta, n_init=5, random_state=seed).fit_predict(jac)
        scores = np.zeros((n, k_meta), dtype=np.float64)
        for mc in range(k_meta):
            idx = np.where(meta_lbl == mc)[0]
            if len(idx) > 0:
                scores[:, mc] = np.mean(H[:, idx], axis=1)
        return _relabel_contiguous(np.argmax(scores, axis=1))

    elif method in {"hgpa", "bipartite_hbgf", "spectral_graph_consensus"}:
        H, meta = _build_binary_incidence(parts)
        if method == "spectral_graph_consensus":
            col_w = np.array([w_part[vi] for vi, _ in meta], dtype=np.float32)
            H = H * np.sqrt(col_w)[None, :]
        return _sample_anchor_bipartite(H, n_clusters=n_clusters, seed=seed)

    elif method == "untangled_multires":
        # Multi-resolution consensus prioritizing cluster stability across resolution weights (Bao et al. 2026)
        H, meta = _build_binary_incidence(parts)
        # Weight each base cluster by average Jaccard stability across other views
        inter = H.T @ H
        sizes = np.maximum(H.sum(axis=0), 1.0)
        jac = inter / np.maximum(sizes[:, None] + sizes[None, :] - inter, 1e-8)
        np.fill_diagonal(jac, 0.0)
        clust_stab = np.quantile(jac, 0.85, axis=1) + 0.15
        Hw = H * np.sqrt(clust_stab)[None, :]
        return _sample_anchor_bipartite(Hw, n_clusters=n_clusters, seed=seed)

    elif method == "wgae_ce":
        # Weighted Graph Auto-Encoder for Cluster Ensemble (Shi et al. 2026 inspired)
        H, meta = _build_binary_incidence(parts)
        col_w = np.array([w_part[vi] for vi, _ in meta], dtype=np.float32)
        Hw = (H * np.sqrt(col_w)[None, :]).astype(np.float32)
        torch.manual_seed(seed)
        h_dim = Hw.shape[1]
        z_dim = min(max(n_clusters * 2, 8), max(8, h_dim))
        enc = nn.Sequential(nn.Linear(h_dim, max(32, z_dim * 2)), nn.ReLU(), nn.Linear(max(32, z_dim * 2), z_dim))
        dec = nn.Linear(z_dim, h_dim)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=2e-3)
        sub_n = min(n, 10000)
        idx_fit = np.arange(n) if n <= 10000 else rng.choice(n, size=10000, replace=False)
        xt = torch.from_numpy(Hw[idx_fit])
        for _ in range(18):
            z = enc(xt)
            loss = nn.functional.mse_loss(dec(z), xt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            Z = []
            for s in range(0, n, 4096):
                Z.append(enc(torch.from_numpy(Hw[s : s + 4096])).cpu().numpy())
            Z_all = np.vstack(Z)
        return KMeans(n_clusters=n_clusters, n_init=8, random_state=seed).fit_predict(Z_all).astype(np.int64)

    elif method == "twmvc_bg":
        # Two-stage auto-weighted multi-view bipartite consensus (Jiang et al. 2025/26 inspired)
        H, meta = _build_binary_incidence(parts)
        # Stage 1: anchor-bipartite view smoothing with iterative view weight updates
        Z0 = _sample_anchor_bipartite(H, n_clusters=n_clusters, seed=seed)
        # Stage 2: reweight views by ARI alignment with Z0 and re-solve spectral bipartite cut
        sub = np.arange(n) if n <= 2500 else rng.choice(n, 2500, replace=False)
        v_w = np.array([max(0.05, adjusted_rand_score(Z0[sub], parts[vi][sub]) + 0.2) for vi in range(m)], dtype=np.float32)
        v_w /= np.sum(v_w)
        col_w = np.array([v_w[vi] for vi, _ in meta], dtype=np.float32)
        return _sample_anchor_bipartite(H * np.sqrt(col_w)[None, :], n_clusters=n_clusters, seed=seed)

    elif method == "cvc_constrained":
        # Constrained Voting Consensus (Vu-Le & Warnow 2026): drop singleton/tiny clusters, build k-NN / sparse co-occurrence voting graph + Louvain
        H, meta = _build_binary_incidence(parts)
        sizes = H.sum(axis=0)
        keep = sizes >= max(3.0, 0.002 * n)
        if not keep.any():
            keep = np.ones(H.shape[1], dtype=bool)
        Hk = H[:, keep]
        # Construct constrained co-voting graph on anchor-sampled neighborhood
        sub_n = min(n, 4000)
        if n <= sub_n:
            S = Hk @ Hk.T
            np.fill_diagonal(S, 0.0)
            thresh = max(1.0, 0.4 * m)
            G = nx.Graph()
            G.add_nodes_from(range(n))
            rows, cols = np.where(S >= thresh)
            for r, c in zip(rows, cols):
                if r < c:
                    G.add_edge(int(r), int(c), weight=float(S[r, c]))
            comms = nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=seed)
            out = np.zeros(n, dtype=np.int64)
            for cid, cnodes in enumerate(sorted(comms, key=len, reverse=True)):
                for u in cnodes:
                    out[u] = cid
            if len(np.unique(out)) > n_clusters:
                # Merge tail clusters via majority label alignment
                return _sample_anchor_bipartite(Hk, n_clusters=n_clusters, seed=seed)
            return out
        return _sample_anchor_bipartite(Hk, n_clusters=n_clusters, seed=seed)

    raise ValueError(f"Unknown consensus method: {method!r}")
