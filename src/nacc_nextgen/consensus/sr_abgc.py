"""Module 6 (SR-ABGC): Sample-Reliability-Calibrated Sparse Anchor Bipartite Diffusion Consensus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from baselines.consensus.methods import align_partition


@dataclass
class SRABGCModel:
    labels: np.ndarray
    cluster_centers: np.ndarray
    n_anchors: int
    use_cosine: bool

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        """Inductive nearest-centroid prediction scaling cleanly to millions of streaming observations."""
        Xin = normalize(X_new, norm="l2") if self.use_cosine else X_new
        return np.argmin(cdist(Xin, self.cluster_centers), axis=1).astype(np.int64)


def run_sr_abgc(
    X: np.ndarray,
    partitions: Sequence[np.ndarray],
    view_weights: np.ndarray,
    sample_reliabilities: np.ndarray,
    n_clusters: int,
    n_anchors: int = 240,
    knn_anchors: int = 8,
    alpha_spatial: float = 0.50,
    diffusion_steps: int = 2,
    use_cosine: bool = False,
    seed: int = 42,
) -> SRABGCModel:
    """Core-Anchor Bipartite Label-Diffusion Consensus (O(N * M_anch), imbalance-preserving & non-canceling).

    Fixes TWO foundational limitations simultaneously:
      1) Eliminates prior NACC `voting.py` uniform sample-scaling cancellation:
         Instead of scaling cluster votes of sample i equally across clusters by r_i,
         SR-ABGC builds a sparse bipartite affinity matrix W in R^{N x M_anch} linking samples to
         Core-prioritized anchors with weights proportional to sqrt(r_i * r_a^core) * kappa(x_i, a).
         Anchor soft-cluster states P_anch aggregate Core-weighted view distributions (D_a^{-1} W^T (r_i * P^{(0)})),
         and sparse diffusion diffuses Core-anchor certainty directly onto Border/Uncertain neighbors.
      2) Eliminates normalized spectral cut distortion on imbalanced datasets (e.g., UNSW-NB15 9:1 split):
         Soft label diffusion preserves genuine empirical cluster mass rather than inflating minority noise splits.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    Xin = normalize(X, norm="l2").astype(np.float32) if use_cosine else X.astype(np.float32, copy=False)
    r_vec = np.clip(np.asarray(sample_reliabilities, dtype=np.float32), 0.10, 1.0)
    w_v = np.asarray(view_weights, dtype=np.float64)
    w_v = w_v / max(1e-8, float(np.sum(w_v)))

    # 1. Build initial view-weighted soft partition prior P^{(0)} aligned to consensus medoid
    m = len(partitions)
    med_idx = int(np.argmax(w_v))
    ref = partitions[med_idx]
    aligned = [align_partition(ref, p) for p in partitions]
    all_c = np.unique(np.concatenate([p[p >= 0] for p in aligned]))
    if len(all_c) == 0:
        lbl_zero = np.zeros(n, dtype=np.int64)
        return SRABGCModel(lbl_zero, Xin[:1].copy(), 1, use_cosine)

    c_to_col = {int(c): j for j, c in enumerate(all_c)}
    K_tot = len(all_c)
    P0 = np.zeros((n, K_tot), dtype=np.float64)
    for vi, p in enumerate(aligned):
        valid = p >= 0
        if not valid.any():
            continue
        rows = np.where(valid)[0]
        cols = np.array([c_to_col[int(v)] for v in p[valid]], dtype=np.int64)
        P0[rows, cols] += w_v[vi]
    row_s = np.sum(P0, axis=1, keepdims=True)
    P0 = np.where(row_s > 1e-8, P0 / np.maximum(row_s, 1e-8), 1.0 / K_tot)

    # Trim excess tiny tail columns strictly above requested n_clusters cleanly
    if K_tot > n_clusters:
        mass = np.sum(P0 * r_vec[:, None], axis=0)
        keep_cols = np.argsort(mass)[::-1][:n_clusters]
        P0 = P0[:, keep_cols]
        P0 = P0 / np.maximum(np.sum(P0, axis=1, keepdims=True), 1e-8)
        K_tot = n_clusters

    # 2. Fast Core-Prioritized Anchor Selection in variance-denoised geometry when d > 64
    X_geom = Xin
    if d > 64 and n > 64:
        pca_fit = Xin if n <= 6000 else Xin[rng.choice(n, 6000, replace=False)]
        X_geom = PCA(n_components=min(32, d, len(pca_fit) - 1), random_state=seed).fit(pca_fit).transform(Xin).astype(np.float32)
        if use_cosine:
            X_geom = normalize(X_geom, norm="l2").astype(np.float32)

    m_anch = min(n_anchors, max(K_tot * 4, n // 4 if n < 400 else n_anchors), n)
    core_idx = np.where(r_vec >= 0.75)[0]
    pool_idx = core_idx if len(core_idx) >= max(m_anch, 50) else np.argsort(r_vec)[::-1][: min(n, max(m_anch * 3, 200))]
    X_pool = X_geom[pool_idx]
    if len(X_pool) <= m_anch:
        anchors = X_pool.copy()
        r_anch = r_vec[pool_idx].copy()
    else:
        km_a = MiniBatchKMeans(n_clusters=m_anch, n_init=1, max_iter=18, batch_size=min(1024, len(X_pool)), random_state=seed).fit(X_pool)
        anchors = km_a.cluster_centers_.astype(np.float32)
        r_anch = np.zeros(m_anch, dtype=np.float32)
        for a_i in range(m_anch):
            pts = r_vec[pool_idx][km_a.labels_ == a_i]
            r_anch[a_i] = float(np.mean(pts)) if len(pts) > 0 else float(np.mean(r_vec[pool_idx]))

    # 3. Build Sparse Core-Modulated Bipartite Affinity W (N x m_anch)
    k_eff = min(knn_anchors, m_anch)
    rows_g, cols_g, vals_g = [], [], []
    bs = 4096
    for s in range(0, n, bs):
        e = min(n, s + bs)
        dmat = cdist(X_geom[s:e], anchors, metric="sqeuclidean")
        idx_k = np.argpartition(dmat, kth=k_eff - 1, axis=1)[:, :k_eff]
        d_k = np.take_along_axis(dmat, idx_k, axis=1)
        sigma2 = np.maximum(np.median(d_k, axis=1, keepdims=True), 1e-5)
        w_geo = np.exp(-d_k / (2.0 * sigma2))
        w_geo /= np.maximum(np.sum(w_geo, axis=1, keepdims=True), 1e-8)
        # Joint Core-anchor x local similarity weighting
        mod = np.sqrt(r_vec[s:e, None] * np.maximum(r_anch[idx_k], 0.1))
        rows_g.append(np.repeat(np.arange(s, e, dtype=np.int32), k_eff))
        cols_g.append(idx_k.reshape(-1).astype(np.int32))
        vals_g.append((w_geo * mod).reshape(-1).astype(np.float32))

    W = csr_matrix(
        (np.concatenate(vals_g), (np.concatenate(rows_g), np.concatenate(cols_g))),
        shape=(n, m_anch),
        dtype=np.float32,
    )
    # Row-normalize W_s for sample <- anchor propagation, and column-normalize W_a for anchor <- Core-weighted sample aggregation
    row_sum_w = np.maximum(np.asarray(W.sum(axis=1)).ravel(), 1e-6)
    col_sum_w = np.maximum(np.asarray(W.T.dot(r_vec)).ravel(), 1e-6)
    W_s = W.multiply((1.0 / row_sum_w)[:, None]).tocsr()

    # 4. Bipartite Core-Anchor Diffusion: trust high-certainty Core points directly; diffuse Border/Uncertain points!
    P = P0.copy()
    alpha_i = np.clip(0.95 * (1.0 - r_vec), 0.04, 0.88)[:, None]
    core_w = (r_vec ** 1.5)[:, None]
    for _ in range(diffusion_steps):
        # Aggregate anchor cluster posteriors predominantly from high-reliability Core neighbors
        P_anch = (W.T.dot(P * core_w)) / col_sum_w[:, None]
        P_diff = W_s.dot(P_anch)
        P = (1.0 - alpha_i) * P0 + alpha_i * P_diff
        P /= np.maximum(np.sum(P, axis=1, keepdims=True), 1e-8)

    raw_labels = np.argmax(P, axis=1)
    _, final_labels = np.unique(raw_labels, return_inverse=True)
    final_labels = final_labels.astype(np.int64)

    centers = []
    uniq_k = np.unique(final_labels)
    for c in uniq_k:
        pts = Xin[final_labels == c]
        centers.append(pts.mean(axis=0) if len(pts) > 0 else Xin[rng.integers(0, n)])
    return SRABGCModel(
        labels=final_labels,
        cluster_centers=np.vstack(centers).astype(np.float32),
        n_anchors=m_anch,
        use_cosine=use_cosine,
    )
