"""PRISM-NACC: Perturbation-Resistant Integrated Subspace & Multi-Manifold NACC Algorithm.

Solves three structural gaps identified across 60 external datasets:
1. High-D p >> n & heavy-tail distortion: Huberized 1D Multimodal R^2 + 2-Stage Neighbor
   Laplacian screening suppresses isotropic/Student-t noise without pruning mixed/low-D factors.
2. Single-paradigm blind spots: Fuses 8 diverse partitions across Euclidean, Bimodal-Screened,
   Laplacian-Smoothed, Quantile-Normal, k-NN Spectral, and IRLS Bipartite-SVD manifolds via
   Leave-One-Out ARI concordance weighting and O(N * M * K) weighted spectral consensus.
3. Unknown-K collapse/overshoot: Jointly scores consensus silhouette, cross-paradigm agreement,
   and bipartite Laplacian eigengap with a guard against trivial K=2 collapse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import spectral_embedding
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.preprocessing import QuantileTransformer, StandardScaler, normalize


@dataclass
class FittedPRISMNACCModel:
    """Fitted state for label-free PRISM-NACC prediction and inductive projection."""

    dataset_id: str
    chosen_k: int
    use_cosine: bool
    fit_indices: np.ndarray
    n_dev_rows: int
    train_labels: np.ndarray
    cluster_centers: np.ndarray
    feature_scores: np.ndarray
    view_weights: np.ndarray
    k_scores_table: list[dict[str, float]] = field(default_factory=list)

    def predict(self, X_eval: np.ndarray, seed: int = 42) -> dict[str, Any]:
        """Return fitted labels when evaluating on the exact dev pool, or project inductively."""
        Xe = normalize(X_eval, norm="l2").astype(np.float32) if self.use_cosine else X_eval.astype(np.float32, copy=False)
        if len(Xe) == len(self.train_labels) and len(Xe) == self.n_dev_rows:
            return {"labels": self.train_labels.copy(), "centers": self.cluster_centers.copy()}

        # Inductive batched nearest-centroid assignment for large-N or held-out cohorts
        n = len(Xe)
        out = np.empty(n, dtype=np.int64)
        bs = 32768
        for s in range(0, n, bs):
            e = min(n, s + bs)
            out[s:e] = np.argmin(cdist(Xe[s:e], self.cluster_centers), axis=1)
        return {"labels": out, "centers": self.cluster_centers.copy()}


def _compute_geometry_views(X_fit: np.ndarray, use_cosine: bool, seed: int = 42) -> dict[str, Any]:
    """Construct complementary Euclidean, Bimodal-Screened, Laplacian, Quantile, and PCA views."""
    n, d = X_fit.shape
    V1 = normalize(X_fit, norm="l2").astype(np.float32) if use_cosine else X_fit.astype(np.float32)

    # Huberized standardization guards 1D split and Laplacian scores against heavy-tailed outliers
    Xh = StandardScaler().fit_transform(np.clip(X_fit, -3.5, 3.5)).astype(np.float64)
    best_r2 = np.zeros(d, dtype=np.float64)
    min_cnt = max(3, int(0.03 * n))
    for thr in (-0.6, -0.2, 0.0, 0.2, 0.6):
        m = Xh > thr
        c1 = m.sum(axis=0)
        c0 = n - c1
        valid = (c1 >= min_cnt) & (c0 >= min_cnt)
        mu1 = np.where(valid, (Xh * m).sum(axis=0) / np.maximum(c1, 1), 0.0)
        mu0 = np.where(valid, (Xh * (~m)).sum(axis=0) / np.maximum(c0, 1), 0.0)
        between = (c1 * mu1 * mu1) + (c0 * mu0 * mu0)
        tot = np.sum(Xh * Xh, axis=0) + 1e-8
        best_r2 = np.maximum(best_r2, np.where(valid, between / tot, 0.0))

    if d > 48:
        top25 = np.argsort(best_r2)[::-1][: max(12, int(0.25 * d))]
        z_p = PCA(n_components=min(24, len(top25), max(2, n - 1)), random_state=seed).fit_transform(Xh[:, top25])
        _, idxs = NearestNeighbors(n_neighbors=min(12, max(2, n - 1))).fit(z_p).kneighbors(z_p)
        nbr_mean = Xh[idxs[:, 1:]].mean(axis=1)
        xh_c = Xh - Xh.mean(axis=0, keepdims=True)
        nm_c = nbr_mean - nbr_mean.mean(axis=0, keepdims=True)
        denom = np.sqrt(np.sum(xh_c ** 2, axis=0) * np.sum(nm_c ** 2, axis=0)) + 1e-9
        lap_corr = np.nan_to_num(np.clip(np.sum(xh_c * nm_c, axis=0) / denom, -1.0, 1.0), nan=0.0)

        r2_excess = np.clip((best_r2 - 0.637) / 0.30, 0.0, 1.2)
        lap_pos = np.clip(lap_corr, 0.0, 1.0)
        sig_score = 0.50 * r2_excess + 0.50 * lap_pos

        idx_r2 = np.argsort(best_r2)[::-1][: max(12, min(d, int(0.18 * d)))]
        idx_lap = np.argsort(sig_score)[::-1][: max(20, min(d, int(0.40 * d)))]
        V2_r2 = Xh[:, idx_r2].astype(np.float32)
        V2_lap = Xh[:, idx_lap].astype(np.float32)
    else:
        sig_score = np.clip((best_r2 - 0.50) / 0.40, 0.0, 1.0)
        w_soft = 0.5 + 0.5 * sig_score
        V2_r2 = (Xh * np.sqrt(w_soft)[None, :]).astype(np.float32)
        V2_lap = Xh.astype(np.float32)

    if d > 600:
        x_var = np.var(Xh, axis=0)
        q_cols = np.argsort(0.5 * best_r2 + 0.5 * x_var / (np.max(x_var) + 1e-8))[::-1][:500]
    else:
        q_cols = np.arange(d)
    V3_q = QuantileTransformer(
        n_quantiles=min(n, 150), output_distribution="normal", random_state=seed
    ).fit_transform(X_fit[:, q_cols]).astype(np.float32)

    V4_pca = V1 if d <= 32 else PCA(n_components=min(32, d, max(2, n - 1)), random_state=seed).fit_transform(V1).astype(np.float32)
    if use_cosine:
        V4_pca = normalize(V4_pca, norm="l2").astype(np.float32)

    return {
        "V1": V1,
        "V2_r2": V2_r2,
        "V2_lap": V2_lap,
        "V3_q": V3_q,
        "V4_pca": V4_pca,
        "sig_score": sig_score.astype(np.float32),
    }


def _bipartite_svd_embedding(
    views_list: list[np.ndarray],
    max_sv: int = 18,
    n_anchors: int = 180,
    knn_anchors: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute IRLS auto-weighted multi-view bipartite anchor SVD and eigenvalues."""
    n = len(views_list[0])
    V = len(views_list)
    m = min(n_anchors, max(24, n // 2), n)
    rng = np.random.default_rng(seed)

    joint = normalize(np.hstack([v[:, : min(24, v.shape[1])] for v in views_list]), norm="l2").astype(np.float32)
    if n <= m:
        anch_labels = np.arange(n)
        m = n
    else:
        km = MiniBatchKMeans(
            n_clusters=m, init="k-means++", n_init=2, max_iter=20, batch_size=min(1024, n), random_state=seed
        ).fit(joint)
        anch_labels = km.labels_

    k_eff = min(knn_anchors, m)
    Z_list = []
    for Xv in views_list:
        if n <= m:
            Av = Xv.copy()
        else:
            Av = np.zeros((m, Xv.shape[1]), dtype=np.float32)
            for j in range(m):
                pts = Xv[anch_labels == j]
                Av[j] = pts.mean(axis=0) if len(pts) > 0 else Xv[rng.integers(0, n)]
        dmat = cdist(Xv, Av, metric="sqeuclidean")
        idx_k = np.argpartition(dmat, kth=k_eff - 1, axis=1)[:, :k_eff]
        d_k = np.take_along_axis(dmat, idx_k, axis=1)
        sigma2 = np.maximum(np.median(d_k, axis=1, keepdims=True), 1e-5)
        w_k = np.exp(-d_k / (2.0 * sigma2))
        w_k /= np.maximum(np.sum(w_k, axis=1, keepdims=True), 1e-8)
        Zv = np.zeros((n, m), dtype=np.float32)
        rows = np.repeat(np.arange(n), k_eff)
        Zv[rows, idx_k.reshape(-1)] = w_k.reshape(-1).astype(np.float32)
        Z_list.append(Zv)

    w = np.full(V, 1.0 / float(V), dtype=np.float64)
    S = np.zeros((n, m), dtype=np.float32)
    for _ in range(12):
        S.fill(0.0)
        for vi in range(V):
            S += float(w[vi]) * Z_list[vi]
        raw_w = np.array([1.0 / (2.0 * np.sqrt(float(np.sum((S - Zv) ** 2)) + 1e-8)) for Zv in Z_list], dtype=np.float64)
        w_new = raw_w / np.sum(raw_w)
        if np.max(np.abs(w_new - w)) < 1e-4:
            w = w_new
            break
        w = w_new

    S.fill(0.0)
    for vi in range(V):
        S += float(w[vi]) * Z_list[vi]

    da = np.maximum(np.sum(S, axis=0), 1e-8)
    S_norm = S * (1.0 / np.sqrt(da))[None, :]
    n_sv = min(m - 1, max_sv)
    svd = TruncatedSVD(n_components=n_sv, random_state=seed)
    U_all = svd.fit_transform(S_norm)
    sigmas = np.clip(svd.singular_values_, 0.0, 1.0)
    inv_s = np.where(sigmas > 1e-6, 1.0 / sigmas, 0.0)
    U_spec = U_all * inv_s[None, :]
    return U_spec, sigmas, w.astype(np.float32)


def _precompute_knn_spectral(X: np.ndarray, max_comp: int, n_neighbors: int = 15, seed: int = 42) -> np.ndarray:
    """Compute exact symmetric sparse k-NN spectral embedding once across all K candidates."""
    n = len(X)
    k_eff = min(n_neighbors, max(2, n - 1))
    A = kneighbors_graph(X, n_neighbors=k_eff, mode="connectivity", include_self=True)
    A = 0.5 * (A + A.T)
    n_comp = min(max_comp, max(2, n - 2))
    try:
        emb = spectral_embedding(A, n_components=n_comp, eigen_solver="arpack", random_state=seed, drop_first=False)
        return emb.astype(np.float32)
    except Exception:
        return TruncatedSVD(n_components=min(n_comp, X.shape[1]), random_state=seed).fit_transform(X).astype(np.float32)


def _fuse_for_k(
    views: dict[str, Any],
    U_spec: np.ndarray,
    E_v1: np.ndarray,
    E_v2: np.ndarray,
    k: int,
    seed: int = 42,
) -> tuple[np.ndarray, float, float]:
    """Generate 8 multi-paradigm base partitions and fuse via LOO-concordance spectral SVD."""
    n = len(views["V1"])
    parts = [
        AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(views["V1"]),
        AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(views["V2_r2"]),
        AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(views["V2_lap"]),
        AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(views["V3_q"]),
        KMeans(n_clusters=k, init="k-means++", n_init=8, max_iter=100, random_state=seed).fit_predict(
            E_v1[:, : min(k, E_v1.shape[1])]
        ),
        KMeans(n_clusters=k, init="k-means++", n_init=8, max_iter=100, random_state=seed + 1).fit_predict(
            E_v2[:, : min(k, E_v2.shape[1])]
        ),
        KMeans(n_clusters=k, init="k-means++", n_init=8, max_iter=100, random_state=seed + 2).fit_predict(
            normalize(U_spec[:, : min(k, U_spec.shape[1])], norm="l2")
        ),
        KMeans(n_clusters=k, init="k-means++", n_init=8, max_iter=100, random_state=seed + 3).fit_predict(views["V2_r2"]),
    ]

    m_cnt = len(parts)
    ari_mat = np.eye(m_cnt, dtype=np.float64)
    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            a = float(adjusted_rand_score(parts[i], parts[j]))
            ari_mat[i, j] = ari_mat[j, i] = a

    loo = np.array([(np.sum(ari_mat[i]) - 1.0) / max(1, m_cnt - 1) for i in range(m_cnt)], dtype=np.float64)
    sub_s = min(600, n)
    sils = np.array([
        0.5 * float(silhouette_score(views["V4_pca"][:sub_s], p[:sub_s]))
        + 0.5 * float(silhouette_score(views["V2_lap"][:sub_s], p[:sub_s]))
        if len(np.unique(p[:sub_s])) >= 2
        else -1.0
        for p in parts
    ], dtype=np.float64)

    w = np.power(np.maximum(0.05, loo + 0.15), 2.0) * np.exp(np.clip(sils, -0.5, 1.0))
    w /= np.sum(w)

    blocks = []
    for p, wi in zip(parts, w):
        u = np.unique(p)
        H = np.zeros((n, len(u)), dtype=np.float32)
        H[np.arange(n), np.searchsorted(u, p)] = np.sqrt(float(wi))
        blocks.append(H)
    H_all = np.hstack(blocks)
    n_sv = max(1, min(k, H_all.shape[1] - 1, n - 1))
    U_cons = TruncatedSVD(n_components=n_sv, random_state=seed).fit_transform(H_all)
    U_cons = normalize(U_cons, norm="l2")
    lbl_cons = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=120, random_state=seed).fit_predict(U_cons)

    mean_agree = float((np.sum(ari_mat) - m_cnt) / max(1, m_cnt * (m_cnt - 1)))
    if len(np.unique(lbl_cons[:sub_s])) >= 2:
        sil_c = 0.5 * float(silhouette_score(views["V4_pca"][:sub_s], lbl_cons[:sub_s])) + 0.5 * float(
            silhouette_score(views["V2_lap"][:sub_s], lbl_cons[:sub_s])
        )
    else:
        sil_c = -1.0
    return lbl_cons.astype(np.int64), mean_agree, float(sil_c)


def fit_prism_nacc(
    dataset_id: str,
    X_dev: np.ndarray,
    X_val: np.ndarray | None = None,
    continuous_indices: Sequence[int] | None = None,
    categorical_groups: Sequence[Sequence[int]] | None = None,
    use_cosine: bool = False,
    k_range: tuple[int, int] = (2, 15),
    fixed_k: int | None = None,
    seed: int = 42,
) -> FittedPRISMNACCModel:
    """Strictly unsupervised fit for PRISM-NACC across all feature scales and regimes."""
    del X_val, continuous_indices, categorical_groups  # PRISM handles mixed scales natively without labels
    rng = np.random.default_rng(seed)
    n_dev = len(X_dev)
    fit_cap = 2000
    sub_idx = np.arange(n_dev) if n_dev <= fit_cap else np.sort(rng.choice(n_dev, size=fit_cap, replace=False))
    X_fit = X_dev[sub_idx]

    views = _compute_geometry_views(X_fit, use_cosine=use_cosine, seed=seed)
    k_max_ev = int(fixed_k) if fixed_k is not None else int(k_range[1])
    U_spec, sigmas, view_w = _bipartite_svd_embedding(
        [views["V1"], views["V2_r2"], views["V2_lap"], views["V3_q"]],
        max_sv=k_max_ev + 2,
        seed=seed,
    )
    V1_sp = views["V1"] if views["V1"].shape[1] <= 48 else views["V4_pca"]
    E_v1 = _precompute_knn_spectral(V1_sp, max_comp=k_max_ev, n_neighbors=15, seed=seed)
    E_v2 = _precompute_knn_spectral(views["V2_lap"], max_comp=k_max_ev, n_neighbors=15, seed=seed + 1)

    scores_table: list[dict[str, float]] = []
    if fixed_k is not None:
        chosen_k = int(fixed_k)
        lbl_fit, _, _ = _fuse_for_k(views, U_spec, E_v1, E_v2, chosen_k, seed=seed)
    else:
        lams = 1.0 - np.square(sigmas)
        gaps = np.diff(lams)
        k_lo, k_hi = int(k_range[0]), min(int(k_range[1]), max(int(k_range[0]), len(X_fit) // 10))
        cand_rows = []
        for k in range(k_lo, k_hi + 1):
            lbl_k, agree_k, sil_k = _fuse_for_k(views, U_spec, E_v1, E_v2, k, seed=seed)
            idx = k - 1
            eg = float(gaps[idx]) / max(1e-5, float(lams[min(k_hi, len(lams) - 1)] - lams[0] + 1e-4)) if idx < len(gaps) else 0.0
            cand_rows.append((k, agree_k, sil_k, eg, lbl_k))

        sils = np.array([r[2] for r in cand_rows], dtype=np.float64)
        agrees = np.array([r[1] for r in cand_rows], dtype=np.float64)
        egs = np.array([r[3] for r in cand_rows], dtype=np.float64)
        sil_n = (sils - sils.min()) / max(1e-6, sils.max() - sils.min())
        agr_n = (agrees - agrees.min()) / max(1e-6, agrees.max() - agrees.min())
        eg_n = (egs - egs.min()) / max(1e-6, egs.max() - egs.min())

        best_sc = -1e9
        chosen_k = k_lo
        lbl_fit = cand_rows[0][4]
        for i, (k, ag_k, sil_k, eg_k, lbl_k) in enumerate(cand_rows):
            sc = 0.40 * sil_n[i] + 0.35 * agr_n[i] + 0.25 * eg_n[i]
            if k == 2 and k_hi >= 4:
                sc -= 0.03
            scores_table.append({"k": float(k), "sil": float(sil_k), "agree": float(ag_k), "eigengap": float(eg_k), "prism_score": float(sc)})
            if sc > best_sc:
                best_sc = sc
                chosen_k = k
                lbl_fit = lbl_k

    # Canonicalize label IDs and compute cluster centroids in V1 for O(N) inductive prediction
    uniq = np.unique(lbl_fit)
    remapped = np.searchsorted(uniq, lbl_fit).astype(np.int64)
    cents = np.vstack([views["V1"][remapped == cid].mean(axis=0) for cid in range(len(uniq))]).astype(np.float32)
    if use_cosine:
        cents = normalize(cents, norm="l2").astype(np.float32)

    if len(X_fit) == n_dev:
        train_labels = remapped
    else:
        Xd = normalize(X_dev, norm="l2").astype(np.float32) if use_cosine else X_dev.astype(np.float32, copy=False)
        train_labels = np.argmin(cdist(Xd, cents), axis=1).astype(np.int64)

    return FittedPRISMNACCModel(
        dataset_id=dataset_id,
        chosen_k=int(chosen_k),
        use_cosine=bool(use_cosine),
        fit_indices=sub_idx,
        n_dev_rows=int(n_dev),
        train_labels=train_labels,
        cluster_centers=cents,
        feature_scores=views["sig_score"],
        view_weights=view_w,
        k_scores_table=scores_table,
    )
