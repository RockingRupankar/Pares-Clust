"""Comprehensive conventional clustering baseline suite across all paradigm families."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import skfuzzy as fuzz
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from sklearn.cluster import (
    AgglomerativeClustering,
    DBSCAN,
    HDBSCAN,
    KMeans,
    MiniBatchKMeans,
    OPTICS,
    SpectralClustering,
)
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


CENTROID_ALGORITHMS = ["kmeans", "kmeans_pp", "minibatch_kmeans", "mwk_means", "trimmed_kmeans"]
PROBABILISTIC_FUZZY_ALGORITHMS = ["gmm", "bgmm", "fcm"]
HIERARCHICAL_ALGORITHMS = ["ward", "average_linkage", "complete_linkage"]
DENSITY_ALGORITHMS = ["dbscan", "hdbscan", "optics"]
GRAPH_DEEP_ALGORITHMS = ["spectral_rbf", "louvain_knn", "dec_ae"]

ALL_CONVENTIONAL_ALGORITHMS = (
    CENTROID_ALGORITHMS
    + PROBABILISTIC_FUZZY_ALGORITHMS
    + HIERARCHICAL_ALGORITHMS
    + DENSITY_ALGORITHMS
    + GRAPH_DEEP_ALGORITHMS
)


def _fit_mwk_means(X: np.ndarray, n_clusters: int, p: float = 1.8, max_iter: int = 25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Minkowski Weighted K-Means (de Amorim & Mirkin 2012)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    km0 = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3, max_iter=30, batch_size=min(2048, n)).fit(X)
    labels = km0.labels_.copy()
    centers = km0.cluster_centers_.copy()
    weights = np.full((n_clusters, d), 1.0 / d, dtype=np.float64)

    for _ in range(max_iter):
        # Assign under weighted L_p metric (fast vectorized L2-proxy on weighted features if p!=2 else exact)
        dists = np.zeros((n, n_clusters), dtype=np.float64)
        for k in range(n_clusters):
            diff = np.abs(X - centers[k]) ** p
            dists[:, k] = np.dot(diff, weights[k] ** p)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(n_clusters):
            pts = X[labels == k]
            if len(pts) == 0:
                centers[k] = X[rng.integers(0, n)]
                continue
            centers[k] = pts.mean(axis=0)
            disp = np.sum(np.abs(pts - centers[k]) ** p, axis=0) + 1e-8
            inv = (1.0 / disp) ** (1.0 / max(p - 1.0, 0.25))
            weights[k] = inv / np.sum(inv)
    return labels.astype(np.int64), weights.mean(axis=0)


def _fit_trimmed_kmeans(X: np.ndarray, n_clusters: int, trim_frac: float = 0.05, max_iter: int = 25, seed: int = 42) -> np.ndarray:
    """Impartial Trimmed K-Means (Cuesta-Albertos et al. 1997)."""
    n = len(X)
    km0 = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3, max_iter=30, batch_size=min(2048, n)).fit(X)
    centers = km0.cluster_centers_.astype(np.float64)
    n_keep = max(n_clusters + 1, int(np.floor((1.0 - trim_frac) * n)))

    labels = km0.labels_.astype(np.int64)
    for _ in range(max_iter):
        dmat = cdist(X, centers, metric="sqeuclidean")
        min_d = np.min(dmat, axis=1)
        cand = np.argmin(dmat, axis=1)
        thresh = np.partition(min_d, n_keep - 1)[n_keep - 1]
        inliers = min_d <= thresh
        new_centers = centers.copy()
        for k in range(n_clusters):
            pts = X[(cand == k) & inliers]
            if len(pts) > 0:
                new_centers[k] = pts.mean(axis=0)
        if np.allclose(new_centers, centers, atol=1e-4):
            labels = np.where(inliers, cand, -1)
            break
        centers = new_centers
        labels = np.where(inliers, cand, -1)
    return labels.astype(np.int64)


def _fit_louvain_knn(X: np.ndarray, k_neighbors: int = 15, resolution: float = 1.0, seed: int = 42, use_cosine: bool = True) -> np.ndarray:
    """k-NN similarity graph + Louvain modularity community detection (scalable O(N*k))."""
    n = len(X)
    Xf = normalize(X, norm="l2") if use_cosine else X
    k_eff = min(max(3, k_neighbors), max(2, n - 1))
    nn_fit = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=1).fit(Xf)
    dists, nbrs = nn_fit.kneighbors(Xf)
    sigma = float(np.median(dists[:, -1]) + 1e-6)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        di = dists[i, 1:]
        wi = np.exp(-(di ** 2) / (2.0 * sigma * sigma))
        for j, w in zip(nbrs[i, 1:], wi):
            if i != int(j):
                G.add_edge(int(i), int(j), weight=float(w))

    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    labels = np.full(n, -1, dtype=np.int64)
    for cid, cnodes in enumerate(sorted(comms, key=len, reverse=True)):
        for u in cnodes:
            labels[u] = cid
    return labels


class _DECNet(nn.Module):
    def __init__(self, in_dim: int, hid: int = 128, latent: int = 24) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, max(32, hid // 2)),
            nn.ReLU(),
            nn.Linear(max(32, hid // 2), latent),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent, max(32, hid // 2)),
            nn.ReLU(),
            nn.Linear(max(32, hid // 2), hid),
            nn.ReLU(),
            nn.Linear(hid, in_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        x_hat = self.dec(z)
        return z, x_hat


def _fit_dec_ae(X: np.ndarray, n_clusters: int, seed: int = 42, epochs_pre: int = 18, epochs_dec: int = 12) -> np.ndarray:
    """Unsupervised Deep Embedded Clustering (Xie et al. 2016) trained cleanly without labels."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    X_fit = X if n <= 15000 else X[rng.choice(n, 15000, replace=False)]
    xt = torch.from_numpy(X_fit.astype(np.float32))
    latent_dim = min(32, max(8, d // 2))
    model = _DECNet(d, hid=min(256, max(64, d)), latent=latent_dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bs = min(512, len(xt))

    model.train()
    for _ in range(epochs_pre):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), bs):
            xb = xt[perm[i : i + bs]]
            _, xh = model(xb)
            loss = nn.functional.mse_loss(xh, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        z0 = model.enc(xt).cpu().numpy()
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(z0)
    mu = nn.Parameter(torch.from_numpy(km.cluster_centers_.astype(np.float32)))
    opt_dec = torch.optim.Adam(list(model.enc.parameters()) + [mu], lr=5e-4)

    for _ in range(epochs_dec):
        model.eval()
        with torch.no_grad():
            z_all = model.enc(xt)
            dist2 = torch.sum((z_all.unsqueeze(1) - mu.unsqueeze(0)) ** 2, dim=2)
            q = 1.0 / (1.0 + dist2)
            q = q / q.sum(dim=1, keepdim=True)
            p = (q ** 2) / q.sum(dim=0, keepdim=True)
            p = (p / p.sum(dim=1, keepdim=True)).detach()

        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), bs):
            idx = perm[i : i + bs]
            zb = model.enc(xt[idx])
            dist2 = torch.sum((zb.unsqueeze(1) - mu.unsqueeze(0)) ** 2, dim=2)
            qb = 1.0 / (1.0 + dist2)
            qb = qb / qb.sum(dim=1, keepdim=True)
            kl = torch.sum(p[idx] * torch.log((p[idx] + 1e-8) / (qb + 1e-8)), dim=1).mean()
            opt_dec.zero_grad()
            kl.backward()
            opt_dec.step()

    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, n, 2048):
            zb = model.enc(torch.from_numpy(X[i : i + 2048].astype(np.float32)))
            dist2 = torch.sum((zb.unsqueeze(1) - mu.unsqueeze(0)) ** 2, dim=2)
            preds.append(torch.argmin(dist2, dim=1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64)


def run_conventional_algorithm(
    algorithm: str,
    X: np.ndarray,
    n_clusters: int = 6,
    seed: int = 42,
    use_cosine: bool = False,
    subset_cap: int = 5000,
) -> dict[str, Any]:
    """Run any baseline clustering algorithm returning cluster labels & metadata cleanly."""
    n, d = X.shape
    X_in = normalize(X, norm="l2").astype(np.float32) if use_cosine else X.astype(np.float32, copy=False)

    if algorithm == "kmeans":
        lbl = KMeans(n_clusters=n_clusters, init="random", n_init=10, max_iter=200, random_state=seed).fit_predict(X_in)
    elif algorithm == "kmeans_pp":
        lbl = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, max_iter=200, random_state=seed).fit_predict(X_in)
    elif algorithm == "minibatch_kmeans":
        lbl = MiniBatchKMeans(
            n_clusters=n_clusters, init="k-means++", n_init=5, max_iter=150,
            batch_size=min(2048, n), random_state=seed,
        ).fit_predict(X_in)
    elif algorithm == "mwk_means":
        lbl, _ = _fit_mwk_means(X_in, n_clusters=n_clusters, seed=seed)
    elif algorithm == "trimmed_kmeans":
        lbl = _fit_trimmed_kmeans(X_in, n_clusters=n_clusters, trim_frac=0.05, seed=seed)
    elif algorithm == "gmm":
        X_g = (X_in[:, : min(d, 64)] if d > 128 else X_in).astype(np.float64)
        for reg in (1e-4, 1e-2, 1e-1):
            try:
                lbl = GaussianMixture(n_components=n_clusters, covariance_type="diag", reg_covar=reg, max_iter=120, random_state=seed).fit_predict(X_g)
                break
            except ValueError:
                lbl = None
        if lbl is None:
            lbl = MiniBatchKMeans(n_clusters=n_clusters, n_init=3, random_state=seed).fit_predict(X_g)
    elif algorithm == "bgmm":
        X_g = (X_in[:, : min(d, 64)] if d > 128 else X_in).astype(np.float64)
        for reg in (1e-4, 1e-2, 1e-1):
            try:
                lbl = BayesianGaussianMixture(n_components=n_clusters, covariance_type="diag", reg_covar=reg, max_iter=120, random_state=seed).fit_predict(X_g)
                break
            except ValueError:
                lbl = None
        if lbl is None:
            lbl = MiniBatchKMeans(n_clusters=n_clusters, n_init=3, random_state=seed).fit_predict(X_g)
    elif algorithm == "fcm":
        X_f = X_in if n <= 25000 else X_in[:25000]
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(X_f.T, c=n_clusters, m=1.75, error=1e-4, maxiter=100, seed=seed)
        if n <= 25000:
            lbl = np.argmax(u, axis=0)
        else:
            dists = cdist(X_in, cntr)
            lbl = np.argmin(dists, axis=1)
    elif algorithm in {"ward", "average_linkage", "complete_linkage"}:
        linkage = {"ward": "ward", "average_linkage": "average", "complete_linkage": "complete"}[algorithm]
        if n <= subset_cap:
            lbl = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage).fit_predict(X_in)
        else:
            # Scalable landmark hierarchical extension via MiniBatch landmarks + nearest-centroid
            rng = np.random.default_rng(seed)
            sub_idx = rng.choice(n, size=subset_cap, replace=False)
            sub_lbl = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage).fit_predict(X_in[sub_idx])
            cents = np.vstack([X_in[sub_idx][sub_lbl == k].mean(axis=0) for k in range(n_clusters)])
            lbl = np.argmin(cdist(X_in, cents), axis=1)
    elif algorithm == "dbscan":
        sub_fit = X_in if n <= subset_cap else X_in[np.random.default_rng(seed).choice(n, subset_cap, replace=False)]
        k_nn = min(10, max(2, len(sub_fit) - 1))
        sub = sub_fit[: min(len(sub_fit), 3000)]
        dists, _ = NearestNeighbors(n_neighbors=k_nn).fit(sub).kneighbors(sub)
        eps = float(np.quantile(dists[:, -1], 0.65))
        sub_lbl = DBSCAN(eps=max(eps, 1e-4), min_samples=max(5, int(np.log2(max(len(sub_fit), 8))))).fit_predict(sub_fit)
        if len(sub_fit) == n:
            lbl = sub_lbl
        else:
            uniq = [u for u in np.unique(sub_lbl) if u >= 0]
            if len(uniq) >= 1:
                cents = np.vstack([sub_fit[sub_lbl == k].mean(axis=0) for k in uniq])
                lbl = np.array(uniq, dtype=np.int64)[np.argmin(cdist(X_in, cents), axis=1)]
            else:
                lbl = np.full(n, -1, dtype=np.int64)
    elif algorithm == "hdbscan":
        if n <= subset_cap:
            lbl = HDBSCAN(min_cluster_size=max(15, int(0.01 * n)), min_samples=5).fit_predict(X_in)
        else:
            sub_idx = np.random.default_rng(seed).choice(n, size=subset_cap, replace=False)
            sub_fit = X_in[sub_idx]
            sub_lbl = HDBSCAN(min_cluster_size=max(15, int(0.01 * subset_cap)), min_samples=5).fit_predict(sub_fit)
            uniq = [u for u in np.unique(sub_lbl) if u >= 0]
            if len(uniq) >= 1:
                cents = np.vstack([sub_fit[sub_lbl == k].mean(axis=0) for k in uniq])
                lbl = np.array(uniq, dtype=np.int64)[np.argmin(cdist(X_in, cents), axis=1)]
            else:
                lbl = np.full(n, -1, dtype=np.int64)
    elif algorithm == "optics":
        if n > min(subset_cap, 2500):
            rng = np.random.default_rng(seed)
            sub_idx = rng.choice(n, size=min(subset_cap, 2500), replace=False)
            sub_lbl = OPTICS(min_samples=10, xi=0.05).fit_predict(X_in[sub_idx])
            uniq = [u for u in np.unique(sub_lbl) if u >= 0]
            if len(uniq) >= 2:
                cents = np.vstack([X_in[sub_idx][sub_lbl == k].mean(axis=0) for k in uniq])
                lbl = np.array(uniq, dtype=np.int64)[np.argmin(cdist(X_in, cents), axis=1)]
            else:
                lbl = np.zeros(n, dtype=np.int64)
        else:
            lbl = OPTICS(min_samples=10, xi=0.05).fit_predict(X_in)
    elif algorithm == "spectral_rbf":
        if n <= min(subset_cap, 3500):
            lbl = SpectralClustering(n_clusters=n_clusters, affinity="nearest_neighbors", n_neighbors=15, random_state=seed, assign_labels="kmeans").fit_predict(X_in)
        else:
            # Landmark spectral approximation
            rng = np.random.default_rng(seed)
            sub_idx = rng.choice(n, size=2500, replace=False)
            sub_lbl = SpectralClustering(n_clusters=n_clusters, affinity="nearest_neighbors", n_neighbors=15, random_state=seed, assign_labels="kmeans").fit_predict(X_in[sub_idx])
            cents = np.vstack([X_in[sub_idx][sub_lbl == k].mean(axis=0) for k in range(n_clusters)])
            lbl = np.argmin(cdist(X_in, cents), axis=1)
    elif algorithm == "louvain_knn":
        res = 1.0 if n_clusters <= 4 else (1.5 if n_clusters <= 8 else 2.2)
        lbl = _fit_louvain_knn(X_in, k_neighbors=15, resolution=res, seed=seed, use_cosine=use_cosine or (d > 64))
    elif algorithm == "dec_ae":
        lbl = _fit_dec_ae(X_in, n_clusters=n_clusters, seed=seed)
    else:
        raise ValueError(f"Unknown clustering baseline: {algorithm!r}")

    return {"algorithm": algorithm, "labels": np.asarray(lbl, dtype=np.int64), "k_requested": int(n_clusters)}
