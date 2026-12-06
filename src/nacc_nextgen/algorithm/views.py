"""Module 4 (PF-Views): Domain-safe perturbation-fingerprinted multi-view base clustering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from baselines.clustering.algorithms import _fit_mwk_means, _fit_trimmed_kmeans


@dataclass
class ViewEnsembleOutput:
    partitions: list[np.ndarray]
    view_weights: np.ndarray
    view_names: list[str]
    base_agreement: float


def generate_domain_safe_views(
    X: np.ndarray,
    n_clusters: int,
    n_views: int = 8,
    seed: int = 42,
    use_cosine: bool = False,
    feature_groups: Sequence[Sequence[int]] | None = None,
    clean_noise: float = 0.0,
) -> ViewEnsembleOutput:
    """Generate diverse, non-destructive base partitions avoiding blind RP/GMM collapse.

    Combines deterministic KMeans++, Trimmed KMeans (outlier-safe), Minkowski L1.6 KM,
    bootstrap-centroid fit, and mild within-group jitter views, filtered by consensus concordance.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    Xin = normalize(X, norm="l2").astype(np.float32) if use_cosine else X.astype(np.float32, copy=False)
    if clean_noise > 0:
        Xin = Xin + rng.normal(0.0, clean_noise, size=Xin.shape).astype(np.float32) * (np.std(Xin, axis=0)[None, :] + 1e-6)

    parts: list[np.ndarray] = []
    names: list[str] = []

    for m in range(n_views):
        vseed = seed + 37 * m
        vrng = np.random.default_rng(vseed)
        kind = m % 4
        if kind == 0:
            # KMeans++ with diverse seed
            km = MiniBatchKMeans(n_clusters=n_clusters, init="k-means++", n_init=5, max_iter=120, batch_size=min(2048, n), random_state=vseed)
            lbl = km.fit_predict(Xin)
            names.append(f"kmpp_{m}")
        elif kind == 1:
            # Bootstrap 85% sample -> nearest centroid assignment (sample-stability aware)
            sub_idx = vrng.choice(n, size=max(n_clusters * 3, int(0.85 * n)), replace=False)
            km = MiniBatchKMeans(n_clusters=n_clusters, init="k-means++", n_init=4, max_iter=100, batch_size=min(2048, len(sub_idx)), random_state=vseed)
            km.fit(Xin[sub_idx])
            lbl = np.argmin(cdist(Xin, km.cluster_centers_), axis=1)
            names.append(f"boot85_{m}")
        elif kind == 2:
            # Trimmed K-Means or L1.6 Minkowski Weighted KM (alternates even/odd cycles)
            if (m // 4) % 2 == 0:
                sub = Xin if n <= 3000 else Xin[vrng.choice(n, 3000, replace=False)]
                lbl_s = _fit_trimmed_kmeans(sub, n_clusters=n_clusters, trim_frac=0.04, max_iter=14, seed=vseed)
                cents = [sub[lbl_s == c].mean(axis=0) if (lbl_s == c).any() else sub[vrng.integers(0, len(sub))] for c in range(n_clusters)]
                lbl = np.argmin(cdist(Xin, np.vstack(cents)), axis=1)
                names.append(f"trimmed_{m}")
            else:
                sub = Xin if n <= 3000 else Xin[vrng.choice(n, 3000, replace=False)]
                lbl_s, _ = _fit_mwk_means(sub, n_clusters=n_clusters, p=1.6, max_iter=12, seed=vseed)
                cents = [sub[lbl_s == c].mean(axis=0) if (lbl_s == c).any() else sub[0] for c in range(n_clusters)]
                lbl = np.argmin(cdist(Xin, np.vstack(cents)), axis=1)
                names.append(f"mwk_{m}")
        else:
            # High-coverage normalized/perturbed centroid view (preserves >=95% columns to prevent double pruning!)
            if d >= 10:
                keep = vrng.random(d) < 0.95
                if keep.sum() < max(2, d - 1):
                    keep[vrng.choice(d, size=max(2, d - 1), replace=False)] = True
                X_sub = Xin[:, keep]
            else:
                X_sub = Xin
            km = MiniBatchKMeans(n_clusters=n_clusters, init="k-means++", n_init=5, max_iter=100, batch_size=min(2048, n), random_state=vseed + 11)
            lbl = km.fit_predict(X_sub)
            names.append(f"kmpp_sub95_{m}")
        parts.append(np.asarray(lbl, dtype=np.int64))

    # Leave-one-out concordance + non-degenerate quality scoring
    sub = np.arange(n) if n <= 1500 else rng.choice(n, size=1500, replace=False)
    agrees = np.zeros(n_views, dtype=np.float64)
    sils = np.zeros(n_views, dtype=np.float64)
    for i in range(n_views):
        pi = parts[i][sub]
        agrees[i] = float(np.mean([adjusted_rand_score(pi, parts[j][sub]) for j in range(n_views) if j != i])) if n_views > 1 else 1.0
        if len(np.unique(pi[pi >= 0])) >= 2:
            try:
                sils[i] = max(0.0, 0.5 * (float(silhouette_score(Xin[sub], pi)) + 1.0))
            except Exception:
                sils[i] = 0.25
    # Exponentially suppress severe outlier partitions (< 0.4 median agreement) rather than letting them poison votes
    med_ag = float(np.median(agrees))
    penalty = np.where(agrees < 0.6 * med_ag, 0.25, 1.0)
    raw_w = np.maximum(1e-4, (0.70 * np.maximum(agrees, 0.0) + 0.30 * sils) * penalty)
    weights = raw_w / np.sum(raw_w)

    return ViewEnsembleOutput(
        partitions=parts,
        view_weights=weights,
        view_names=names,
        base_agreement=float(np.mean(agrees)),
    )
