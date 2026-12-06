"""Unsupervised internal, post-hoc external, feature stability, and utility metrics."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def valid_cluster_mask(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    return labels >= 0


def count_effective_clusters(labels: np.ndarray) -> int:
    lbl = np.asarray(labels)
    u = np.unique(lbl[lbl >= 0])
    return int(len(u))


def sampled_dunn_index(X: np.ndarray, labels: np.ndarray, max_n: int = 1200, seed: int = 42) -> float:
    mask = labels >= 0
    X_v, l_v = X[mask], labels[mask]
    uniq = np.unique(l_v)
    if len(uniq) < 2 or len(X_v) < 4:
        return 0.0
    if len(X_v) > max_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_v), size=max_n, replace=False)
        X_v, l_v = X_v[idx], l_v[idx]
        uniq = np.unique(l_v)
        if len(uniq) < 2:
            return 0.0

    # Centroid / sample bounded approximation for speed and stability
    from scipy.spatial.distance import cdist

    centroids = np.vstack([X_v[l_v == c].mean(axis=0) for c in uniq])
    cdist_mat = cdist(centroids, centroids)
    np.fill_diagonal(cdist_mat, np.inf)
    min_inter = float(np.min(cdist_mat))
    max_intra = 0.0
    for c in uniq:
        pts = X_v[l_v == c]
        if len(pts) > 1:
            if len(pts) > 300:
                pts = pts[:300]
            diam = float(np.max(cdist(pts, pts)))
            if diam > max_intra:
                max_intra = diam
    if max_intra <= 1e-12:
        return 0.0
    return float(min_inter / max_intra)


def compute_internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    sample_limit: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    mask = labels >= 0
    noise_ratio = float(1.0 - np.mean(mask))
    k_eff = count_effective_clusters(labels)
    out = {
        "n_clusters": float(k_eff),
        "noise_ratio": noise_ratio,
        "silhouette": 0.0,
        "davies_bouldin": 10.0,
        "calinski_harabasz": 0.0,
        "dunn_index": 0.0,
    }
    if k_eff < 2 or int(mask.sum()) <= k_eff + 1:
        return out

    Xv, lv = X[mask], labels[mask]
    if len(Xv) > sample_limit:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(Xv), size=sample_limit, replace=False)
        Xs, ls = Xv[idx], lv[idx]
    else:
        Xs, ls = Xv, lv

    if len(np.unique(ls)) < 2:
        return out

    try:
        out["silhouette"] = float(silhouette_score(Xs, ls))
    except Exception:
        out["silhouette"] = 0.0
    try:
        out["davies_bouldin"] = float(davies_bouldin_score(Xs, ls))
    except Exception:
        out["davies_bouldin"] = 10.0
    try:
        out["calinski_harabasz"] = float(calinski_harabasz_score(Xs, ls))
    except Exception:
        out["calinski_harabasz"] = 0.0
    try:
        out["dunn_index"] = sampled_dunn_index(Xs, ls, max_n=min(1000, len(Xs)), seed=seed)
    except Exception:
        out["dunn_index"] = 0.0
    return out


def compute_external_metrics(y_true: np.ndarray, labels_pred: np.ndarray) -> dict[str, float]:
    """Post-hoc external evaluation ONLY. Ground-truth labels never enter clustering."""
    y_true = np.asarray(y_true, dtype=np.int64)
    labels_pred = np.asarray(labels_pred, dtype=np.int64)
    if len(y_true) == 0 or len(np.unique(labels_pred)) < 1:
        return {"ari": 0.0, "nmi": 0.0, "ami": 0.0, "cluster_acc": 0.0}

    ari = float(adjusted_rand_score(y_true, labels_pred))
    nmi = float(normalized_mutual_info_score(y_true, labels_pred))
    ami = float(adjusted_mutual_info_score(y_true, labels_pred))

    # Hungarian clustering accuracy on valid points
    mask = labels_pred >= 0
    if not mask.any():
        acc = 0.0
    else:
        yt = y_true[mask]
        yp = labels_pred[mask]
        u_t, inv_t = np.unique(yt, return_inverse=True)
        u_p, inv_p = np.unique(yp, return_inverse=True)
        conf = np.zeros((len(u_p), len(u_t)), dtype=np.int64)
        np.add.at(conf, (inv_p, inv_t), 1)
        r_ind, c_ind = linear_sum_assignment(-conf)
        acc = float(conf[r_ind, c_ind].sum() / len(y_true))
    return {"ari": ari, "nmi": nmi, "ami": ami, "cluster_acc": acc}


def pairwise_jaccard_and_kuncheva(masks: Sequence[np.ndarray]) -> tuple[float, float, float]:
    """Compute mean/std Jaccard and mean Kuncheva consistency index over binary feature masks."""
    m = len(masks)
    if m < 2:
        return 1.0, 0.0, 1.0
    d = len(masks[0])
    jaccards = []
    kunchevas = []
    for i in range(m):
        mi = np.asarray(masks[i], dtype=bool)
        for j in range(i + 1, m):
            mj = np.asarray(masks[j], dtype=bool)
            inter = float(np.logical_and(mi, mj).sum())
            union = float(np.logical_or(mi, mj).sum())
            jaccards.append(inter / union if union > 0 else 1.0)
            ki, kj = int(mi.sum()), int(mj.sum())
            if ki == 0 or ki == d or kj == 0 or kj == d:
                kunchevas.append(0.0)
            else:
                # Generalized Kuncheva / Nogueira-style fixed/variable size stability proxy
                k_bar = 0.5 * (ki + kj)
                denom = k_bar - (ki * kj) / d
                kunchevas.append((inter - (ki * kj) / d) / denom if abs(denom) > 1e-12 else 0.0)
    return float(np.mean(jaccards)), float(np.std(jaccards)), float(np.mean(kunchevas))
