"""Module 1 & 2 (DeGSA-FS): Mixed-type Dispersion Gates + Spectral Dependency-Group Feature Stability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from nacc_nextgen.perturbations.generator import apply_perturbation


@dataclass
class DependencyGroupProfile:
    groups: list[list[int]]
    feature_scores: np.ndarray        # Composite unsupervised signal & perturbation survival score in [0, 1]
    feature_gates: np.ndarray         # Mixed-type robust soft weights in [0.15, 1.0]
    outlier_susceptibility: np.ndarray
    n_groups: int


def compute_mixed_feature_gates(
    X: np.ndarray,
    continuous_indices: Sequence[int] | None = None,
    categorical_groups: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Compute mixed-type feature signal gates without collapsing sparse binary one-hot features."""
    n, d = X.shape
    cont = set(continuous_indices if continuous_indices is not None else range(d))
    raw_disp = np.zeros(d, dtype=np.float64)

    for j in range(d):
        col = X[:, j].astype(np.float64)
        if j in cont:
            med = float(np.median(col))
            mad = float(np.median(np.abs(col - med))) * 1.4826
            q75, q25 = np.percentile(col, [75, 25])
            iqr = float(q75 - q25) * 0.7413
            # Robust trimmed std guards against zero MAD in skewed continuous distributions while penalizing wild spikes
            lo, hi = np.percentile(col, [2.5, 97.5])
            tstd = float(np.std(np.clip(col, lo, hi)))
            raw_disp[j] = 0.5 * max(mad, iqr) + 0.5 * tstd
        else:
            # Binary / categorical one-hot Bernoulli variance sqrt(p(1-p))
            p = float(np.clip(np.mean(col > 0.5), 0.0, 1.0))
            raw_disp[j] = float(np.sqrt(max(0.0, p * (1.0 - p))) * 2.0)

    pos_vals = raw_disp[raw_disp > 1e-8]
    med_disp = float(np.median(pos_vals)) if len(pos_vals) > 0 else 1.0
    z = (raw_disp / max(med_disp, 1e-8)) - 0.35
    gates = 1.0 / (1.0 + np.exp(-2.0 * z))
    return np.clip(gates, 0.65, 1.0).astype(np.float32)


def build_dependency_groups(
    X: np.ndarray,
    continuous_indices: Sequence[int] | None = None,
    categorical_groups: Sequence[Sequence[int]] | None = None,
    corr_threshold: float = 0.85,
    max_samples: int = 3000,
    seed: int = 42,
) -> DependencyGroupProfile:
    """Discover correlated feature dependency groups + Stage-A perturbation survival scores strictly unlabeled."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    Xs = X if n <= max_samples else X[rng.choice(n, size=max_samples, replace=False)]

    # 1. Mixed-type gates
    gates = compute_mixed_feature_gates(Xs, continuous_indices, categorical_groups)

    # 2. Outlier susceptibility & Stage-A perturbation rank/variance retention per feature
    std_raw = np.std(Xs, axis=0) + 1e-6
    lo = np.percentile(Xs, 2.0, axis=0)
    hi = np.percentile(Xs, 98.0, axis=0)
    std_trim = np.std(np.clip(Xs, lo, hi), axis=0) + 1e-6
    outlier_ratio = np.clip(std_raw / std_trim - 1.0, 0.0, 3.0) / 3.0

    # Stage-A mini perturbation survival (variance & correlation preservation vs clean Xs)
    ret_scores = np.zeros(d, dtype=np.float64)
    p1 = apply_perturbation(Xs, "gaussian", 0.15, np.random.default_rng(seed + 101), continuous_indices, categorical_groups).X
    p2 = apply_perturbation(Xs, "subsample", 0.80, np.random.default_rng(seed + 102), continuous_indices, categorical_groups).X
    for j in range(d):
        # Signal-to-noise preservation under 0.15 Gaussian perturbation
        diff_var = float(np.var(p1[:, j] - Xs[:, j]))
        tot_var = float(np.var(Xs[:, j])) + 1e-8
        snr_j = max(0.0, 1.0 - diff_var / (tot_var + diff_var + 1e-8))
        # Distribution shift stability under subsampling
        med_diff = abs(float(np.median(p2[:, j])) - float(np.median(Xs[:, j]))) / float(std_trim[j])
        sub_j = float(np.exp(-med_diff))
        ret_scores[j] = 0.60 * snr_j + 0.40 * sub_j

    # Multi-exponent Minkowski feature relevance weighting (inspired by Zhang & de Amorim 2026) on compact Stage-A subsample
    mwk_w = np.zeros(d, dtype=np.float64)
    try:
        from baselines.clustering.algorithms import _fit_mwk_means
        Xm = Xs if len(Xs) <= 1200 else Xs[rng.choice(len(Xs), 1200, replace=False)]
        k_probe = max(2, min(6, d))
        for pi, p_exp in enumerate((1.5, 3.0)):
            _, wp = _fit_mwk_means(Xm, n_clusters=k_probe, p=p_exp, max_iter=10, seed=seed + pi)
            mwk_w += wp / max(1e-8, float(np.max(wp)))
        mwk_w /= 2.0
    except Exception:
        mwk_w = gates.astype(np.float64)

    comp_scores = (0.30 * gates + 0.30 * ret_scores + 0.25 * mwk_w + 0.15 * (1.0 - outlier_ratio)).astype(np.float32)
    # Normalize continuous vs categorical groups symmetrically so mixed binary columns never crowd out all continuous terrain/flow axes
    if categorical_groups and continuous_indices is not None and len(continuous_indices) > 0:
        cont_arr = np.asarray(list(continuous_indices), dtype=np.int64)
        cat_set = set(range(d)) - set(cont_arr.tolist())
        if len(cont_arr) > 1:
            cs = comp_scores[cont_arr]
            c_min, c_max = float(np.min(cs)), float(np.max(cs))
            if (c_max - c_min) > 1e-6:
                comp_scores[cont_arr] = (0.35 + 0.65 * (cs - c_min) / (c_max - c_min)).astype(np.float32)
        if cat_set:
            cat_arr = np.asarray(sorted(cat_set), dtype=np.int64)
            bs = comp_scores[cat_arr]
            b_min, b_max = float(np.min(bs)), float(np.max(bs))
            if (b_max - b_min) > 1e-6:
                comp_scores[cat_arr] = (0.15 + 0.70 * (bs - b_min) / (b_max - b_min)).astype(np.float32)

    # 3. Correlated feature grouping via Agglomerative Clustering on 1 - |rho|
    if d <= 2:
        groups = [[i] for i in range(d)]
    else:
        stds = np.std(Xs, axis=0)
        valid = stds > 1e-8
        corr = np.eye(d, dtype=np.float64)
        if valid.sum() > 1:
            c = np.corrcoef(Xs[:, valid], rowvar=False)
            c = np.nan_to_num(np.abs(c), nan=0.0)
            c = np.clip(c, 0.0, 1.0)
            np.fill_diagonal(c, 1.0)
            iv = np.where(valid)[0]
            corr[np.ix_(iv, iv)] = c
        dist = np.clip(1.0 - corr, 0.0, 1.0)
        np.fill_diagonal(dist, 0.0)
        # Adaptive threshold: tighter on low-d; merge residual blocks to at most 16 coherent functional dependency groups
        eff_thresh = 1.0 - (corr_threshold if d > 24 else min(corr_threshold, 0.80))
        agg = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=eff_thresh,
        ).fit(dist)
        if len(np.unique(agg.labels_)) > 16 and d > 16 and corr_threshold < 0.99:
            agg = AgglomerativeClustering(
                n_clusters=16,
                metric="precomputed",
                linkage="average",
            ).fit(dist)
        raw_groups: dict[int, list[int]] = {}
        for feat_i, gid in enumerate(agg.labels_):
            raw_groups.setdefault(int(gid), []).append(feat_i)

        # Rank features inside each group descending by comp_scores, and order groups descending by group mean survival score!
        groups = []
        scored_groups = []
        for gid in raw_groups:
            feats = sorted(raw_groups[gid], key=lambda f: float(comp_scores[f]), reverse=True)
            scored_groups.append((float(np.mean(comp_scores[feats])), feats))
        scored_groups.sort(key=lambda x: x[0], reverse=True)
        for _, feats in scored_groups:
            groups.append(feats)

    return DependencyGroupProfile(
        groups=groups,
        feature_scores=comp_scores,
        feature_gates=gates,
        outlier_susceptibility=outlier_ratio.astype(np.float32),
        n_groups=len(groups),
    )


def decode_group_mask(
    profile: DependencyGroupProfile,
    group_bits: np.ndarray,
    backup_level: int,
    min_features: int = 4,
) -> np.ndarray:
    """Decode group switches + within-group backup level into a fault-tolerant feature mask.

    backup_level=0: top-1 anchor per active group (still adds 1 backup for small-d datasets if len(grp)>=2)
    backup_level=1: top-2 per active group (fault-tolerant backup against block_burst_dropout / corruption)
    backup_level=2: top-ceil(|grp|/2) or all group features
    """
    d = len(profile.feature_scores)
    mask = np.zeros(d, dtype=bool)
    for g_idx, grp in enumerate(profile.groups):
        if group_bits[g_idx]:
            if backup_level == 0:
                k_take = min(len(grp), max(1, int(np.ceil(0.35 * len(grp))))) if d > 24 else min(len(grp), 2)
            elif backup_level == 1:
                k_take = min(len(grp), max(2, int(np.ceil(0.65 * len(grp))))) if d > 24 else min(len(grp), 3)
            else:
                k_take = len(grp)
            for f in grp[:k_take]:
                mask[f] = True

    min_req = min(d, max(min_features, int(np.ceil(0.30 * d)) if d <= 24 else min_features))
    if int(mask.sum()) < min_req:
        order = np.argsort(profile.feature_scores)[::-1]
        for f in order:
            mask[f] = True
            if int(mask.sum()) >= min_req:
                break
    return mask
