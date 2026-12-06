"""Module 7 (Stage-B Regime Gate): Adaptive Single-vs-Ensemble Unlabeled Validation Router."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

from nacc_nextgen.algorithm.views import generate_domain_safe_views
from nacc_nextgen.consensus.sr_abgc import run_sr_abgc
from nacc_nextgen.perturbations.generator import apply_perturbation
from nacc_nextgen.reliability.profiler import compute_sample_reliability


@dataclass
class RoutingDecision:
    use_ensemble: bool
    single_val_ari_mean: float
    single_val_ari_std: float
    ensemble_val_ari_mean: float
    ensemble_val_ari_std: float
    clean_core_fraction: float
    view_disagreement: float
    rationale: str


def route_single_vs_ensemble_stage_b(
    X_val: np.ndarray,
    feature_mask: np.ndarray,
    feature_gates: np.ndarray,
    n_clusters: int,
    use_cosine: bool = False,
    continuous_indices: Sequence[int] | None = None,
    categorical_groups: Sequence[Sequence[int]] | None = None,
    val_seeds: Sequence[int] = (201, 202, 203),
    n_views: int = 8,
    min_gain_tol: float = 0.004,
    max_std_inflation: float = 0.015,
) -> RoutingDecision:
    """Decide whether single stabilized clustering or SR-ABGC consensus wins on Stage-B perturbations.

    Strictly label-free: compares consistency against each path's own clean Stage-B reference partition
    under unseen Stage-B validation perturbations (feature_wise jitter, missing imputation, light outliers).
    """
    n_raw_d = X_val.shape[1]
    cont = continuous_indices if continuous_indices is not None else list(range(n_raw_d))
    cats = categorical_groups or []

    def _transform(X_in: np.ndarray) -> np.ndarray:
        Xs = (X_in * feature_gates[None, :])[:, feature_mask]
        return normalize(Xs, norm="l2").astype(np.float32) if use_cosine else Xs.astype(np.float32)

    X_clean_t = _transform(X_val)

    # Clean reference for Single path (Path S)
    km_clean = MiniBatchKMeans(n_clusters=n_clusters, init="k-means++", n_init=8, max_iter=150, batch_size=min(2048, len(X_clean_t)), random_state=val_seeds[0]).fit(X_clean_t)
    ref_single = km_clean.labels_

    # Clean reference for Ensemble path (Path E)
    ve_clean = generate_domain_safe_views(X_clean_t, n_clusters=n_clusters, n_views=n_views, seed=val_seeds[0], use_cosine=use_cosine)
    rel_clean = compute_sample_reliability(ve_clean.partitions, ve_clean.view_weights)
    ens_clean = run_sr_abgc(X_clean_t, ve_clean.partitions, ve_clean.view_weights, rel_clean.sample_scores, n_clusters=n_clusters, use_cosine=use_cosine, seed=val_seeds[0])
    ref_ens = ens_clean.labels

    val_mechs = [("feature_wise", 0.12), ("missing_imputation", 0.12), ("outlier_injection", 0.08)]
    s_aris, e_aris = [], []

    for m_i, (mech, lvl) in enumerate(val_mechs):
        for vseed in val_seeds[:2]:
            rng = np.random.default_rng(vseed + 50 * m_i)
            pres = apply_perturbation(X_val, mech, lvl, rng, cont, cats)
            Xp_t = _transform(pres.X)
            r_idx = pres.row_indices

            # Path S on perturbed
            lbl_s = MiniBatchKMeans(n_clusters=n_clusters, init="k-means++", n_init=5, max_iter=100, batch_size=min(2048, len(Xp_t)), random_state=vseed).fit_predict(Xp_t)
            s_aris.append(float(adjusted_rand_score(ref_single[r_idx], lbl_s)))

            # Path E on perturbed
            ve_p = generate_domain_safe_views(Xp_t, n_clusters=n_clusters, n_views=max(6, n_views // 2), seed=vseed + m_i, use_cosine=use_cosine)
            rel_p = compute_sample_reliability(ve_p.partitions, ve_p.view_weights)
            ens_p = run_sr_abgc(Xp_t, ve_p.partitions, ve_p.view_weights, rel_p.sample_scores, n_clusters=n_clusters, use_cosine=use_cosine, seed=vseed + m_i)
            e_aris.append(float(adjusted_rand_score(ref_ens[r_idx], ens_p.labels)))

    s_mean, s_std = float(np.mean(s_aris)), float(np.std(s_aris))
    e_mean, e_std = float(np.mean(e_aris)), float(np.std(e_aris))
    delta_mean = e_mean - s_mean
    delta_std = e_std - s_std
    view_disagree = float(1.0 - ve_clean.base_agreement)

    # First-principles Stage-B risk-adjusted utility: U = E[ARI] - 0.25 * Std[ARI]
    # Penalizes erratic perturbation variance (e.g. Covertype single +/-0.155) while guarding against false rejection of high-mean gains.
    u_single = s_mean - 0.25 * s_std
    u_ens = e_mean - 0.25 * e_std
    delta_u = u_ens - u_single

    use_ens = bool(delta_u >= min_gain_tol)
    if use_ens:
        rationale = f"Ensemble selected via Stage-B risk-adjusted utility (+{delta_u:.4f}: Ens={e_mean:.4f}+/-{e_std:.4f} vs Single={s_mean:.4f}+/-{s_std:.4f})"
    else:
        rationale = f"Single stabilized path selected (Stage-B Ens-Single U-delta={delta_u:+.4f}, avoiding consensus overhead/variance)"

    return RoutingDecision(
        use_ensemble=use_ens,
        single_val_ari_mean=s_mean,
        single_val_ari_std=s_std,
        ensemble_val_ari_mean=e_mean,
        ensemble_val_ari_std=e_std,
        clean_core_fraction=rel_clean.core_fraction,
        view_disagreement=view_disagree,
        rationale=rationale,
    )
