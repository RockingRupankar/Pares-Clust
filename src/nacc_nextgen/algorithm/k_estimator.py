"""Module 3 (SR-K): Stability-Calibrated Multi-Resolution K Estimation without Silhouette K=2 Collapse."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import normalize


@dataclass
class KSelectionResult:
    best_k: int
    plausible_k_range: list[int]
    scores_table: list[dict[str, float]]


def _prediction_strength(X_tr: np.ndarray, X_te: np.ndarray, k: int, seed: int) -> float:
    """Tibshirani & Walther (2005) cross-validated cluster prediction strength with robust 20th-pct guard."""
    km_tr = KMeans(n_clusters=k, init="k-means++", n_init=4, max_iter=80, random_state=seed).fit(X_tr)
    km_te = KMeans(n_clusters=k, init="k-means++", n_init=4, max_iter=80, random_state=seed + 17).fit(X_te)
    lbl_te_native = km_te.labels_
    lbl_te_pred = np.argmin(cdist(X_te, km_tr.cluster_centers_), axis=1)

    strengths = []
    for c in range(k):
        idx = np.where(lbl_te_native == c)[0]
        if len(idx) < 4:
            strengths.append(0.0)
            continue
        preds_c = lbl_te_pred[idx]
        counts = np.bincount(preds_c, minlength=k).astype(np.float64)
        m = float(len(idx))
        co_pairs = float(np.sum(counts * (counts - 1.0)))
        strengths.append(co_pairs / max(1.0, m * (m - 1.0)))
    if not strengths:
        return 0.0
    q20 = float(np.percentile(strengths, 20))
    return float(0.55 * q20 + 0.45 * np.median(strengths))


def estimate_stable_k(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 12,
    use_cosine: bool = False,
    n_splits: int = 3,
    max_samples: int = 3000,
    seed: int = 42,
) -> KSelectionResult:
    """Select cluster count K strictly without labels using stability + prediction strength + elbow curvature.

    Specifically eliminates raw Silhouette's K=2 collapse while suppressing spurious noise splits
    where out-of-fold prediction strength drops sharply.
    """
    rng = np.random.default_rng(seed)
    n = len(X)
    Xs = X if n <= max_samples else X[rng.choice(n, size=max_samples, replace=False)]
    if use_cosine:
        Xs = normalize(Xs, norm="l2").astype(np.float32)
    # Fast spectral-preserving PCA compression for high-dim K-stability sweep (strictly unsupervised)
    if Xs.shape[1] > 48:
        Xs_eval = PCA(n_components=min(32, Xs.shape[1], len(Xs) - 1), random_state=seed).fit_transform(Xs).astype(np.float32)
        if use_cosine:
            Xs_eval = normalize(Xs_eval, norm="l2").astype(np.float32)
    else:
        Xs_eval = Xs

    k_hi = min(k_max, max(k_min, len(Xs_eval) // 25))
    ks = list(range(k_min, k_hi + 1))

    rows: list[dict[str, float]] = []
    inertias: list[float] = []

    for k in ks:
        ps_vals, boot_aris = [], []
        for sp in range(n_splits):
            perm = np.random.default_rng(seed + 31 * sp).permutation(len(Xs_eval))
            half = len(perm) // 2
            X_a, X_b = Xs_eval[perm[:half]], Xs_eval[perm[half : 2 * half]]
            ps_vals.append(_prediction_strength(X_a, X_b, k=k, seed=seed + 100 * sp + k))

            # Bootstrap partition reproducibility on shared eval fold
            i1 = np.random.default_rng(seed + 200 * sp + 1).choice(len(Xs_eval), size=int(0.8 * len(Xs_eval)), replace=False)
            i2 = np.random.default_rng(seed + 200 * sp + 2).choice(len(Xs_eval), size=int(0.8 * len(Xs_eval)), replace=False)
            km1 = KMeans(n_clusters=k, init="k-means++", n_init=3, max_iter=80, random_state=seed + sp).fit(Xs_eval[i1])
            km2 = KMeans(n_clusters=k, init="k-means++", n_init=3, max_iter=80, random_state=seed + sp + 5).fit(Xs_eval[i2])
            p1 = np.argmin(cdist(Xs_eval, km1.cluster_centers_), axis=1)
            p2 = np.argmin(cdist(Xs_eval, km2.cluster_centers_), axis=1)
            boot_aris.append(float(adjusted_rand_score(p1, p2)))

        km_full = KMeans(n_clusters=k, init="k-means++", n_init=5, max_iter=100, random_state=seed).fit(Xs_eval)
        inertias.append(float(max(1e-8, km_full.inertia_)))
        try:
            sil = float(silhouette_score(Xs_eval[: min(len(Xs_eval), 1500)], km_full.labels_[: min(len(Xs_eval), 1500)]))
        except Exception:
            sil = 0.0
        try:
            ch = float(calinski_harabasz_score(Xs_eval, km_full.labels_))
        except Exception:
            ch = 0.0

        rows.append({
            "k": float(k),
            "pred_strength": float(np.mean(ps_vals)),
            "boot_ari": float(np.mean(boot_aris)),
            "silhouette": sil,
            "calinski_harabasz": ch,
            "inertia": inertias[-1],
        })

    # Log-inertia relative marginal reduction (2nd-order elbow acceleration without bias toward K=2)
    log_in = np.log(np.asarray(inertias, dtype=np.float64))
    gains = np.zeros(len(ks), dtype=np.float64)
    total_drop = max(1e-8, log_in[0] - log_in[-1])
    for idx in range(len(ks)):
        if idx == 0:
            # Avoid automatically awarding K=2 the full drop without verifying next steps still drop steeply
            gains[idx] = 0.25 if len(ks) > 1 and (log_in[0] - log_in[1]) < 0.35 * total_drop else 0.65
        else:
            step_drop = max(0.0, log_in[idx - 1] - log_in[idx])
            gains[idx] = float(np.clip(step_drop / (total_drop / max(1, len(ks) - 1)), 0.0, 2.0)) / 2.0

    # Composite SR-K (Tibshirani-Walther largest-valid-K principle + stability balance):
    # Among resolutions maintaining high out-of-fold predictability & bootstrap stability, favor finest resolvable granularity;
    # otherwise fall back cleanly to smooth weighted stability-elbow composite.
    sils_arr = np.array([r["silhouette"] for r in rows], dtype=np.float64)
    sil_min, sil_max = float(np.min(sils_arr)), float(np.max(sils_arr))
    sil_span = max(1e-6, sil_max - sil_min)
    valid_high = [r for r in rows if int(r["k"]) >= 3 and r["pred_strength"] >= 0.78 and r["boot_ari"] >= 0.78]
    for idx, r in enumerate(rows):
        k_val = int(r["k"])
        ps = r["pred_strength"]
        ba = r["boot_ari"]
        el = float(gains[idx])
        sil_rel = float((r["silhouette"] - sil_min) / sil_span)
        res_term = float(np.log2(k_val) / np.log2(max(ks[-1], 3))) * float(np.clip((ps - 0.35) / 0.45, 0.0, 1.0)) * float(np.clip((ba - 0.45) / 0.40, 0.0, 1.0))
        comp = 0.32 * ps + 0.26 * ba + 0.14 * el + 0.12 * sil_rel + 0.22 * res_term
        if valid_high and r in valid_high:
            # Reward largest genuinely predictable K inside validated regime (Tibshirani-Walther principle)
            comp += 0.16 * (k_val / float(max(int(vv["k"]) for vv in valid_high)))
        if k_val == 2 and any((rr["pred_strength"] >= 0.60 and rr["boot_ari"] >= 0.65 and int(rr["k"]) >= 3) for rr in rows):
            comp -= 0.10
        r["inertia_gain_norm"] = el
        r["sr_k_score"] = float(comp)

    best_idx = int(np.argmax([r["sr_k_score"] for r in rows]))
    best_k = int(rows[best_idx]["k"])

    if valid_high and max(int(v["k"]) for v in valid_high) >= 6:
        # Keep search anchored strictly inside fine-granularity validated modes >= 6 (prevents sliding down to K=3..4!)
        vh_fine = [int(v["k"]) for v in valid_high if int(v["k"]) >= 6]
        vh_sorted = sorted(vh_fine, key=lambda kk: [r["sr_k_score"] for r in rows if int(r["k"]) == kk][0], reverse=True)
        plausible = sorted(vh_sorted[:4])
        best_k = int(vh_sorted[0])
    else:
        non2_valid = [r for r in rows if int(r["k"]) >= 3 and r["pred_strength"] >= 0.45]
        non2 = non2_valid if non2_valid else [r for r in rows if int(r["k"]) >= 3]
        k_boot_hi = int(max(non2, key=lambda r: r["boot_ari"])["k"]) if non2 else best_k
        k_sil_hi = int(max(non2, key=lambda r: r["silhouette"])["k"]) if non2 else best_k
        top_order = np.argsort([r["sr_k_score"] for r in rows])[::-1][:2]
        plausible = sorted({best_k, k_boot_hi, k_sil_hi} | {int(rows[i]["k"]) for i in top_order})

    return KSelectionResult(best_k=best_k, plausible_k_range=plausible, scores_table=rows)
