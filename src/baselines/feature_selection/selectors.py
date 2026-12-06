"""Unsupervised feature selection baselines including 2026 SOTA comparators."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
from deap import tools
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from baselines.clustering.algorithms import _fit_mwk_means


ALL_FS_BASELINES = [
    "variance_filter",
    "pca_loadings",
    "correlation_filter",
    "fs_mwk_pp",
    "sfs_mwk_pp",
    "gaufs",
    "binary_ga_fs",
    "binary_pso_fs",
]


def _safe_sil(X_sub: np.ndarray, k: int, seed: int, max_n: int = 700) -> float:
    n = len(X_sub)
    if X_sub.shape[1] < 1:
        return -1.0
    xs = X_sub if n <= max_n else X_sub[np.random.default_rng(seed).choice(n, max_n, replace=False)]
    lbl = MiniBatchKMeans(n_clusters=k, n_init=2, max_iter=35, batch_size=min(512, len(xs)), random_state=seed).fit_predict(xs)
    if len(np.unique(lbl)) < 2:
        return -1.0
    try:
        return float(silhouette_score(xs, lbl))
    except Exception:
        return -1.0


def run_feature_selector(
    selector: str,
    X: np.ndarray,
    k_est: int = 4,
    keep_ratio: float = 0.45,
    seed: int = 42,
    eval_budget: int = 100,
) -> dict[str, Any]:
    """Select unsupervised feature subset mask strictly without ground-truth labels."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    target_k = max(2, min(k_est, n - 1))
    n_keep = max(2 if d >= 2 else 1, min(d, int(np.ceil(keep_ratio * d))))

    if selector == "variance_filter":
        vars_ = np.var(X, axis=0)
        top = np.argsort(vars_)[::-1][:n_keep]
        mask = np.zeros(d, dtype=bool)
        mask[top] = True
        return {"selector": selector, "mask": mask, "k_est": target_k, "weights": vars_}

    elif selector == "pca_loadings":
        comp = min(d, min(n, 16))
        pca = PCA(n_components=comp, random_state=seed).fit(X if n <= 10000 else X[rng.choice(n, 10000, replace=False)])
        scores = np.sum(np.abs(pca.components_) * pca.explained_variance_ratio_[:, None], axis=0)
        top = np.argsort(scores)[::-1][:n_keep]
        mask = np.zeros(d, dtype=bool)
        mask[top] = True
        return {"selector": selector, "mask": mask, "k_est": target_k, "weights": scores}

    elif selector == "correlation_filter":
        Xs = X if n <= 4000 else X[rng.choice(n, 4000, replace=False)]
        stds = np.std(Xs, axis=0)
        valid = stds > 1e-8
        corr = np.zeros((d, d), dtype=np.float32)
        if valid.sum() > 1:
            c = np.corrcoef(Xs[:, valid], rowvar=False)
            c = np.nan_to_num(np.abs(c), nan=0.0)
            idx_v = np.where(valid)[0]
            corr[np.ix_(idx_v, idx_v)] = c
        # Greedy drop of redundant features > 0.90 sorted by variance
        order = np.argsort(stds)[::-1]
        keep = []
        for c_idx in order:
            if not keep or np.max(corr[c_idx, keep]) < 0.90:
                keep.append(int(c_idx))
        if len(keep) < max(2, min(d, 4)):
            keep = order[: max(2, min(d, 4))].tolist()
        mask = np.zeros(d, dtype=bool)
        mask[keep] = True
        return {"selector": selector, "mask": mask, "k_est": target_k, "weights": stds}

    elif selector in {"fs_mwk_pp", "sfs_mwk_pp"}:
        # Zhang & de Amorim (Inf. Sci. 2026): Minkowski weight aggregation across exponents p
        exponents = [1.2, 1.5, 2.0, 3.0, 5.0]
        sub_n = min(n, 3500) if selector == "sfs_mwk_pp" else min(n, 6000)
        Xs = X if n <= sub_n else X[rng.choice(n, size=sub_n, replace=False)]
        w_accum = np.zeros(d, dtype=np.float64)
        for pi, p in enumerate(exponents):
            _, w_p = _fit_mwk_means(Xs, n_clusters=target_k, p=p, max_iter=15, seed=seed + pi)
            w_accum += w_p / max(1e-8, float(np.sum(w_p)))
        w_accum /= len(exponents)
        top = np.argsort(w_accum)[::-1][:n_keep]
        mask = np.zeros(d, dtype=bool)
        mask[top] = True
        return {"selector": selector, "mask": mask, "k_est": target_k, "weights": w_accum}

    elif selector in {"gaufs", "binary_ga_fs"}:
        # GAUFS (Sanchez-Lopez et al. 2026): GA jointly evolving feature bits + K using Silhouette + HoF frequency
        random.seed(seed)
        is_gaufs = selector == "gaufs"
        Xs = X if n <= 800 else X[rng.choice(n, size=800, replace=False)]
        pop_sz = 12
        gens = max(4, eval_budget // pop_sz)
        dim = d + (3 if is_gaufs else 0)
        pop = (rng.random((pop_sz, dim)) < rng.uniform(0.30, 0.80, size=(pop_sz, 1))).astype(np.uint8)
        pop[0, :d] = 1
        hof_freq = np.zeros(d, dtype=np.float64)
        best_fit, best_row = -10.0, pop[0].copy()
        k_choices = [2, 3, 4, 5, 6, 7, 8, 9]

        def _eval(row: np.ndarray) -> float:
            m = row[:d].astype(bool)
            if m.sum() < max(2, min(d, 3)):
                m[rng.choice(d, size=min(d, 3), replace=False)] = True
            k_c = k_choices[int(row[d] * 4 + row[d + 1] * 2 + row[d + 2])] if is_gaufs else target_k
            k_c = max(2, min(k_c, len(Xs) - 1))
            sil = _safe_sil(Xs[:, m], k_c, seed=seed, max_n=800)
            pen = 0.08 * (m.sum() / d)
            return sil - pen

        fits = np.array([_eval(r) for r in pop])
        for _ in range(gens - 1):
            top2 = np.argsort(fits)[::-1][:2]
            for idx in top2:
                hof_freq += pop[idx, :d]
            if fits[top2[0]] > best_fit:
                best_fit = float(fits[top2[0]])
                best_row = pop[top2[0]].copy()
            nxt = [pop[i].copy() for i in top2]
            while len(nxt) < pop_sz:
                t1, t2 = rng.choice(pop_sz, 3, replace=False), rng.choice(pop_sz, 3, replace=False)
                p1 = pop[t1[int(np.argmax(fits[t1]))]].tolist()
                p2 = pop[t2[int(np.argmax(fits[t2]))]].tolist()
                if rng.random() < 0.8:
                    tools.cxUniform(p1, p2, 0.5)
                tools.mutFlipBit(p1, max(1.0 / dim, 0.05))
                tools.mutFlipBit(p2, max(1.0 / dim, 0.05))
                nxt.append(np.asarray(p1, dtype=np.uint8))
                if len(nxt) < pop_sz:
                    nxt.append(np.asarray(p2, dtype=np.uint8))
            pop = np.vstack(nxt[:pop_sz])
            fits = np.array([_eval(r) for r in pop])

        final_mask = best_row[:d].astype(bool)
        if final_mask.sum() < 2:
            final_mask[np.argsort(hof_freq)[::-1][: min(d, 3)]] = True
        chosen_k = k_choices[int(best_row[d] * 4 + best_row[d + 1] * 2 + best_row[d + 2])] if is_gaufs else target_k
        return {"selector": selector, "mask": final_mask, "k_est": chosen_k, "weights": hof_freq}

    elif selector == "binary_pso_fs":
        Xs = X if n <= 800 else X[rng.choice(n, size=800, replace=False)]
        n_part = 12
        iters = max(4, eval_budget // n_part)
        pos = (rng.random((n_part, d)) < rng.uniform(0.35, 0.80, size=(n_part, 1))).astype(np.float64)
        vel = rng.normal(0.0, 0.5, size=(n_part, d))
        pbest = pos.copy()
        pbest_fit = np.full(n_part, -10.0)
        gbest = pos[0].copy()
        gbest_fit = -10.0
        for _ in range(iters):
            for i in range(n_part):
                m = pos[i] > 0.5
                if m.sum() < 2:
                    m[rng.choice(d, size=min(d, 3), replace=False)] = True
                fit = _safe_sil(Xs[:, m], target_k, seed=seed, max_n=800) - 0.10 * (m.sum() / d)
                if fit > pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest[i] = pos[i].copy()
                if fit > gbest_fit:
                    gbest_fit = fit
                    gbest = pos[i].copy()
            r1, r2 = rng.random((n_part, d)), rng.random((n_part, d))
            vel = np.clip(0.72 * vel + 1.49 * r1 * (pbest - pos) + 1.49 * r2 * (gbest[None, :] - pos), -4.0, 4.0)
            probs = 1.0 / (1.0 + np.exp(-vel))
            pos = (rng.random((n_part, d)) < probs).astype(np.float64)
        mask = gbest > 0.5
        if mask.sum() < 2:
            mask[: min(d, 3)] = True
        return {"selector": selector, "mask": mask, "k_est": target_k, "weights": probs.mean(axis=0)}

    raise ValueError(f"Unknown feature selector: {selector!r}")
