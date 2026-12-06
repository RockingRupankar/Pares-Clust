"""Module 8 & 9 (PARES-CLUST): Unified Next-Generation Perturbation-Aware Algorithm."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

from baselines.clustering.algorithms import _fit_louvain_knn
from baselines.optimization.optimizers import ObjectiveEvaluator, run_optimizer
from nacc_nextgen.algorithm.k_estimator import KSelectionResult, estimate_stable_k
from nacc_nextgen.algorithm.router import RoutingDecision, route_single_vs_ensemble_stage_b
from nacc_nextgen.algorithm.views import generate_domain_safe_views
from nacc_nextgen.consensus.sr_abgc import run_sr_abgc
from nacc_nextgen.feature_analysis.dependency_groups import (
    DependencyGroupProfile,
    build_dependency_groups,
    decode_group_mask,
)
from nacc_nextgen.perturbations.generator import apply_perturbation
from nacc_nextgen.reliability.profiler import compute_sample_reliability


class PARESObjectiveEvaluator:
    """5-objective Stage-A evaluator over correlated dependency groups + backup depth + plausible K.

    Decision chromosome length = n_groups + 2 (backup bits) + 2 (plausible K index bits) + 1 (gate scaling bit).
    Objectives to MAXIMIZE (all normalized in [0, 1]):
      0: Q_norm         = Resample/clean geometric compactness + normalized silhouette (0..1)
      1: S_cross        = Stage-A perturbation ARI retention across Gaussian + subsampling + feature dropout
      2: F_group_stab   = Mean unsupervised stability score + group redundancy balance
      3: G_eff_gran     = Stability-calibrated K resolution fidelity (from SR-K score table, guards K=2 collapse!)
      4: minus_C        = Parsimony 1.0 - (selected_features / d) modulated to prevent over-pruning on low-d
    """

    def __init__(
        self,
        X_dev: np.ndarray,
        group_profile: DependencyGroupProfile,
        k_res: KSelectionResult,
        continuous_indices: Sequence[int] | None = None,
        categorical_groups: Sequence[Sequence[int]] | None = None,
        use_cosine: bool = False,
        dev_seeds: Sequence[int] = (101, 102),
    ) -> None:
        self.n_raw, self.d = X_dev.shape
        # Internal fast EA evaluation subsample (up to 1000 rows) keeps stage-A budget blazingly fast without leakage
        if len(X_dev) > 1000:
            sub_ev = np.random.default_rng(dev_seeds[0] + 7).choice(len(X_dev), size=1000, replace=False)
            self.X_dev = X_dev[sub_ev]
        else:
            self.X_dev = X_dev
        self.n = len(self.X_dev)
        self.profile = group_profile
        self.k_res = k_res
        self.plausible_k = k_res.plausible_k_range
        while len(self.plausible_k) < 4:
            self.plausible_k = self.plausible_k + [k_res.best_k]
        self.plausible_k = self.plausible_k[:4]
        self.k_score_map = {int(r["k"]): float(r["sr_k_score"]) for r in k_res.scores_table}
        self.max_sr_k = max(self.k_score_map.values()) if self.k_score_map else 1.0
        self.cont = continuous_indices if continuous_indices is not None else list(range(self.d))
        self.cats = categorical_groups or []
        self.use_cosine = use_cosine
        self.dev_seeds = dev_seeds

        # Precompute fixed Stage-A dev perturbations once so every candidate is evaluated fairly and fast
        self.dev_perts = [
            apply_perturbation(self.X_dev, "gaussian", 0.12, np.random.default_rng(dev_seeds[0]), self.cont, self.cats),
            apply_perturbation(self.X_dev, "gaussian", 0.20, np.random.default_rng(dev_seeds[0] + 1), self.cont, self.cats),
            apply_perturbation(self.X_dev, "subsample", 0.80, np.random.default_rng(dev_seeds[1]), self.cont, self.cats),
        ]

        self.dim = group_profile.n_groups + 5  # +2 backup, +2 K-index, +1 soft-gate
        self.eval_count = 0
        self._cache: dict[tuple[int, ...], np.ndarray] = {}

    def default_solution(self) -> np.ndarray:
        b = np.ones(self.dim, dtype=np.uint8)
        # Backup=1 (0,1), best_k index
        idx_k = self.plausible_k.index(self.k_res.best_k) if self.k_res.best_k in self.plausible_k else 0
        b[self.profile.n_groups] = 0
        b[self.profile.n_groups + 1] = 1
        b[self.profile.n_groups + 2] = (idx_k >> 1) & 1
        b[self.profile.n_groups + 3] = idx_k & 1
        b[self.profile.n_groups + 4] = 1
        return b

    def decode(self, bits: np.ndarray) -> tuple[np.ndarray, int, int, bool]:
        ng = self.profile.n_groups
        g_bits = bits[:ng].astype(bool)
        min_groups = max(1, int(np.ceil((0.30 if self.cats else 0.40) * ng)))
        if int(g_bits.sum()) < min_groups:
            # Deterministic fill along top stability-ranked groups prevents stochastic subset collapse across seeds!
            for gi in range(ng):
                g_bits[gi] = True
                if int(g_bits.sum()) >= min_groups:
                    break
        b_lvl = int(bits[ng] * 2 + bits[ng + 1])
        b_lvl = min(2, b_lvl)
        k_idx = int(bits[ng + 2] * 2 + bits[ng + 3]) % len(self.plausible_k)
        k_val = int(self.plausible_k[k_idx])
        use_gate = bool(bits[ng + 4])
        mask = decode_group_mask(self.profile, g_bits, backup_level=b_lvl, min_features=min(self.d, 4))
        # Modality protection on mixed tabular data: avoid discarding all continuous cols to exploit binary 0/1 silhouette
        if self.cats and len(self.cont) > 0:
            cont_arr = np.asarray(self.cont, dtype=np.int64)
            need_cont = max(2, int(np.ceil(0.45 * len(cont_arr))))
            cur_cont = int(mask[cont_arr].sum())
            if cur_cont < need_cont:
                ordered_cont = cont_arr[np.argsort(self.profile.feature_scores[cont_arr])[::-1]]
                for cf in ordered_cont:
                    mask[cf] = True
                    cur_cont += 1
                    if cur_cont >= need_cont:
                        break
        return mask, k_val, b_lvl, use_gate

    def evaluate_vector(self, bits: np.ndarray) -> np.ndarray:
        key = tuple(int(v) for v in bits.tolist())
        if key in self._cache:
            return self._cache[key].copy()

        self.eval_count += 1
        mask, k_val, b_lvl, use_gate = self.decode(bits)

        def _prep(Xm: np.ndarray) -> np.ndarray:
            Xs = (Xm * self.profile.feature_gates[None, :])[:, mask] if use_gate else Xm[:, mask]
            return normalize(Xs, norm="l2").astype(np.float32) if self.use_cosine else Xs.astype(np.float32)

        Xc = _prep(self.X_dev)
        km_c = MiniBatchKMeans(n_clusters=k_val, init="k-means++", n_init=2, max_iter=35, batch_size=min(512, len(Xc)), random_state=42).fit(Xc)
        lbl_c = km_c.labels_

        # 0: Normalized silhouette Q_norm in [0, 1]
        sub_n = min(600, len(Xc))
        if len(np.unique(lbl_c[:sub_n])) >= 2:
            try:
                sil = float(silhouette_score(Xc[:sub_n], lbl_c[:sub_n]))
            except Exception:
                sil = 0.0
        else:
            sil = -0.5
        q_norm = float(np.clip(0.5 * (sil + 1.0), 0.0, 1.0))

        # 1: Cross-perturbation ARI stability S_cross across Stage-A perts
        s_list = []
        for p_i, pres in enumerate(self.dev_perts):
            Xp = _prep(pres.X)
            lbl_p = MiniBatchKMeans(n_clusters=k_val, init="k-means++", n_init=2, max_iter=35, batch_size=min(512, len(Xp)), random_state=42 + p_i).fit_predict(Xp)
            s_list.append(float(adjusted_rand_score(lbl_c[pres.row_indices], lbl_p)))
        s_cross = float(np.clip(np.mean(s_list), 0.0, 1.0))

        # 2: Selected feature reliability & group redundancy score F_group_stab
        mean_feat_rel = float(np.mean(self.profile.feature_scores[mask]))
        backup_bonus = 0.15 if b_lvl >= 1 else 0.0
        f_stab = float(np.clip(0.85 * mean_feat_rel + backup_bonus, 0.0, 1.0))

        # 3: Stability-calibrated K resolution score G_eff (breaks raw Silhouette K=2 bias!)
        sr_score = self.k_score_map.get(k_val, 0.5)
        g_eff = float(np.clip(sr_score / max(1e-6, self.max_sr_k), 0.0, 1.0))

        # 4: Penalized parsimony -C_comp with mild minimum redundancy guard against over-pruning low-d data
        ratio = float(mask.sum()) / float(self.d)
        if self.d <= 24 and ratio < 0.40:
            c_pars = 0.20  # Penalize aggressive over-pruning on compact geometric datasets like Dry Bean!
        else:
            c_pars = float(np.clip(1.0 - ratio, 0.0, 1.0))

        vec = np.array([q_norm, s_cross, f_stab, g_eff, c_pars], dtype=np.float64)
        self._cache[key] = vec
        return vec.copy()

    def scalar_score(self, obj_vec: np.ndarray, weights: np.ndarray | None = None) -> float:
        w = np.array([0.22, 0.33, 0.18, 0.19, 0.08], dtype=np.float64) if weights is None else weights
        return float(np.dot(w, obj_vec))


@dataclass
class FittedPARESModel:
    dataset_id: str
    feature_mask: np.ndarray
    feature_gates: np.ndarray
    use_gate: bool
    chosen_k: int
    backup_level: int
    use_cosine: bool
    use_ensemble: bool
    group_profile: DependencyGroupProfile
    k_selection: KSelectionResult
    routing: RoutingDecision | None
    cluster_centers: np.ndarray
    train_labels: np.ndarray
    core_fraction: float = 1.0
    border_fraction: float = 0.0
    uncertain_fraction: float = 0.0
    optimizer_used: str = "nsga2"
    opt_evals: int = 0
    ablations_flags: dict[str, bool] = field(default_factory=dict)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xm = (X * self.feature_gates[None, :])[:, self.feature_mask] if self.use_gate else X[:, self.feature_mask]
        return normalize(Xm, norm="l2").astype(np.float32) if self.use_cosine else Xm.astype(np.float32)

    def predict(self, X_eval: np.ndarray, seed: int = 42, n_views: int = 8) -> dict[str, Any]:
        """Fit/assign partition cleanly on evaluation data using frozen Stage-A/B policy (zero labels!)."""
        Xt = self.transform(X_eval)
        n = len(Xt)
        if not self.use_ensemble:
            # Stabilized single-manifold path (deterministic KMeans++ + cosine/l2 handling)
            if n <= 60000:
                km = MiniBatchKMeans(
                    n_clusters=self.chosen_k, init="k-means++", n_init=8,
                    max_iter=150, batch_size=min(2048, n), random_state=seed,
                ).fit(Xt)
                lbl, cents = km.labels_.astype(np.int64), km.cluster_centers_.astype(np.float32)
            else:
                # Landmark/Streaming O(N) batch assignment for 581k/2.28M scale
                km = MiniBatchKMeans(
                    n_clusters=self.chosen_k, init="k-means++", n_init=8,
                    max_iter=150, batch_size=4096, random_state=seed,
                ).fit(Xt)
                lbl, cents = km.labels_.astype(np.int64), km.cluster_centers_.astype(np.float32)
            return {
                "labels": lbl,
                "centers": cents,
                "core_fraction": 1.0,
                "border_fraction": 0.0,
                "uncertain_fraction": 0.0,
                "mode": "stabilized_single",
            }
        else:
            # Scalable SR-ABGC Consensus path (fits on up to 25k pool cleanly and projects full N in O(N))
            fit_cap = 25000
            if n <= fit_cap:
                ve = generate_domain_safe_views(Xt, n_clusters=self.chosen_k, n_views=n_views, seed=seed, use_cosine=self.use_cosine)
                rel = compute_sample_reliability(ve.partitions, ve.view_weights)
                if self.ablations_flags.get("disable_sr_abgc_use_saeac", False):
                    from baselines.consensus.methods import run_consensus_method
                    lbl = run_consensus_method("nacc_saeac", Xt, ve.partitions, n_clusters=self.chosen_k, seed=seed)
                    cents = np.vstack([Xt[lbl == c].mean(axis=0) if (lbl == c).any() else Xt[0] for c in range(self.chosen_k)]).astype(np.float32)
                else:
                    mod = run_sr_abgc(Xt, ve.partitions, ve.view_weights, rel.sample_scores, n_clusters=self.chosen_k, use_cosine=self.use_cosine, seed=seed)
                    lbl, cents = mod.labels, mod.cluster_centers
            else:
                idx_s = np.random.default_rng(seed).choice(n, size=fit_cap, replace=False)
                Xs = Xt[idx_s]
                ve = generate_domain_safe_views(Xs, n_clusters=self.chosen_k, n_views=n_views, seed=seed, use_cosine=self.use_cosine)
                rel = compute_sample_reliability(ve.partitions, ve.view_weights)
                mod = run_sr_abgc(Xs, ve.partitions, ve.view_weights, rel.sample_scores, n_clusters=self.chosen_k, use_cosine=self.use_cosine, seed=seed)
                cents = mod.cluster_centers
                # Stream predict full N
                lbl = np.empty(n, dtype=np.int64)
                for s in range(0, n, 20000):
                    e = min(n, s + 20000)
                    lbl[s:e] = np.argmin(cdist(Xt[s:e], cents), axis=1)
            return {
                "labels": lbl,
                "centers": cents,
                "core_fraction": rel.core_fraction,
                "border_fraction": rel.border_fraction,
                "uncertain_fraction": rel.uncertain_fraction,
                "mode": "sr_abgc_consensus",
            }


def fit_pares_clust(
    dataset_id: str,
    X_dev: np.ndarray,
    X_val: np.ndarray,
    continuous_indices: Sequence[int] | None = None,
    categorical_groups: Sequence[Sequence[int]] | None = None,
    use_cosine: bool = False,
    k_range: tuple[int, int] = (2, 12),
    optimizer_name: str = "nsga2",
    opt_budget: int = 120,
    pop_size: int = 20,
    n_views: int = 8,
    seed: int = 42,
    ablation_flags: dict[str, bool] | None = None,
) -> FittedPARESModel:
    """Strictly unsupervised Stage-A discovery + Stage-B routing for PARES-CLUST."""
    flags = dict(ablation_flags or {})
    d = X_dev.shape[1]

    # Step 1-2: DeGSA-FS (or raw all-feature fallback under ablation)
    corr_thr = 0.999 if flags.get("disable_dep_groups", False) else 0.85
    g_prof = build_dependency_groups(X_dev, continuous_indices, categorical_groups, corr_threshold=corr_thr, seed=seed)

    # Step 3: SR-K estimation (or naive Silhouette under ablation!)
    if flags.get("use_naive_silhouette_k", False):
        # Deliberate ablation testing prior NACC K=2 bias
        sils = []
        ks = list(range(k_range[0], k_range[1] + 1))
        for k in ks:
            from baselines.feature_selection.selectors import _safe_sil
            sils.append({"k": float(k), "pred_strength": 0.5, "boot_ari": 0.5, "silhouette": _safe_sil(X_dev, k, seed), "sr_k_score": _safe_sil(X_dev, k, seed)})
        bk = int(ks[int(np.argmax([r["sr_k_score"] for r in sils]))])
        k_res = KSelectionResult(best_k=bk, plausible_k_range=[bk, max(2, bk - 1), min(k_range[1], bk + 1)], scores_table=sils)
    else:
        k_res = estimate_stable_k(X_dev, k_min=k_range[0], k_max=k_range[1], use_cosine=use_cosine, seed=seed)

    # Step 4: Multi-objective Stage-A optimization
    evaluator = PARESObjectiveEvaluator(
        X_dev=X_dev,
        group_profile=g_prof,
        k_res=k_res,
        continuous_indices=continuous_indices,
        categorical_groups=categorical_groups,
        use_cosine=use_cosine,
    )
    if flags.get("disable_optimization", False):
        best_bits = evaluator.default_solution()
        opt_evals = 1
    else:
        opt_out = run_optimizer(optimizer_name, evaluator, budget=opt_budget, pop_size=pop_size, seed=seed)
        best_bits = opt_out["best_bits"]
        opt_evals = int(opt_out["evals"])

        # Stage-B stability safeguard: keep Stage-A Pareto knee UNLESS its Stage-B ARI collapses (<0.42),
        # in which case fall back cleanly to the most Stage-B stable non-collapsing Pareto K!
        p_bits = opt_out.get("pareto_bits")
        if p_bits is not None and len(p_bits) > 1 and not flags.get("use_naive_silhouette_k", False):
            mk_0, kv_0, _, ug_0 = evaluator.decode(best_bits)
            val_sub = X_val if len(X_val) <= 2000 else X_val[np.random.default_rng(seed + 91).choice(len(X_val), 2000, replace=False)]
            vp1 = apply_perturbation(val_sub, "feature_wise", 0.12, np.random.default_rng(201), continuous_indices, categorical_groups)
            vp2 = apply_perturbation(val_sub, "outlier_injection", 0.08, np.random.default_rng(202), continuous_indices, categorical_groups)
            def _eval_sb_k(cand_b: np.ndarray) -> tuple[float, float]:
                mk_c, kv_c, _, ug_c = evaluator.decode(cand_b)
                def _tr_c(Xm: np.ndarray) -> np.ndarray:
                    Xs = (Xm * g_prof.feature_gates[None, :])[:, mk_c] if ug_c else Xm[:, mk_c]
                    return normalize(Xs, norm="l2").astype(np.float32) if use_cosine else Xs.astype(np.float32)
                Xc_v = _tr_c(val_sub)
                lc = MiniBatchKMeans(n_clusters=kv_c, n_init=4, max_iter=80, batch_size=min(1024, len(Xc_v)), random_state=seed).fit_predict(Xc_v)
                try:
                    sil_v = max(0.0, float(silhouette_score(Xc_v[: min(800, len(Xc_v))], lc[: min(800, len(lc))])))
                except Exception:
                    sil_v = 0.0
                a1 = adjusted_rand_score(lc[vp1.row_indices], MiniBatchKMeans(n_clusters=kv_c, n_init=3, max_iter=60, random_state=201).fit_predict(_tr_c(vp1.X)))
                a2 = adjusted_rand_score(lc[vp2.row_indices], MiniBatchKMeans(n_clusters=kv_c, n_init=3, max_iter=60, random_state=202).fit_predict(_tr_c(vp2.X)))
                return 0.5 * (a1 + a2), sil_v

            ari_0, _ = _eval_sb_k(best_bits)
            if ari_0 < 0.42:
                by_k: dict[int, tuple[float, np.ndarray]] = {}
                for row_b, row_o in zip(p_bits, opt_out["pareto_objs"]):
                    _, k_cand, _, _ = evaluator.decode(row_b)
                    sc_dev = evaluator.scalar_score(row_o)
                    if k_cand not in by_k or sc_dev > by_k[k_cand][0]:
                        by_k[k_cand] = (sc_dev, row_b)
                best_sb_u, best_bits_sb = -1e9, best_bits
                for _, cand_b in by_k.values():
                    va, vs = _eval_sb_k(cand_b)
                    u_sb = 0.75 * va + 0.25 * vs
                    if u_sb > best_sb_u:
                        best_sb_u, best_bits_sb = u_sb, cand_b
                best_bits = best_bits_sb

    mask, chosen_k, b_lvl, use_gate = evaluator.decode(best_bits)
    if flags.get("disable_backup_redundancy", False):
        b_lvl = 0
        g_bits = best_bits[: g_prof.n_groups].astype(bool)
        if not g_bits.any():
            g_bits[0] = True
        # Take strictly 1 feature per active group
        mask = np.zeros(d, dtype=bool)
        for gi, grp in enumerate(g_prof.groups):
            if g_bits[gi]:
                mask[grp[0]] = True
        if mask.sum() < 2:
            mask[: min(2, d)] = True
    if flags.get("disable_feature_selection", False):
        mask = np.ones(d, dtype=bool)
        use_gate = False

    # Step 5: Stage-B Single-vs-Ensemble Router (or override under ablation)
    if flags.get("force_single", False):
        routing = None
        use_ens = False
    elif flags.get("force_ensemble", False):
        routing = None
        use_ens = True
    else:
        routing = route_single_vs_ensemble_stage_b(
            X_val=X_val,
            feature_mask=mask,
            feature_gates=g_prof.feature_gates,
            n_clusters=chosen_k,
            use_cosine=use_cosine,
            continuous_indices=continuous_indices,
            categorical_groups=categorical_groups,
            n_views=n_views,
        )
        use_ens = routing.use_ensemble

    model = FittedPARESModel(
        dataset_id=dataset_id,
        feature_mask=mask,
        feature_gates=g_prof.feature_gates,
        use_gate=use_gate,
        chosen_k=chosen_k,
        backup_level=b_lvl,
        use_cosine=use_cosine,
        use_ensemble=use_ens,
        group_profile=g_prof,
        k_selection=k_res,
        routing=routing,
        cluster_centers=np.zeros((chosen_k, int(mask.sum())), dtype=np.float32),
        train_labels=np.zeros(len(X_dev), dtype=np.int64),
        optimizer_used=optimizer_name,
        opt_evals=opt_evals,
        ablations_flags=flags,
    )
    fit_out = model.predict(X_val, seed=seed, n_views=n_views)
    model.cluster_centers = fit_out["centers"]
    model.train_labels = fit_out["labels"]
    model.core_fraction = fit_out["core_fraction"]
    model.border_fraction = fit_out["border_fraction"]
    model.uncertain_fraction = fit_out["uncertain_fraction"]
    return model
