"""Standalone CLI entrypoint for PARES-CLUST."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running cleanly both via installed package and direct script execution
_SRC_ROOT = Path(__file__).resolve().parents[1]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from nacc_nextgen.algorithm.pares_clust import fit_pares_clust
from nacc_nextgen.data.loader import load_ground_truth_labels, load_unsupervised_dataset
from nacc_nextgen.evaluation.metrics import compute_external_metrics, compute_internal_metrics
from nacc_nextgen.perturbations.generator import apply_perturbation
from nacc_nextgen.utils.io import get_project_root, load_dataset_config, save_csv, save_json

ALL_DATASETS = ["har", "covertype", "dry_bean", "cifar10", "unsw_nb15"]


def _resolve_fixed_k(dataset_id: str, dcfg: dict) -> int:
    if dataset_id == "unsw_nb15":
        return 2
    return int(dcfg.get("expected_classes", 6))


def run_single_dataset(
    dataset_id: str,
    mode: str = "unknown_k",
    eval_role: str = "subset",
    budget: int = 120,
    pop_size: int = 20,
    n_views: int = 8,
    seed: int = 42,
    run_perturb_check: bool = True,
) -> dict:
    """Fit PARES-CLUST strictly unlabeled on (X_dev, X_val) and evaluate on X_eval."""
    dcfg = load_dataset_config(dataset_id)
    rep = str(dcfg.get("primary_representation", "X"))
    use_cosine = bool(dcfg.get("normalize_l2", False))
    k_range_cfg = dcfg.get("k_range", [2, 12])
    k_range = (int(k_range_cfg[0]), int(k_range_cfg[1]))
    if mode == "fixed_k":
        k_fixed = _resolve_fixed_k(dataset_id, dcfg)
        k_range = (k_fixed, k_fixed)

    # Strictly unsupervised data views (never load y during fit or feature analysis)
    dev_view = load_unsupervised_dataset(dataset_id, representation=rep, role="stage_a_dev", seed=seed)
    val_view = load_unsupervised_dataset(dataset_id, representation=rep, role="stage_b_val", seed=seed)
    eval_view = load_unsupervised_dataset(dataset_id, representation=rep, role=eval_role, seed=seed)

    t0 = time.perf_counter()
    model = fit_pares_clust(
        dataset_id=dataset_id,
        X_dev=dev_view.X,
        X_val=val_view.X,
        continuous_indices=dev_view.continuous_indices,
        categorical_groups=dev_view.categorical_groups,
        use_cosine=use_cosine,
        k_range=k_range,
        optimizer_name="nsga2",
        opt_budget=int(budget),
        pop_size=int(pop_size),
        n_views=int(n_views),
        seed=int(seed),
    )
    fit_sec = float(time.perf_counter() - t0)

    t1 = time.perf_counter()
    pred = model.predict(eval_view.X, seed=seed, n_views=n_views)
    pred_sec = float(time.perf_counter() - t1)

    labels = np.asarray(pred["labels"], dtype=np.int64)
    X_eval_t = model.transform(eval_view.X)
    internal = compute_internal_metrics(X_eval_t, labels, sample_limit=min(4000, len(X_eval_t)), seed=seed)

    # Post-hoc external evaluation ONLY after clustering completes
    y_true = load_ground_truth_labels(dataset_id, sample_indices=eval_view.sample_indices)
    external = compute_external_metrics(y_true, labels)

    pert_ari_mean = float("nan")
    if run_perturb_check and len(eval_view.X) <= 60000:
        from sklearn.metrics import adjusted_rand_score

        rng_g = np.random.default_rng(seed + 501)
        rng_u = np.random.default_rng(seed + 502)
        p_known = apply_perturbation(
            eval_view.X, "gaussian", 0.15, rng_g, eval_view.continuous_indices, eval_view.categorical_groups
        )
        p_unseen = apply_perturbation(
            eval_view.X, "covariance_scale_shift", 0.15, rng_u, eval_view.continuous_indices, eval_view.categorical_groups
        )
        l_known = model.predict(p_known.X, seed=seed + 1, n_views=min(6, n_views))["labels"]
        l_unseen = model.predict(p_unseen.X, seed=seed + 2, n_views=min(6, n_views))["labels"]
        ari_k = float(adjusted_rand_score(labels[p_known.row_indices], l_known))
        ari_u = float(adjusted_rand_score(labels[p_unseen.row_indices], l_unseen))
        pert_ari_mean = 0.5 * (ari_k + ari_u)

    return {
        "dataset_id": dataset_id,
        "representation": rep,
        "mode": mode,
        "eval_scope": eval_view.eval_scope,
        "n_rows": int(len(eval_view.X)),
        "d_raw": int(eval_view.X.shape[1]),
        "n_features_selected": int(model.feature_mask.sum()),
        "n_dep_groups": int(model.group_profile.n_groups),
        "backup_level": int(model.backup_level),
        "chosen_k": int(model.chosen_k),
        "routed_ensemble": bool(model.use_ensemble),
        "predict_mode": str(pred["mode"]),
        "core_fraction": float(pred["core_fraction"]),
        "ari_vs_truth": float(external["ari"]),
        "nmi_vs_truth": float(external["nmi"]),
        "cluster_acc": float(external["cluster_acc"]),
        "silhouette": float(internal["silhouette"]),
        "davies_bouldin": float(internal["davies_bouldin"]),
        "pert_stability_ari": float(pert_ari_mean),
        "fit_runtime_sec": round(fit_sec, 3),
        "predict_runtime_sec": round(pred_sec, 3),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run standalone PARES-CLUST clustering on bundled datasets.")
    parser.add_argument(
        "--dataset",
        choices=ALL_DATASETS + ["all"],
        default="dry_bean",
        help="Target dataset ID or 'all' for all 5 bundled benchmarks.",
    )
    parser.add_argument(
        "--mode",
        choices=["unknown_k", "fixed_k"],
        default="unknown_k",
        help="Cluster count protocol: SR-K estimation ('unknown_k') or ground-truth cardinality ('fixed_k').",
    )
    parser.add_argument(
        "--scope",
        choices=["subset", "full"],
        default="subset",
        help="Evaluation scale: documented subset (up to 12k-13.6k) or full scale (581k/60k/2.28M).",
    )
    parser.add_argument("--budget", type=int, default=120, help="NSGA-II evaluation budget (default: 120).")
    parser.add_argument("--pop-size", type=int, default=20, help="NSGA-II population size (default: 20).")
    parser.add_argument("--n-views", type=int, default=8, help="PF-Views base partition count (default: 8).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--no-perturb-check", action="store_true", help="Skip quick Stage-C perturbation consistency check.")
    parser.add_argument("--out-csv", type=str, default="", help="Optional path to save run summary CSV.")
    args = parser.parse_args(argv)

    targets = ALL_DATASETS if args.dataset == "all" else [args.dataset]
    rows = []
    for ds in targets:
        print(f"[PARES-CLUST] Running dataset={ds} mode={args.mode} scope={args.scope} budget={args.budget} seed={args.seed} ...")
        res = run_single_dataset(
            dataset_id=ds,
            mode=args.mode,
            eval_role=args.scope,
            budget=args.budget,
            pop_size=args.pop_size,
            n_views=args.n_views,
            seed=args.seed,
            run_perturb_check=not args.no_perturb_check,
        )
        rows.append(res)
        print(
            f"  -> K={res['chosen_k']}, feats={res['n_features_selected']}/{res['d_raw']} "
            f"(groups={res['n_dep_groups']}, backup={res['backup_level']}), "
            f"router={'SR-ABGC' if res['routed_ensemble'] else 'Single'}, "
            f"ARI={res['ari_vs_truth']:.4f}, NMI={res['nmi_vs_truth']:.4f}, "
            f"ACC={res['cluster_acc']:.4f}, PertARI={res['pert_stability_ari']:.4f}, "
            f"time={res['fit_runtime_sec']:.2f}s+{res['predict_runtime_sec']:.2f}s"
        )

    df = pd.DataFrame(rows)
    out_csv = Path(args.out_csv) if args.out_csv else (get_project_root() / "results" / "last_cli_run.csv")
    save_csv(df, out_csv)
    save_json(rows, out_csv.with_suffix(".json"))
    print(f"[PARES-CLUST] Saved summary to {out_csv}")


if __name__ == "__main__":
    main()
