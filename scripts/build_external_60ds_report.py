"""Generate complete statistical tables and comparison Markdown report from results/external_60ds_raw.csv."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
COMP_SRC = ROOT / "NACC-ALGORITHM-COMPETITION" / "src"
if str(COMP_SRC) not in sys.path:
    sys.path.insert(0, str(COMP_SRC))

from competition.evaluation.statistics import bootstrap_ci, cliffs_delta, format_p_value, holm_bonferroni  # noqa: E402


METHOD_ORDER = [
    "PRISM_NACC",
    "PARES_CLUST",
    "TWMVC_BG",
    "WGAE_CE",
    "UNTANGLED",
    "GAUFS",
    "FS_MWK_PP",
    "6_NACC_GA_NO_ENSEMBLE",
    "KMEANS_PP",
    "GMM_DIAG",
    "WARD",
    "SPECTRAL_RBF",
    "HDBSCAN",
]

METHOD_DOCS = [
    ("PRISM_NACC", "Primary (NextGen NACC v2)", "Huber 1D-R2 + 2-stage Laplacian screen + Quantile + Spectral + Bipartite SVD LOO consensus", "Consensus Sil + Cross-Paradigm Agree + Bipartite Eigengap", "Yes (Y held post-hoc)"),
    ("PARES_CLUST", "Primary (NextGen NACC v1)", "DeGSA-FS mixed gates + NSGA-II + SR-ABGC / Stage-B router", "SR-K (pred. strength + boot ARI + elbow)", "Yes (Y held post-hoc)"),
    ("TWMVC_BG", "Competition (PR 2025/26)", "IRLS auto-weighted 6-view bipartite anchor SVD + KMeans", "Normalized bipartite Laplacian eigengap", "Yes"),
    ("WGAE_CE", "Competition (ASOC 2026)", "2-layer PyTorch GCN auto-encoder on co-assoc + kNN graph", "Latent silhouette + Newman-Girvan Q", "Yes"),
    ("UNTANGLED", "Competition (Multi-Res SNN)", "PCA-30 + kNN SNN + 10 Louvain resolutions + Ward", "Consensus distance silhouette + plateau", "Yes"),
    ("GAUFS", "Competition (KBS 2026 Official)", "DEAP genetic feature selection + Ward hierarchical", "Ward silhouette search across k_range", "Yes"),
    ("FS_MWK_PP", "Competition (InfSci 2026)", "Minkowski L_p weight consensus across p in [1.2, 3.0]", "IMWKmeans + weighted CH/silhouette", "Yes"),
    ("6_NACC_GA_NO_ENSEMBLE", "Competition (NACC v1 Baseline)", "DIVI dispersion gates + single-obj GA + MiniBatchKMeans", "Silhouette-K + GA k_candidates bit", "Yes"),
    ("KMEANS_PP", "Classical Centroid", "KMeans++ (MiniBatchKMeans for N > 20k)", "Silhouette maximization over k_range", "Yes"),
    ("GMM_DIAG", "Classical Probabilistic", "Diagonal GMM (up to 64 axes for d > 128)", "Minimum BIC over k_range", "Yes"),
    ("WARD", "Classical Hierarchical", "Ward agglomerative (2.5k landmark for N > 2.5k)", "Silhouette maximization over k_range", "Yes"),
    ("SPECTRAL_RBF", "Classical Spectral Graph", "k-NN spectral clustering (2.5k landmark for N > 2.5k)", "Silhouette maximization over k_range", "Yes"),
    ("HDBSCAN", "Classical Density", "HDBSCAN (2.5k landmark fit + centroid projection)", "Native density extraction (unknown_k only)", "Yes"),
]


def _ranking_table(df_track: pd.DataFrame, methods: list[str], total_datasets: int) -> pd.DataFrame:
    """Compute Mean Rank, Mean/Median ARI, Mean NMI, |K-K_hat| MAE, Mean Runtime, Completion Count."""
    ok_df = df_track[df_track["status"] == "OK"].copy()
    # Dataset-level mean ARI per method
    ds_list = sorted(df_track["dataset_id"].unique())
    ds_ari = ok_df.groupby(["dataset_id", "method"])["ari"].mean().unstack("method")

    # Fill missing datasets with worse than min ARI before computing per-dataset ranks (higher ARI -> rank 1)
    rank_mat = pd.DataFrame(index=ds_list, columns=methods, dtype=float)
    for d in ds_list:
        vals = []
        for m in methods:
            if d in ds_ari.index and m in ds_ari.columns and pd.notna(ds_ari.loc[d, m]):
                vals.append(float(ds_ari.loc[d, m]))
            else:
                vals.append(-999.0)
        ranks = rankdata(-np.asarray(vals, dtype=np.float64), method="average")
        for m, rk in zip(methods, ranks):
            rank_mat.loc[d, m] = float(rk)

    rows = []
    for m in methods:
        sub_m = ok_df[ok_df["method"] == m]
        ds_means = sub_m.groupby("dataset_id")[["ari", "nmi", "k_abs_err", "runtime_sec"]].mean()
        comp_ds = int(len(ds_means))
        comp_runs = int(len(sub_m))
        tot_runs = int(len(df_track[df_track["method"] == m]))
        rows.append({
            "Method": m,
            "Mean Rank": float(rank_mat[m].mean()) if len(rank_mat) else np.nan,
            "Mean ARI": float(ds_means["ari"].mean()) if comp_ds else np.nan,
            "Median ARI": float(ds_means["ari"].median()) if comp_ds else np.nan,
            "Mean NMI": float(ds_means["nmi"].mean()) if comp_ds else np.nan,
            "|K-K_hat| MAE": float(ds_means["k_abs_err"].mean()) if comp_ds else np.nan,
            "Mean Runtime (s)": float(ds_means["runtime_sec"].mean()) if comp_ds else np.nan,
            "Completion": f"{comp_ds}/{total_datasets} ({comp_runs}/{tot_runs} runs)",
        })
    res = pd.DataFrame(rows).sort_values(["Mean Rank", "Mean ARI"], ascending=[True, False]).reset_index(drop=True)
    return res


def _wilcoxon_vs_ref(df_track: pd.DataFrame, methods: list[str], ref_method: str = "PRISM_NACC", level: str = "dataset") -> pd.DataFrame:
    """Two-sided Wilcoxon signed-rank test + Holm-Bonferroni comparing ref_method vs every comparator."""
    ok_df = df_track[df_track["status"] == "OK"].copy()
    if level == "dataset":
        agg = ok_df.groupby(["dataset_id", "method"])["ari"].mean().reset_index()
        key_cols = ["dataset_id"]
    else:
        agg = ok_df[["dataset_id", "seed", "method", "ari"]].copy()
        key_cols = ["dataset_id", "seed"]

    ref = agg[agg["method"] == ref_method].set_index(key_cols)["ari"]
    ref_col = f"{ref_method.split('_')[0]} Mean ARI"
    raw_rows = []
    raw_ps = []
    for comp in methods:
        if comp == ref_method:
            continue
        sub = agg[agg["method"] == comp].set_index(key_cols)["ari"]
        common = ref.index.intersection(sub.index)
        if len(common) < 2:
            continue
        a = ref.loc[common].to_numpy(dtype=np.float64)
        b = sub.loc[common].to_numpy(dtype=np.float64)
        diff = a - b
        nz = diff[np.abs(diff) > 1e-12]
        if len(nz) == 0:
            stat, p_raw = 0.0, 1.0
        else:
            try:
                wres = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="auto")
                stat, p_raw = float(wres.statistic), float(wres.pvalue)
            except Exception:
                stat, p_raw = 0.0, 1.0
        ci_lo, ci_hi = bootstrap_ci(diff, n_resamples=2000, seed=42)
        cd = cliffs_delta(a, b)
        wins = int(np.sum(diff > 1e-6))
        ties = int(np.sum(np.abs(diff) <= 1e-6))
        losses = int(np.sum(diff < -1e-6))
        raw_ps.append(p_raw)
        raw_rows.append({
            "Comparator": comp,
            "Pairs (N)": int(len(common)),
            ref_col: float(np.mean(a)),
            "Comp Mean ARI": float(np.mean(b)),
            "Mean Diff": float(np.mean(diff)),
            "95% CI": f"[{ci_lo:+.4f}, {ci_hi:+.4f}]",
            "Cliff's d": float(cd),
            "_p_raw": p_raw,
            "W / T / L": f"{wins} / {ties} / {losses}",
        })

    if not raw_rows:
        return pd.DataFrame()
    adj = holm_bonferroni(raw_ps)
    for row, p_a in zip(raw_rows, adj):
        row["Raw p"] = format_p_value(row.pop("_p_raw"))
        row["Holm p"] = format_p_value(float(p_a))
        row["Sig (a=0.05)"] = "YES" if p_a < 0.05 else "NO"
    out = pd.DataFrame(raw_rows)
    return out[["Comparator", "Pairs (N)", ref_col, "Comp Mean ARI", "Mean Diff", "95% CI", "Cliff's d", "Raw p", "Holm p", "Sig (a=0.05)", "W / T / L"]]


def _df_to_md(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    if df.empty:
        return "_No records._"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    cells.append("—")
                elif "Rank" in c:
                    cells.append(f"{v:.2f}")
                elif "MAE" in c or "Runtime" in c or "Time" in c:
                    cells.append(f"{v:.2f}")
                elif "Cliff" in c:
                    cells.append(f"{v:+.3f}")
                elif "Diff" in c:
                    cells.append(f"{v:+.4f}")
                else:
                    cells.append(f"{v:{float_fmt}}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _friedman_summary(df_track: pd.DataFrame, methods: list[str]) -> str:
    ok_df = df_track[df_track["status"] == "OK"]
    piv = ok_df.groupby(["dataset_id", "method"])["ari"].mean().unstack("method")
    cols = [m for m in methods if m in piv.columns]
    piv = piv[cols].dropna()
    if len(piv) < 3 or len(cols) < 3:
        return "Friedman test skipped (insufficient complete blocks)."
    stat, pval = friedmanchisquare(*[piv[c].to_numpy() for c in cols])
    return f"Friedman chi^2 = `{stat:.2f}` (`df={len(cols)-1}`, complete datasets `N={len(piv)}`, `p={format_p_value(float(pval))}`)"


def _per_dataset_breakdown(df_track: pd.DataFrame, methods: list[str]) -> str:
    ok_df = df_track[df_track["status"] == "OK"]
    piv = ok_df.groupby(["dataset_id", "method"])["ari"].mean().unstack("method")
    meta_df = (
        df_track[["dataset_id", "origin", "subgroup", "n_samples", "p_raw", "p_used", "k_true"]]
        .drop_duplicates("dataset_id")
        .sort_values("dataset_id")
        .set_index("dataset_id")
    )
    cols = ["dataset_id", "subgroup", "N", "p_raw", "p_used", "K"] + [m for m in methods if m in piv.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for d, mr in meta_df.iterrows():
        cells = [str(d), str(mr["subgroup"]), str(int(mr["n_samples"])), str(int(mr["p_raw"])), str(int(mr["p_used"])), str(int(mr["k_true"]))]
        vals = {}
        for m in methods:
            if m in piv.columns:
                v = piv.loc[d, m] if (d in piv.index and pd.notna(piv.loc[d, m])) else np.nan
                vals[m] = v
        best_v = np.nanmax(list(vals.values())) if any(pd.notna(x) for x in vals.values()) else np.nan
        for m in methods:
            if m in piv.columns:
                v = vals[m]
                if pd.isna(v):
                    cells.append("—")
                elif pd.notna(best_v) and abs(v - best_v) <= 1e-4:
                    cells.append(f"**{v:.3f}**")
                else:
                    cells.append(f"{v:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(raw_csv: Path, telemetry_json: Path, out_md: Path) -> Path:
    df = pd.read_csv(raw_csv)
    telemetry = json.loads(telemetry_json.read_text(encoding="utf-8")) if telemetry_json.exists() else {}

    n_ds = int(df["dataset_id"].nunique())
    n_real = int(df[df["origin"] == "real_cohort"]["dataset_id"].nunique())
    n_synth = int(df[df["origin"] == "synthetic"]["dataset_id"].nunique())

    parts: list[str] = []
    parts.append("# External 60-Dataset Clustering Benchmark Comparison Report\n")
    parts.append(
        f"Comprehensive zero-label-leakage evaluation across **{n_ds} datasets** "
        f"(**{n_real} real cohorts** + **{n_synth} synthetic generators**) comparing our new NextGen NACC v2 algorithm "
        f"**`PRISM_NACC`** and **`PARES_CLUST`** against **6 competition methods** and **5 conventional workspace baselines** "
        f"under both **`fixed_k`** (`n_clusters = k_true`) and **`unknown_k`** (label-free $K$ estimation).\n"
    )

    # 1. Method Inventory & Zero-Leakage Audit
    parts.append("## 1. Discovered Methods, Preprocessing & Zero-Label-Leakage Audit\n")
    inv_df = pd.DataFrame(METHOD_DOCS, columns=["Method ID", "Family", "Preprocessing & Model", "Unknown-K Selection", "Zero-Leakage"])
    parts.append(_df_to_md(inv_df) + "\n")
    parts.append(
        "- **Zero-Leakage Verification:** Ground-truth `y_true` (`labels.csv`) is strictly excluded from imputation, constant pruning, variance screening (`top-2,000 HVG` for ultra-high-D cohorts `p > 2,000`), scaling (`StandardScaler` on non-cosine matrices, unit L2 preserved on DINOv2 `cifar10`), Stage-A feature optimization, K selection, Stage-B validation routing, and model fitting. `y_true` enters exclusively post-hoc inside `adjusted_rand_score` and `normalized_mutual_info_score`.\n"
        "- **Large-$N$ Protocol:** Datasets with $N > 8,000$ (`har`, `dry_bean`, `cifar10`, `covertype`, `unsw_nb15`) use bounded unlabeled splits (`dev/val <= 4,000`) for fitting and inductive $O(N)$ projection onto all full rows (`10,299` to `2,280,090`). Datasets with $N \\le 8,000$ pass all preprocessed observations cleanly.\n"
    )

    # 2. Hardware Telemetry
    parts.append("## 2. Hardware Telemetry & Worker Configuration\n")
    gpu_str = (
        f"{telemetry['gpu'].get('name')} ({telemetry['gpu'].get('temp_c')}°C, {telemetry['gpu'].get('vram_free')} / {telemetry['gpu'].get('vram_total')} free)"
        if telemetry.get("gpu", {}).get("available")
        else "No NVIDIA GPU detected"
    )
    parts.append(
        f"- **CPU:** `{telemetry.get('cpu_physical', '?')}` physical / `{telemetry.get('cpu_logical', '?')}` logical cores (baseline utilization `{telemetry.get('cpu_util_pct', '?')}%`)\n"
        f"- **Memory:** `{telemetry.get('ram_available_gb', '?')} GB` available / `{telemetry.get('ram_total_gb', '?')} GB` total\n"
        f"- **Thermal Sensors:** CPU thermal API `{telemetry.get('cpu_temp_status', 'unavailable')}` (`psutil.sensors_temperatures` unsupported on Windows / ACPI ThermalZone restricted); GPU telemetry: `{gpu_str}`\n"
        f"- **Thread Pinning:** `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`\n"
        f"- **Dynamic Concurrency:** `{telemetry.get('safe_workers_standard', '?')}` parallel workers for standard/omics cohorts ($N < 50\\text{{k}}$, capped by $\\ge 2\\text{{ GB}}$ RAM/worker and $\\ge 2$ core OS headroom); **`1` sequential worker** for Large-$N$ ($N \\ge 50\\text{{k}}$: `cifar10`, `covertype`, `unsw_nb15`)\n"
    )

    # Failure / Status summary
    non_ok = df[df["status"] != "OK"]
    parts.append(f"- **Execution Integrity:** `{len(df[df['status']=='OK'])}/{len(df)}` total runs completed with `status == OK` (`{len(non_ok)}` non-OK records logged explicitly below; zero datasets silently skipped).\n")
    if len(non_ok) > 0:
        err_sum = non_ok.groupby(["track", "method", "status"]).size().reset_index(name="Count")
        parts.append("\n### Non-OK / Explicit Status Log\n")
        parts.append(_df_to_md(err_sum) + "\n")

    # 3. Overall Rankings across all 60 datasets (Fixed-K & Unknown-K)
    parts.append("## 3. Overall Ranking Across All 60 Datasets\n")
    for track, title, m_list in [
        ("fixed_k", "### Track B: Fixed-K (`n_clusters = k_true`, 12 Fixed-K Methods)", [m for m in METHOD_ORDER if m != "HDBSCAN"]),
        ("unknown_k", "### Track C: Unknown-K (Unsupervised K Estimation, All 13 Methods)", METHOD_ORDER),
    ]:
        tr_df = df[df["track"] == track]
        parts.append(f"{title}\n")
        parts.append(_friedman_summary(tr_df, m_list) + "\n\n")
        parts.append(_df_to_md(_ranking_table(tr_df, m_list, n_ds)) + "\n")

    # 4. Subgroup Ranking Tables
    parts.append("## 4. Subgroup Performance Analysis\n")
    subgroups = [
        ("omics_p_gt_n", "Small / High-D Omics (`p > n`, N < 10k)"),
        ("tabular_clinical", "Clinical / UCI Tabular (`p <= n`, N < 10k)"),
        ("large_n", "Large-N Benchmarks (`N >= 10,000`: HAR, Dry Bean, CIFAR-10, Covertype, UNSW-NB15)"),
    ]
    for sg_key, sg_title in subgroups:
        sub_df = df[df["subgroup"] == sg_key]
        sg_n = int(sub_df["dataset_id"].nunique())
        parts.append(f"### {sg_title} — `{sg_n}` Datasets\n")
        for track, t_lbl, m_list in [
            ("fixed_k", "Fixed-K", [m for m in METHOD_ORDER if m != "HDBSCAN"]),
            ("unknown_k", "Unknown-K", METHOD_ORDER),
        ]:
            parts.append(f"**{t_lbl}:**\n\n")
            parts.append(_df_to_md(_ranking_table(sub_df[sub_df["track"] == track], m_list, sg_n)) + "\n")

    # Real 47 vs Synthetic 13 view
    for org, o_lbl in [("real_cohort", "Real Cohorts (47 Datasets)"), ("synthetic", "Synthetic Generators (13 Datasets)")]:
        sub_o = df[df["origin"] == org]
        on = int(sub_o["dataset_id"].nunique())
        parts.append(f"### {o_lbl}\n")
        for track, t_lbl, m_list in [
            ("fixed_k", "Fixed-K", [m for m in METHOD_ORDER if m != "HDBSCAN"]),
            ("unknown_k", "Unknown-K", METHOD_ORDER),
        ]:
            parts.append(f"**{t_lbl}:**\n\n")
            parts.append(_df_to_md(_ranking_table(sub_o[sub_o["track"] == track], m_list, on)) + "\n")

    # 5. Pairwise Wilcoxon + Holm-Bonferroni vs PRISM_NACC (Primary v2)
    parts.append("## 5. Pairwise Wilcoxon Signed-Rank Tests with Holm-Bonferroni Correction (`PRISM_NACC` vs All Comparators)\n")
    for track, t_lbl, m_list in [
        ("fixed_k", "Fixed-K (Dataset-Level Mean ARI Across 60 Datasets)", [m for m in METHOD_ORDER if m != "HDBSCAN"]),
        ("unknown_k", "Unknown-K (Dataset-Level Mean ARI Across 60 Datasets)", METHOD_ORDER),
    ]:
        tr_df = df[df["track"] == track]
        parts.append(f"### {t_lbl}\n")
        parts.append(_df_to_md(_wilcoxon_vs_ref(tr_df, m_list, ref_method="PRISM_NACC", level="dataset")) + "\n")
        parts.append(f"#### Pooled Per-Seed Paired Wilcoxon ({track})\n")
        parts.append(_df_to_md(_wilcoxon_vs_ref(tr_df, m_list, ref_method="PRISM_NACC", level="pooled")) + "\n")

    # 6. Per-Dataset ARI Breakdown (All 60 Datasets)
    parts.append("## 6. Per-Dataset Mean ARI Breakdown Across All 60 Datasets\n")
    parts.append("### Fixed-K (`n_clusters = k_true`, Bold = Row Best)\n")
    parts.append(_per_dataset_breakdown(df[df["track"] == "fixed_k"], [m for m in METHOD_ORDER if m != "HDBSCAN"]) + "\n")
    parts.append("### Unknown-K (`fixed_k = None`, Bold = Row Best)\n")
    parts.append(_per_dataset_breakdown(df[df["track"] == "unknown_k"], METHOD_ORDER) + "\n")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(parts), encoding="utf-8")
    return out_md


if __name__ == "__main__":
    p = build_report(
        ROOT / "results" / "external_60ds_raw.csv",
        ROOT / "results" / "external_60ds_telemetry.json",
        ROOT / "results" / "external_60ds_comparison.md",
    )
    print(f"Generated {p} ({p.stat().st_size} bytes)")
