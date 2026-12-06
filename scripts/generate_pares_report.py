"""Generate figures and the standalone PARES-CLUST Final 5-Dataset Research Report PDF."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_TABLES = PROJECT_ROOT / "results" / "tables"
RESULTS_ABL = PROJECT_ROOT / "results" / "ablations"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
PDF_OUT = PROJECT_ROOT / "reports" / "PARES_CLUST_Final_5Dataset_Report.pdf"

DS_LABELS = {
    "har": "HAR\n(10.3k, 561d)",
    "covertype": "Covertype\n(581k, 54d)",
    "dry_bean": "Dry Bean\n(13.6k, 16d)",
    "cifar10": "CIFAR-10 DINOv2\n(60k, 384d)",
    "unsw_nb15": "UNSW-NB15\n(2.28M, 83d)",
}
DS_ORDER = ["har", "covertype", "dry_bean", "cifar10", "unsw_nb15"]


def _generate_charts() -> tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_clean = pd.read_csv(RESULTS_TABLES / "pares_clean_5datasets_only.csv")
    df_stage = pd.read_csv(RESULTS_TABLES / "pares_stage_abc_5datasets.csv")
    df_full = pd.read_csv(RESULTS_TABLES / "pares_fullscale_validation.csv")
    df_abl = pd.read_csv(RESULTS_ABL / "pares_ablations_A_to_K4.csv")
    df_scale = pd.read_csv(RESULTS_TABLES / "pares_scaling_curve.csv")

    # Figure 1: 5-Dataset Track B vs Track C & Full-Scale Performance
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    x = np.arange(len(DS_ORDER))
    w = 0.25

    sub_b = df_clean[df_clean["track"] == "track_b"].set_index("dataset_id")
    sub_c = df_clean[df_clean["track"] == "track_c"].set_index("dataset_id")
    st_c = df_stage[df_stage["track"] == "track_c"].set_index("dataset_id")

    ari_b = [float(sub_b.loc[d, "ari_mean"]) for d in DS_ORDER]
    ari_c = [float(sub_c.loc[d, "ari_mean"]) for d in DS_ORDER]
    pert_c = [float(st_c.loc[d, "stage_c_all_pert_ari"]) for d in DS_ORDER]

    axes[0].bar(x - w, ari_b, width=w, label="Track B (Fixed-K) Clean ARI", color="#1D4ED8")
    axes[0].bar(x, ari_c, width=w, label="Track C (Unknown-K) Clean ARI", color="#0EA5E9")
    axes[0].bar(x + w, pert_c, width=w, label="Stage-C All-Pert Stability ARI", color="#10B981")
    for idx in range(len(DS_ORDER)):
        axes[0].text(x[idx] - w, ari_b[idx] + 0.015, f"{ari_b[idx]:.2f}", ha="center", fontsize=7.5)
        axes[0].text(x[idx], ari_c[idx] + 0.015, f"{ari_c[idx]:.2f}", ha="center", fontsize=7.5)
        axes[0].text(x[idx] + w, pert_c[idx] + 0.015, f"{pert_c[idx]:.2f}", ha="center", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([DS_LABELS[d] for d in DS_ORDER], fontsize=8)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Adjusted Rand Index (ARI)", fontsize=9)
    axes[0].set_title("PARES-CLUST Performance Across 5 Benchmarks", fontsize=10, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.5, loc="upper left")

    # Right panel: NMI & Full-Scale Validation without overlapping text labels
    nmi_b = [float(sub_b.loc[d, "nmi_mean"]) for d in DS_ORDER]
    nmi_c = [float(sub_c.loc[d, "nmi_mean"]) for d in DS_ORDER]
    f_map = {(r["dataset_id"], r["track"]): float(r["ari_vs_truth"]) for _, r in df_full.iterrows()}
    full_vals = [f_map.get((d, "track_c"), float("nan")) for d in DS_ORDER]

    axes[1].bar(x - 0.24, nmi_b, width=0.22, label="Track B Clean NMI", color="#6366F1")
    axes[1].bar(x, nmi_c, width=0.22, label="Track C Clean NMI", color="#F59E0B")
    full_x = [x[i] + 0.24 for i, fv in enumerate(full_vals) if not np.isnan(fv)]
    full_y = [fv for fv in full_vals if not np.isnan(fv)]
    axes[1].bar(full_x, full_y, width=0.22, label="Full-Scale Track C ARI (581k/60k/2.28M)", color="#DC2626")

    for idx in range(len(DS_ORDER)):
        axes[1].text(x[idx] - 0.24, nmi_b[idx] + 0.015, f"{nmi_b[idx]:.2f}", ha="center", fontsize=7.0)
        axes[1].text(x[idx], nmi_c[idx] + 0.015, f"{nmi_c[idx]:.2f}", ha="center", fontsize=7.0)
        if not np.isnan(full_vals[idx]):
            axes[1].text(x[idx] + 0.24, full_vals[idx] + 0.015, f"{full_vals[idx]:.2f}", ha="center", fontsize=7.0, color="#B91C1C", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([DS_LABELS[d] for d in DS_ORDER], fontsize=8)
    axes[1].set_ylim(0, 0.92)
    axes[1].set_ylabel("NMI / Full-Scale ARI", fontsize=9)
    axes[1].set_title("Cluster Structure Recovery & Million-Scale Validation", fontsize=10, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.3, loc="upper left")

    fig.tight_layout()
    fig1_path = FIG_DIR / "pares_5datasets_overview.png"
    fig.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Ablation Drop Analysis & O(N) Scaling Curve
    fig2, axes2 = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    core_variants = [
        ("A_Full_PARES_CLUST", "A: Full PARES-CLUST"),
        ("B_No_DepGroups", "B: No DeGSA Groups"),
        ("C_No_Backup_Redundancy", "C: No Backup Redund."),
        ("D_Naive_Silhouette_K", "D: Naive Silh. K"),
        ("E_No_PFViews_Fallback", "E: No PF-Views"),
        ("F_No_SR_ABGC_Use_SAEAC", "F: No SR-ABGC"),
        ("G_Fixed_Single_NoRouter", "G: Fixed Single"),
        ("J_No_Feature_Selection", "J: No Feature Sel."),
    ]
    abl_agg = df_abl.groupby("variant")[["ari_truth_mean", "all_pert_ari_mean"]].mean()
    v_labels = [lbl for k, lbl in core_variants if k in abl_agg.index]
    v_ari = [float(abl_agg.loc[k, "ari_truth_mean"]) for k, _ in core_variants if k in abl_agg.index]
    v_pert = [float(abl_agg.loc[k, "all_pert_ari_mean"]) for k, _ in core_variants if k in abl_agg.index]

    yx = np.arange(len(v_labels))
    axes2[0].barh(yx + 0.18, v_ari, height=0.34, label="Mean Clean ARI", color="#2563EB")
    axes2[0].barh(yx - 0.18, v_pert, height=0.34, label="Mean Stage-C Pert ARI", color="#10B981")
    axes2[0].set_yticks(yx)
    axes2[0].set_yticklabels(v_labels, fontsize=8)
    axes2[0].invert_yaxis()
    axes2[0].set_xlim(0, 0.85)
    axes2[0].set_xlabel("Score Across All 5 Datasets", fontsize=9)
    axes2[0].set_title("PARES-CLUST Component Ablations (5-Dataset Avg)", fontsize=10, fontweight="bold")
    axes2[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes2[0].legend(fontsize=7.5, loc="lower right")

    # Memory / Runtime Scaling Curve
    pares_sc = df_scale[(df_scale["method"] == "PARES_SR_ABGC_Sparse_ON") & (df_scale["status"] == "completed")]
    unt_sc = df_scale[(df_scale["method"] == "Untangled_Uncapped_DenseC") & (df_scale["status"] == "completed")]
    wga_sc = df_scale[(df_scale["method"] == "WGAE_CE_Uncapped_DenseA") & (df_scale["status"] == "completed")]
    axes2[1].plot(pares_sc["n_rows"], pares_sc["peak_mb"], "o-", color="#10B981", lw=2.2, label="PARES-CLUST SR-ABGC O(N) Sparse")
    axes2[1].plot(unt_sc["n_rows"], unt_sc["peak_mb"], "s--", color="#DC2626", lw=1.8, label="Untangled Dense O(N^2) (stops at 5k)")
    axes2[1].plot(wga_sc["n_rows"], wga_sc["peak_mb"], "^--", color="#F59E0B", lw=1.8, label="WGAE-CE Dense O(N^2) (stops at 2.5k)")
    axes2[1].set_xscale("log")
    axes2[1].set_yscale("log")
    axes2[1].set_ylim(2.0, 2200.0)
    axes2[1].set_xlabel("Number of Samples N (log scale)", fontsize=9)
    axes2[1].set_ylabel("Peak Python Memory MB (log scale)", fontsize=9)
    axes2[1].set_title("Sparse Anchor Memory Scaling vs O(N^2) Solvers", fontsize=10, fontweight="bold")
    axes2[1].grid(True, which="both", linestyle="--", alpha=0.3)
    axes2[1].legend(fontsize=7.5, loc="lower right")

    fig2.tight_layout()
    fig2_path = FIG_DIR / "pares_ablations_and_scaling.png"
    fig2.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig2)
    return fig1_path, fig2_path


def _make_table(data: list[list[str]], col_widths: list[float], header_bg: str = "#0F172A") -> Table:
    styles = getSampleStyleSheet()
    cell_hdr = ParagraphStyle("th", parent=styles["Normal"], fontSize=8.0, leading=10, textColor=colors.white, fontName="Helvetica-Bold")
    cell_body = ParagraphStyle("td", parent=styles["Normal"], fontSize=7.8, leading=9.8, textColor=colors.HexColor("#1E293B"))

    formatted = []
    for r_i, row in enumerate(data):
        style = cell_hdr if r_i == 0 else cell_body
        formatted.append([Paragraph(str(val), style) for val in row])

    tbl = Table(formatted, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def build_pdf() -> Path:
    fig1_path, fig2_path = _generate_charts()
    df_clean = pd.read_csv(RESULTS_TABLES / "pares_clean_5datasets_only.csv")
    df_stage = pd.read_csv(RESULTS_TABLES / "pares_stage_abc_5datasets.csv")
    df_full = pd.read_csv(RESULTS_TABLES / "pares_fullscale_validation.csv")
    df_degsa = pd.read_csv(RESULTS_TABLES / "pares_degsa_fs_5datasets.csv").set_index("dataset_id")
    df_srk = pd.read_csv(RESULTS_TABLES / "pares_srk_k_selection_5datasets.csv").set_index("dataset_id")
    df_score = pd.read_csv(RESULTS_TABLES / "pares_cross_dataset_scorecard.csv").set_index("track")
    df_abl = pd.read_csv(RESULTS_ABL / "pares_ablations_A_to_K4.csv")

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=20, leading=24, textColor=colors.HexColor("#0F172A"), spaceAfter=6)
    sub_st = ParagraphStyle("SubCustom", parent=styles["Normal"], fontSize=10.5, leading=14, textColor=colors.HexColor("#475569"), spaceAfter=14)
    h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=13.5, leading=17, textColor=colors.HexColor("#1D4ED8"), spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=9.3, leading=13, textColor=colors.HexColor("#1E293B"), spaceAfter=6)
    callout = ParagraphStyle("Callout", parent=styles["Normal"], fontSize=9.0, leading=12.5, textColor=colors.HexColor("#0F172A"), backColor=colors.HexColor("#EFF6FF"), borderPadding=8, borderWidth=0.6, borderColor=colors.HexColor("#93C5FD"), spaceAfter=8)

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    story = []

    # Title & Definition
    story.append(Paragraph("PARES-CLUST: Final Architecture &amp; 5-Dataset Research Report", title_st))
    story.append(Paragraph(
        "<b>Perturbation-Aware, Reliability-Guided, Dependency-Safe Adaptive Ensemble Clustering</b> — Standalone Package Documentation, Architecture Specification, &amp; Multi-Dataset Experimental Evaluation",
        sub_st,
    ))
    story.append(Paragraph(
        "<b>Executive Definition:</b> PARES-CLUST is an unsupervised evolutionary ensemble clustering algorithm designed as the next-generation successor to NACC. Rather than optimizing raw internal silhouette scores—which collapse on mixed tabular data or high-dimensional distributions into trivial <i>K=2</i> splits—and rather than pruning individual features blindly, PARES-CLUST performs <b>dependency-group fault-tolerant feature selection (DeGSA-FS)</b>, <b>stability-calibrated resolution selection (SR-K)</b>, <b>perturbation-fingerprinted view ensemble generation (PF-Views)</b>, <b>O(N) Core-anchor bipartite diffusion consensus (SR-ABGC)</b>, and <b>unlabeled Stage-B regime routing</b> strictly without accessing ground-truth labels.",
        callout,
    ))

    # Architecture Table
    story.append(Paragraph("1. Five-Stage Pipeline &amp; Module Architecture", h1))
    arch_rows = [
        ["Module", "Component Name", "Core Mechanism &amp; Design Gap Solved"],
        ["Stage 1", "DeGSA-FS (Mixed Gates + Dep. Groups)", "Combines MAD/IQR continuous gates + Bernoulli categorical gates so sparse one-hot axes are preserved alongside continuous axes; groups |rho| &gt;= 0.85 via Agglomerative Clustering so backup redundancy survives block_burst_dropout."],
        ["Stage 2", "SR-K (Stability-Calibrated K Estimator)", "Sweeps K in [k_min, k_max] using 20th-percentile Tibshirani-Walther prediction strength, bootstrap ARI reproducibility, and 2nd-order log-inertia elbow curvature to prevent K=2 Silhouette collapse."],
        ["Stage 3", "NSGA-II + PF-Views", "Jointly evolves group switches, backup level (0/1/2), K, and feature gating over 5 objectives: [Q_norm, S_cross, F_group_stab, G_eff_gran, -C_pars], then generates non-destructive base views (KMeans++, Boot85, Trimmed KM, MWK L1.6, Sub95)."],
        ["Stage 4", "Sample Reliability &amp; SR-ABGC", "Profiles per-sample weighted concordance tiers (Core s_i &gt;= 0.80, Border &gt;= 0.50, Uncertain &lt; 0.50) and constructs an O(N x M_anch) sparse Core-anchor bipartite graph for non-canceling label diffusion and inductive O(N) projection."],
        ["Stage 5", "Stage-B Unlabeled Router", "Measures perturbation risk-adjusted utility U = E[ARI] - 0.25*Std[ARI] across held-out Stage-B perturbations (feature jitter, missing imputation, outliers) to adaptively select SR-ABGC vs stabilized single-path inference."],
    ]
    story.append(_make_table(arch_rows, [0.70 * inch, 1.85 * inch, 4.85 * inch]))
    story.append(Spacer(1, 0.14 * inch))

    # 5 Datasets Summary
    story.append(Paragraph("2. Bundled 5-Dataset Benchmark Suite (Strictly Zero Label Leakage)", h1))
    ds_rows = [
        ["Dataset ID", "Domain &amp; Modality", "Full N", "Dims (d)", "True K", "Protocol Splits (Dev / Val / Eval)"],
        ["har", "Human Activity (Smartphone Sensors)", "10,299", "561", "6", "Dev=2,500 / Val=2,500 / Full=10,299"],
        ["covertype", "Forest Covertype (Mixed Cont. + 44 Binary)", "581,012", "54", "7", "Dev=4,000 / Val=4,000 / Sub=12k &amp; Full=581k"],
        ["dry_bean", "Dry Bean Morphology (Continuous Tabular)", "13,611", "16", "7", "Dev=3,000 / Val=3,000 / Full=13,611"],
        ["cifar10", "CIFAR-10 Vision (Self-Supervised DINOv2 ViT-S/14 L2)", "60,000", "384", "10", "Dev=4,000 / Val=4,000 / Sub=12k &amp; Full=60k"],
        ["unsw_nb15", "UNSW-NB15 Cyber Traffic (Imbalanced 9:1)", "2,280,090", "83", "2 (10 sub)", "Dev=4,000 / Val=4,000 / Sub=12k &amp; Full=2.28M"],
    ]
    story.append(_make_table(ds_rows, [0.85 * inch, 2.25 * inch, 0.78 * inch, 0.72 * inch, 0.75 * inch, 2.05 * inch]))
    story.append(PageBreak())
    story.append(Image(str(fig1_path), width=7.25 * inch, height=2.45 * inch))
    story.append(Spacer(1, 0.06 * inch))

    # Section 3: Detailed Multi-Seed Results Across 5 Datasets
    story.append(Paragraph("3. Final PARES-CLUST Results Across the 5 Datasets (10-Seed Protocol)", h1))
    story.append(Paragraph(
        "The table below reports 10-seed clean accuracy, cluster count recovery, Stage-C known/unseen perturbation stability, and DeGSA-FS / SR-K diagnostics across both Track B (Fixed True K) and Track C (Unknown K).",
        body,
    ))

    res_rows = [["Dataset", "Track", "K (Mean)", "Feats", "Clean ARI (Mean±Std)", "Clean NMI", "Clean ACC", "Stage-C All Pert ARI", "Stage-C Unseen ARI"]]
    st_idx = df_stage.set_index(["dataset_id", "track"])
    cl_idx = df_clean.set_index(["dataset_id", "track"])
    for ds in DS_ORDER:
        for tr, tr_lbl in [("track_b", "Fixed-K (B)"), ("track_c", "Unknown-K (C)")]:
            rc = cl_idx.loc[(ds, tr)]
            rs = st_idx.loc[(ds, tr)]
            res_rows.append([
                ds,
                tr_lbl,
                f"{float(rc['chosen_k_mean']):.1f}",
                f"{float(rc['n_features_used']):.1f}",
                f"{float(rc['ari_mean']):.4f} ± {float(rc['ari_std']):.3f}",
                f"{float(rc['nmi_mean']):.4f}",
                f"{float(rc['acc_mean']):.4f}",
                f"{float(rs['stage_c_all_pert_ari']):.4f}",
                f"{float(rs['stage_c_unseen_pert_ari']):.4f}",
            ])
    story.append(_make_table(res_rows, [0.78 * inch, 0.90 * inch, 0.62 * inch, 0.55 * inch, 1.32 * inch, 0.75 * inch, 0.75 * inch, 0.86 * inch, 0.87 * inch]))
    story.append(Spacer(1, 0.08 * inch))

    # Full-Scale & Cross-Dataset Scorecard Summary
    story.append(Paragraph("4. Full-Scale (581k / 60k / 2.28M) &amp; Cross-Dataset Competition Standing", h1))
    full_rows = [["Dataset", "Full Eval N", "Track", "Chosen K", "Feats Used", "Full ARI", "Full NMI", "Full ACC", "Predict Time", "Peak Mem (MB)"]]
    for _, r in df_full.iterrows():
        full_rows.append([
            str(r["dataset_id"]),
            f"{int(r['n_rows']):,}",
            "Fixed-K (B)" if r["track"] == "track_b" else "Unknown-K (C)",
            str(int(r["chosen_k"])),
            str(int(r["n_features_used"])),
            f"{float(r['ari_vs_truth']):.4f}",
            f"{float(r['nmi_vs_truth']):.4f}",
            f"{float(r['cluster_acc']):.4f}",
            f"{float(r['predict_runtime_sec']):.2f}s",
            f"{float(r['predict_peak_mb']):.1f}",
        ])
    story.append(_make_table(full_rows, [0.78 * inch, 0.82 * inch, 0.90 * inch, 0.60 * inch, 0.72 * inch, 0.68 * inch, 0.68 * inch, 0.68 * inch, 0.72 * inch, 0.82 * inch]))
    story.append(Spacer(1, 0.07 * inch))

    sc_c = df_score.loc["track_c"]
    sc_b = df_score.loc["track_b"]
    story.append(Paragraph(
        f"<b>Cross-Dataset Benchmark Highlights (7 Competing Algorithms):</b> "
        f"In <b>Track C (Unknown-K)</b>, PARES-CLUST ranks <b>#3 overall</b> (composite <b>{float(sc_c['composite_score']):.4f}</b>) while ranking <b>#1 across all 7 methods in Full-Scale ARI ({float(sc_c['full_ari']):.4f})</b> and <b>#1 in Unseen-Perturbation Truth ARI ({float(sc_c['pert_truth_unseen']):.4f})</b>, powered by UNSW-NB15 full-2.28M ARI <b>0.5463</b> vs 0.2269 runner-up. "
        f"In <b>Track B (Fixed-K)</b>, PARES-CLUST ranks <b>#1 in both All-Perturbation Stability ARI ({float(sc_b['pert_all']):.4f})</b> and <b>Unseen-Shift Stability ARI ({float(sc_b['pert_unseen']):.4f})</b> across 10 seeds.",
        callout,
    ))
    story.append(PageBreak())

    # Component Diagnostics & Ablations
    story.append(Paragraph("5. Module Diagnostics, Ablation Evidence &amp; Memory Scaling", h1))
    story.append(Image(str(fig2_path), width=7.25 * inch, height=2.72 * inch))
    story.append(Spacer(1, 0.08 * inch))

    diag_rows = [["Dataset", "DeGSA-FS Feats", "Jaccard Stab.", "Kuncheva Index", "SR-K Native K (Std)", "True K", "SR-K Native ARI", "Oracle K ARI"]]
    for ds in DS_ORDER:
        rf = df_degsa.loc[ds]
        rk = df_srk.loc[ds]
        diag_rows.append([
            ds,
            f"{float(rf['avg_selected_features']):.1f}",
            f"{float(rf['jaccard_mean']):.3f}±{float(rf['jaccard_std']):.2f}",
            f"{float(rf['kuncheva_mean']):.3f}",
            f"{float(rk['k_native_mean']):.1f} (±{float(rk['k_native_std']):.1f})",
            str(int(rk["k_true"])),
            f"{float(rk['ari_truth_native']):.4f}",
            f"{float(rk['ari_truth_oracle']):.4f}",
        ])
    story.append(_make_table(diag_rows, [0.80 * inch, 0.90 * inch, 1.05 * inch, 0.95 * inch, 1.05 * inch, 0.55 * inch, 1.05 * inch, 1.05 * inch]))
    story.append(Spacer(1, 0.08 * inch))

    story.append(Paragraph(
        "<b>Key Research Conclusions &amp; Honest Failure Analysis:</b> "
        "(1) <b>Backup redundancy (Variant C)</b> is mathematically indispensable: removing redundant group backups causes clean mean ARI to crash severely (e.g., CIFAR-10: 0.5390 -&gt; 0.1089; UNSW-NB15: 0.2091 -&gt; 0.0008). "
        "(2) <b>Representation matters on raw pixels:</b> frozen self-supervised DINOv2 ViT-S/14 L2 lifts CIFAR-10 ARI from 0.0357 (Raw PCA-128) and 0.1480 (ResNet-18) to 0.6056 at 60k scale. "
        "(3) <b>Known limitations for future work:</b> under Track C multi-seed noise, HAR SR-K averages K=3.5 (truth K=6) because binary postural clusters dominate global inertia, and Covertype continuous soil/elevation axes overlap heavily in Euclidean L2 space (ARI 0.02–0.04 across most centroid methods). Finally, Stage-B validation overhead averages ~26s/fit compared to ~5s non-evolutionary single-pass solvers.",
        body,
    ))

    doc.build(story)
    return PDF_OUT


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated {out} ({out.stat().st_size} bytes)")
