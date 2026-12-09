"""Generate a detailed, publication-grade PDF guide of all 12 clustering algorithms,
their exact working mechanisms, NACC membership status, and 60-dataset benchmark results.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(r"c:\Users\USER\OneDrive\Desktop\NACC Gaps")
OUT_DIR = ROOT / "results"
CHART_PATH = OUT_DIR / "ari_comparison_chart.png"
PDF_PATH = OUT_DIR / "All_Algorithms_Detailed_Guide.pdf"


def build_ari_chart() -> None:
    """Create a grouped horizontal bar chart of Fixed-K vs Unknown-K Mean ARI."""
    methods = [
        ("PRISM_NACC", 0.4613, 0.4268, "NACC"),
        ("PARES_CLUST", 0.3068, 0.3284, "NACC"),
        ("6_NACC_GA_NO_ENSEMBLE", 0.2847, 0.2571, "NACC"),
        ("TWMVC_BG", 0.3831, 0.3584, "Competition"),
        ("WARD", 0.3867, 0.3644, "Classical"),
        ("UNTANGLED", 0.3971, 0.2454, "Competition"),
        ("WGAE_CE", 0.3570, 0.3076, "Competition"),
        ("KMEANS_PP", 0.3481, 0.3408, "Classical"),
        ("SPECTRAL_RBF", 0.3465, 0.3366, "Classical"),
        ("FS_MWK_PP", 0.3329, 0.3016, "Competition"),
        ("GAUFS", 0.3414, 0.2915, "Competition"),
        ("GMM_DIAG", 0.3078, 0.2593, "Classical"),
        ("HDBSCAN", 0.0, 0.2233, "Classical"),
    ]
    # Sort by Unknown-K Mean ARI descending
    methods.sort(key=lambda x: x[2])

    names = [f"{m[0]} {'[NACC]' if m[3] == 'NACC' else ''}" for m in methods]
    fixed = [m[1] for m in methods]
    unknown = [m[2] for m in methods]
    y = np.arange(len(methods))
    h = 0.36

    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=220)
    bars_u = ax.barh(y + h / 2, unknown, height=h, color="#1f6feb", label="Unknown-K Mean ARI")
    bars_f = ax.barh(y - h / 2, fixed, height=h, color="#94a3b8", label="Fixed-K Mean ARI (HDBSCAN N/A)")

    for i, m in enumerate(methods):
        if m[3] == "NACC":
            ax.get_yticklabels()
        ax.text(unknown[i] + 0.005, y[i] + h / 2, f"{unknown[i]:.3f}", va="center", fontsize=7.5, color="#0f172a")
        if fixed[i] > 0:
            ax.text(fixed[i] + 0.005, y[i] - h / 2, f"{fixed[i]:.3f}", va="center", fontsize=7.5, color="#475569")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    for ticklabel, m in zip(ax.get_yticklabels(), methods):
        if m[3] == "NACC":
            ticklabel.set_fontweight("bold")
            ticklabel.set_color("#0f5132")

    ax.set_xlim(0, 0.52)
    ax.set_xlabel("Mean Adjusted Rand Index (ARI) Across 60 Datasets", fontsize=9)
    ax.set_title("60-Dataset External Benchmark: Fixed-K vs Unknown-K Mean ARI", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=220)
    plt.close(fig)


def add_page_number(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawRightString(letter[0] - 0.65 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.drawString(0.65 * inch, 0.45 * inch, "NACC Gaps — Complete Clustering Algorithms Reference & Benchmark Guide")
    canvas.restoreState()


def build_pdf() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_ari_chart()

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="Clustering Algorithms Detailed Working & NACC Membership Guide",
        author="Antigravity Benchmark Pipeline",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, leading=24,
        textColor=colors.HexColor("#0f172a"), spaceAfter=6, alignment=TA_LEFT,
    )
    subtitle_style = ParagraphStyle(
        "SubTitle", parent=styles["Normal"], fontName="Helvetica", fontSize=10.5, leading=14,
        textColor=colors.HexColor("#334155"), spaceAfter=12,
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13.5, leading=17,
        textColor=colors.HexColor("#0f172a"), spaceBefore=12, spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=15,
        textColor=colors.HexColor("#1e3a8a"), spaceBefore=8, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9.3, leading=13,
        textColor=colors.HexColor("#1e293b"), spaceAfter=5, alignment=TA_JUSTIFY,
    )
    bullet_style = ParagraphStyle(
        "Bullet", parent=body_style, leftIndent=14, firstLineIndent=-8, spaceAfter=3.5,
    )
    callout_nacc = ParagraphStyle(
        "CalloutNACC", parent=body_style, backColor=colors.HexColor("#ecfdf5"),
        borderColor=colors.HexColor("#10b981"), borderWidth=0.8, borderPadding=7,
        textColor=colors.HexColor("#064e3b"), spaceBefore=4, spaceAfter=8,
    )
    tbl_hdr = ParagraphStyle("TblHdr", fontName="Helvetica-Bold", fontSize=8.2, leading=10, textColor=colors.white)
    tbl_cell = ParagraphStyle("TblCell", fontName="Helvetica", fontSize=8.0, leading=10, textColor=colors.HexColor("#0f172a"))
    tbl_cell_bold = ParagraphStyle("TblCellB", fontName="Helvetica-Bold", fontSize=8.0, leading=10, textColor=colors.HexColor("#0f172a"))

    story = []

    # --- Cover / Header ---
    story.append(Paragraph("Complete Clustering Algorithms Reference & NACC Membership Guide", title_style))
    story.append(Paragraph(
        "Detailed algorithmic working, mathematical formulation, unsupervised K-estimation, scalability protocol, "
        "NACC membership classification, and 60-dataset zero-label-leakage benchmark results.",
        subtitle_style,
    ))
    story.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#cbd5e1"), spaceAfter=10))

    story.append(Paragraph(
        "<b>NACC Membership Summary:</b> Out of the <b>13 clustering algorithms</b> evaluated in the workspace, "
        "<b>3 belong to the NACC algorithm family</b>: <b>PRISM_NACC</b> (Next-Generation NACC v2 — Rank #1 Overall), "
        "<b>PARES_CLUST</b> (Next-Generation NACC v1), and <b>6_NACC_GA_NO_ENSEMBLE</b> (Original NACC v1 Baseline). "
        "The remaining <b>10 algorithms</b> are external comparators: <b>5 published competition algorithms</b> "
        "(<i>TWMVC_BG, WGAE_CE, UNTANGLED, GAUFS, FS_MWK_PP</i>) and <b>5 classical clustering baselines</b> "
        "(<i>WARD, SPECTRAL_RBF, KMEANS_PP, GMM_DIAG, HDBSCAN</i>). "
        "In particular, <b>WARD is NOT part of NACC</b>; it is a classical hierarchical agglomerative baseline.",
        callout_nacc,
    ))

    # --- Section 1: Classification Table ---
    story.append(Paragraph("1. Algorithm Classification & NACC Membership Matrix", h1_style))
    class_rows = [
        [
            Paragraph("Method ID", tbl_hdr),
            Paragraph("Part of NACC?", tbl_hdr),
            Paragraph("Category / Origin", tbl_hdr),
            Paragraph("Core Mechanism", tbl_hdr),
            Paragraph("Unknown-K Strategy", tbl_hdr),
        ],
        [Paragraph("PRISM_NACC", tbl_cell_bold), Paragraph("YES (NextGen v2)", tbl_cell_bold),
         Paragraph("NACC-NEXTGEN (Rank #1)", tbl_cell),
         Paragraph("Huber 1D-R2 + 2-Stage Laplacian + Quantile + Spectral + Bipartite LOO SVD", tbl_cell),
         Paragraph("Consensus Sil + Cross-Paradigm Agree + Eigengap", tbl_cell)],
        [Paragraph("PARES_CLUST", tbl_cell_bold), Paragraph("YES (NextGen v1)", tbl_cell_bold),
         Paragraph("NACC-NEXTGEN (v1)", tbl_cell),
         Paragraph("DeGSA-FS + 5-obj NSGA-II + Stage-B router + SR-ABGC", tbl_cell),
         Paragraph("SR-K (pred. strength + boot ARI + elbow)", tbl_cell)],
        [Paragraph("6_NACC_GA_NO_ENSEMBLE", tbl_cell_bold), Paragraph("YES (NACC v1)", tbl_cell_bold),
         Paragraph("Original NACC v1 Baseline", tbl_cell),
         Paragraph("DIVI dispersion gates + single-obj GA + MiniBatchKMeans", tbl_cell),
         Paragraph("Silhouette-K + GA k_candidates bits", tbl_cell)],
        [Paragraph("TWMVC_BG", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Competition (PR 2025/26)", tbl_cell),
         Paragraph("6-view anchors + IRLS auto-weighted bipartite SVD", tbl_cell),
         Paragraph("Normalized bipartite Laplacian eigengap", tbl_cell)],
        [Paragraph("WGAE_CE", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Competition (ASOC 2026)", tbl_cell),
         Paragraph("2-layer PyTorch GCN auto-encoder on co-assoc + kNN graph", tbl_cell),
         Paragraph("0.55 Latent Silhouette + 0.45 Modularity Q", tbl_cell)],
        [Paragraph("UNTANGLED", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Competition (Multi-Res SNN)", tbl_cell),
         Paragraph("PCA-30 + SNN graph + 10 Louvain resolutions + Ward", tbl_cell),
         Paragraph("Consensus distance silhouette + plateau", tbl_cell)],
        [Paragraph("GAUFS", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Competition (KBS 2026)", tbl_cell),
         Paragraph("DEAP genetic feature selection + Ward hierarchical", tbl_cell),
         Paragraph("Ward silhouette search in k_band", tbl_cell)],
        [Paragraph("FS_MWK_PP", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Competition (InfSci 2026)", tbl_cell),
         Paragraph("Minkowski L_p weighted KMeans++ consensus (p in [1.2, 3.0])", tbl_cell),
         Paragraph("IMWKmeans probe + weighted CH & Silhouette", tbl_cell)],
        [Paragraph("WARD", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Classical Hierarchical", tbl_cell),
         Paragraph("Ward minimum-variance agglomerative linkage (2.5k landmark)", tbl_cell),
         Paragraph("Silhouette maximization over k_range", tbl_cell)],
        [Paragraph("SPECTRAL_RBF", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Classical Graph Spectral", tbl_cell),
         Paragraph("15-NN graph spectral embedding + KMeans (2.5k landmark)", tbl_cell),
         Paragraph("Silhouette maximization over k_range", tbl_cell)],
        [Paragraph("KMEANS_PP", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Classical Centroid", tbl_cell),
         Paragraph("KMeans++ / MiniBatchKMeans (N > 20k inductive)", tbl_cell),
         Paragraph("Silhouette maximization over k_range", tbl_cell)],
        [Paragraph("GMM_DIAG", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Classical Probabilistic", tbl_cell),
         Paragraph("Diagonal-covariance Gaussian Mixture (<= 64 axes)", tbl_cell),
         Paragraph("Minimum BIC over k_range", tbl_cell)],
        [Paragraph("HDBSCAN", tbl_cell_bold), Paragraph("NO", tbl_cell),
         Paragraph("Classical Density", tbl_cell),
         Paragraph("Hierarchical density clustering (2.5k landmark + centroids)", tbl_cell),
         Paragraph("Native density extraction (unknown_k only)", tbl_cell)],
    ]
    t_class = Table(class_rows, colWidths=[1.32 * inch, 0.95 * inch, 1.32 * inch, 2.01 * inch, 1.60 * inch], repeatRows=1)
    t_class.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("BACKGROUND", (0, 1), (-1, 3), colors.HexColor("#ecfdf5")),
        ("ROWBACKGROUNDS", (0, 4), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_class)
    story.append(Spacer(1, 10))

    # --- Section 2: 60-Dataset Benchmark Rankings & Chart ---
    story.append(Paragraph("2. 60-Dataset External Benchmark Rankings (Zero-Label-Leakage)", h1_style))
    story.append(Paragraph(
        "All 13 methods were benchmarked across <b>60 datasets</b> (47 real omics/clinical/tabular/large-N cohorts + "
        "13 synthetic generators) under <b>Fixed-K</b> (<i>n_clusters = k_true</i>; Friedman chi2 = 58.80, p = 1.548e-08) "
        "and <b>Unknown-K</b> (Friedman chi2 = 77.82, p = 1.073e-11), with zero label leakage (<i>y_true</i> used strictly post-hoc).",
        body_style,
    ))
    story.append(Image(str(CHART_PATH), width=6.9 * inch, height=3.85 * inch))
    story.append(Spacer(1, 6))

    rank_rows = [
        [
            Paragraph("Method", tbl_hdr),
            Paragraph("NACC?", tbl_hdr),
            Paragraph("Fixed-K Rank", tbl_hdr),
            Paragraph("Fixed-K Mean ARI", tbl_hdr),
            Paragraph("Fixed-K Med ARI", tbl_hdr),
            Paragraph("Unknown-K Rank", tbl_hdr),
            Paragraph("Unknown-K Mean ARI", tbl_hdr),
            Paragraph("|K-K_hat| MAE", tbl_hdr),
        ],
        ["PRISM_NACC", "YES", "4.17 (#1)", "0.4613", "0.4311", "4.33 (#1)", "0.4268", "1.98"],
        ["TWMVC_BG", "No", "5.78 (#2)", "0.3831", "0.2792", "6.09 (#5)", "0.3584", "1.61"],
        ["WARD", "No", "5.81 (#3)", "0.3867", "0.2313", "6.02 (#3)", "0.3644", "1.93"],
        ["UNTANGLED", "No", "5.85 (#4)", "0.3971", "0.3717", "7.45 (#8)", "0.2454", "8.18"],
        ["WGAE_CE", "No", "6.28 (#5)", "0.3570", "0.2580", "5.98 (#2)", "0.3076", "2.96"],
        ["SPECTRAL_RBF", "No", "6.52 (#6)", "0.3465", "0.1492", "6.08 (#4)", "0.3366", "1.60"],
        ["KMEANS_PP", "No", "6.62 (#7)", "0.3481", "0.1766", "6.72 (#6)", "0.3408", "1.55"],
        ["GMM_DIAG", "No", "6.78 (#8)", "0.3078", "0.2002", "7.87 (#10)", "0.2593", "5.00"],
        ["FS_MWK_PP", "No", "6.84 (#9)", "0.3329", "0.2077", "7.43 (#7)", "0.3016", "1.69"],
        ["GAUFS", "No", "7.35 (#10)", "0.3414", "0.1899", "8.26 (#11)", "0.2915", "2.25"],
        ["PARES_CLUST", "YES", "7.81 (#11)", "0.3068", "0.1549", "7.47 (#9)", "0.3284", "1.96"],
        ["6_NACC_GA_NO_ENSEMBLE", "YES", "8.19 (#12)", "0.2847", "0.1660", "8.51 (#12)", "0.2571", "1.58"],
        ["HDBSCAN", "No", "N/A", "N/A", "N/A", "8.79 (#13)", "0.2233", "2.37"],
    ]
    fmt_rank_rows = [rank_rows[0]]
    for r in rank_rows[1:]:
        st = tbl_cell_bold if r[1] == "YES" else tbl_cell
        fmt_rank_rows.append([Paragraph(c, st) for c in r])
    t_rank = Table(
        fmt_rank_rows,
        colWidths=[1.42 * inch, 0.52 * inch, 0.85 * inch, 0.90 * inch, 0.88 * inch, 0.92 * inch, 0.95 * inch, 0.76 * inch],
        repeatRows=1,
    )
    t_rank.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#ecfdf5")),
        ("BACKGROUND", (0, 11), (-1, 12), colors.HexColor("#ecfdf5")),
        ("ROWBACKGROUNDS", (0, 2), (-1, 10), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_rank)
    story.append(PageBreak())

    # --- Section 3: Detailed Algorithm Breakdown ---
    story.append(Paragraph("3. Detailed Working of All 13 Clustering Algorithms", h1_style))

    algorithms_detail = [
        {
            "name": "0. PRISM_NACC — Perturbation-Resistant Integrated Subspace & Multi-Manifold NACC",
            "badge": "PART OF NACC: YES (Next-Generation NACC v2 — Overall Rank #1)",
            "source": "NACC-NEXTGEN/src/nacc_nextgen/algorithm/prism_nacc.py & competition/methods/prism_nacc.py",
            "bullets": [
                ("<b>1. Huber 1D Multimodal R^2 & 2-Stage Neighbor Laplacian Screening:</b> Winsorizes extreme outliers (clip [-3.5, 3.5]), scans 1D threshold splits to identify multimodal axes exceeding the Gaussian null ceiling (2/pi ~ 0.637), and filters via PCA k-NN neighbor smoothness (soft-weighted for d <= 48 so low-D clinical structure is never over-pruned).",),
                ("<b>2. 5 Complementary Unsupervised Geometries:</b> Constructs Standardized/Cosine (V1), Bimodal-Screened (V2_r2), Laplacian-Smoothed (V2_lap), Quantile-Normal monotonic-invariant (V3_q), and PCA-32 + precomputed sparse k-NN spectral + IRLS Bipartite Anchor SVD embeddings.",),
                ("<b>3. LOO-Concordance Multi-Paradigm Spectral Fusion:</b> Generates 8 diverse partitions (4x Ward, 2x Spectral, Bipartite SVD, KMeans++), weights them by Leave-One-Out ARI concordance * exp(clipped silhouette), and fuses via O(N * M * K) weighted spectral SVD.",),
                ("<b>4. Calibrated Unknown-K & Rank #1 Performance:</b> Selects K via 0.40 * Consensus_Sil + 0.35 * Cross_Paradigm_Agree + 0.25 * Bipartite_Eigengap (-0.03 binary guard). Achieves #1 Overall in Fixed-K (Mean Rank 4.17, Mean ARI 0.4613) and #1 Overall in Unknown-K (Mean Rank 4.33, Mean ARI 0.4268), significantly beating all comparators (Holm p <= 0.0142).",),
            ],
        },
        {
            "name": "1. PARES_CLUST — Perturbation-Aware Robust Ensemble Subspace Clustering",
            "badge": "PART OF NACC: YES (Primary Next-Generation NACC Algorithm)",
            "source": "NACC-NEXTGEN/src/nacc_nextgen/algorithm/pares_clust.py & competition/methods/pares_clust.py",
            "bullets": [
                ("<b>1. Dependency-Group Feature Screening (DeGSA-FS):</b> Computes unsupervised feature stability/dispersion scores and groups correlated features (Pearson |r| >= 0.85) into dependency groups, assigning soft feature gates and backup redundancy depths (0, 1, 2) so noisy or redundant high-D axes can be pruned without losing modality balance.",),
                ("<b>2. Stability-Robust K Estimation (SR-K):</b> Evaluates candidate cluster counts k in k_range using prediction strength, bootstrap ARI stability across resamples, and silhouette calibration to produce both best_k and a 4-element plausible_k_range (preventing K=2 collapse).",),
                ("<b>3. 5-Objective NSGA-II Stage-A Optimization:</b> Evolves binary chromosomes of length n_groups + 5 (group bits, 2 backup-depth bits, 2 K-index bits, 1 soft-gate bit) on up to 1,000 dev rows to maximize 5 normalized objectives: geometric compactness Q_norm, perturbation retention S_cross (under Gaussian sigma=0.12/0.20 and 80% subsampling), group stability F_group_stab, K-resolution fidelity G_eff_gran, and parsimony 1 - selected/d.",),
                ("<b>4. Stage-B Unsupervised Routing & SR-ABGC Consensus:</b> Routes between a stabilized single MiniBatchKMeans manifold and an ensemble path. When routed to ensemble, generates 6-8 domain-safe views, profiles per-sample reliability (core / border / uncertain fractions), and fuses partitions via Sample-Reliability Adaptive Bipartite Graph Consensus (SR-ABGC), scaling to 581k/2.28M rows via 25k-row consensus fit + inductive centroid projection.",),
                ("<b>Strengths & Benchmark Behavior:</b> Excels on synthetic noisy/sparse high-D datasets (#2 Mean ARI: 0.4605 Fixed-K, 0.5044 Unknown-K; 1.000 ARI on synth_highdim_tnoise) and rises from #10 in Fixed-K (0.3068) to #6 overall in Unknown-K (0.3284) and #4 on Large-N Unknown-K (0.3776).",),
            ],
        },
        {
            "name": "2. 6_NACC_GA_NO_ENSEMBLE — Original NACC v1 Single-Partition GA Baseline",
            "badge": "PART OF NACC: YES (Original NACC v1 Baseline)",
            "source": "NACC-ALGORITHM-COMPETITION/src/competition/methods/nacc_single.py",
            "bullets": [
                ("<b>1. DIVI Dispersion Gating & K-Candidate Discovery:</b> Uses the original NACC v1 pipeline (NACCFitnessEvaluator, nacc_stability mode). When fixed_k is None, runs select_k_unsupervised on up to 1,500 dev rows to pick k_init and constructs a 4-element k_candidates neighborhood [k_init, k_init-1, k_init+1, k_init+2].",),
                ("<b>2. Single-Objective Genetic Algorithm (run_ga):</b> Optimizes a single scalar fitness function over feature selection masks, DIVI gate activation bit (use_divi_gate), and the 4 K-candidate bits across 3 dev seeds (seed, seed+11, seed+23) with population 18-24 for 6-8 generations.",),
                ("<b>3. Single-Partition Final Fit (No Ensemble):</b> Applies the selected DIVI feature gates and boolean feature_mask (falling back to at least 2 features), optionally L2-normalizes for cosine datasets, and fits a single MiniBatchKMeans (n_init=8, batch_size<=2048) with no consensus aggregation.",),
                ("<b>4. Strengths & Limitations:</b> Provides a clean ablation reference proving the value of multi-objective NSGA-II and SR-ABGC routing in PARES_CLUST. Across 60 datasets it ranks #11 in both tracks (0.2847 Fixed-K ARI, 0.2571 Unknown-K ARI), though it maintains low K error (|K-K_hat| MAE = 1.58).",),
            ],
        },
        {
            "name": "3. TWMVC_BG — Two-Stage Auto-Weighted Multi-View Bipartite Graph Clustering",
            "badge": "PART OF NACC: NO (External Competition Method — PR 2025/2026)",
            "source": "NACC-ALGORITHM-COMPETITION/src/competition/methods/twmvc_bg.py",
            "bullets": [
                ("<b>1. Multi-View Anchor Generation:</b> Constructs 6 native feature views via construct_native_multiviews, concatenates truncated per-view slices into L2-normalized X_joint, and runs MiniBatchKMeans on up to 6,000 rows to extract m <= 200 shared anchor centroids per view.",),
                ("<b>2. Stage 1 — Per-View Bipartite Affinity Z^(v):</b> For each view v, computes top-k (k=10) Gaussian RBF similarities between all N samples and the m view-consistent anchors using local median sigma^2, producing sparse row-normalized bipartite graphs Z^(v) in R^{N x m}.",),
                ("<b>3. Stage 2 — IRLS Auto-Weighted Consensus & Spectral SVD:</b> Iteratively updates view weights w_v = 1 / (2 * ||S - Z^(v)||_F) and fused consensus graph S = sum_v w_v Z^(v). Symmetrically normalizes by column degrees d_a^(-1/2), computes TruncatedSVD, and rescales singular vectors by 1/sigma_r to obtain exact bipartite Laplacian eigenvectors.",),
                ("<b>4. Unknown-K Selection & Performance:</b> Selects K via normalized bipartite Laplacian eigengap over lambda_r = 1 - sigma_r^2 (with a gentle 0.90 penalty against trivial K=2 when k_hi >= 4), followed by KMeans on L2-normalized eigenvectors. Ranked #1 in Fixed-K Mean Rank (5.09, Mean ARI 0.3831) and #2 in Unknown-K (5.39, Mean ARI 0.3584).",),
            ],
        },
        {
            "name": "4. WGAE_CE — Weighted Graph Auto-Encoder Cluster Ensemble",
            "badge": "PART OF NACC: NO (External Competition Method — ASOC 2026)",
            "source": "NACC-ALGORITHM-COMPETITION/src/competition/methods/wgae_ce.py",
            "bullets": [
                ("<b>1. Diverse Base Ensemble & Weighted Graph Construction:</b> Standardizes features (PCA-96 if d > 128), builds 8 diverse base partitions (full-space KMeans, PCA-32 KMeans, 75%-subspace KMeans, diagonal GMM), weights them by leave-one-out ARI concordance w_v, and forms weighted co-association matrix A_ce. Blends A = 0.65 * A_ce + 0.35 * A_knn (15-NN Gaussian affinity) and normalizes A_norm = D^(-1/2) A D^(-1/2).",),
                ("<b>2. 2-Layer PyTorch GCN Auto-Encoder:</b> Encodes node features X through two graph-convolutional propagation layers (ReLU + dropout 0.1 + L2-normalized latent Z in R^{N x lat_dim}), trained for up to 55 Adam/CosineAnnealing epochs minimizing BCE(logits_a, A) + 0.25 * MSE(X_hat, X).",),
                ("<b>3. Unknown-K & Performance:</b> Evaluates KMeans on latent Z across k_range and selects K maximizing 0.55 * Silhouette(Z) + 0.45 * Newman-Girvan Modularity Q(A). Ranked #4 Fixed-K (0.3570 ARI) and #3 Unknown-K (5.39 Mean Rank, highest overall Unknown-K Mean NMI = 0.4042).",),
            ],
        },
        {
            "name": "5. UNTANGLED — Multi-Resolution SNN Louvain Consensus Clustering",
            "badge": "PART OF NACC: NO (External Competition Method — Python Port of UnTANGLeD)",
            "source": "NACC-ALGORITHM-COMPETITION/src/competition/methods/untangled.py",
            "bullets": [
                ("<b>1. PCA-30 & Symmetrized k-NN Graph:</b> Standardizes features, projects onto up to 30 principal components, and builds a weighted k-NN graph (k_nn=20) with Gaussian edge weights exp(-d^2 / (2 * sigma^2)) symmetrized across directed neighbors.",),
                ("<b>2. Multi-Resolution Louvain Sweep & Co-Clustering Consensus:</b> Runs Louvain community detection across 10 linearly spaced resolutions in [0.25, 3.6], accumulates binary indicator outer products C = (H_all H_all^T) / n_blocks, converts to consensus distance D = 1 - C, and applies Ward hierarchical linkage.",),
                ("<b>3. Unknown-K & Performance:</b> Scans consensus silhouette on D across k_range with a rolling plateau detector (thresh_frac=0.05). Achieves the highest Fixed-K Mean ARI (0.3971) and Median ARI (0.3717) across 60 datasets, but degrades sharply under Unknown-K (0.2454 Mean ARI, #8) due to high K-estimation error (MAE = 8.18).",),
            ],
        },
        {
            "name": "6. GAUFS — Genetic Algorithm for Unsupervised Feature Selection",
            "badge": "PART OF NACC: NO (External Competition Method — KBS 2026 Official)",
            "source": "NACC-ALGORITHM-COMPETITION/src/competition/methods/gaufs.py",
            "bullets": [
                ("<b>1. DEAP Evolutionary Feature & K Search:</b> Wraps the official salva24/GAUFS package on a subsampled DataFrame (n_fit <= 220 to bound O(n^2) Ward cost). Evolves binary feature masks alongside cluster count opt_k in cluster_number_search_band (npop=32-48, ngen=8-12, cxpb=0.8, mutpb=0.1).",),
                ("<b>2. Ward Fitness & Exponential-Decay Ponderation:</b> Evaluates each chromosome using HierarchicalExperiment(linkage='ward') scored by internal SilhouetteScore, and applies Hall-of-Fame exponential decay feature significance thresholding to select the final feature mask.",),
                ("<b>3. Final Partitioning & Performance:</b> Re-clusters dev/eval data on the selected features using Ward (for small N) or centroid projection. Ranks #9 in Fixed-K (0.3414 ARI) and #10 in Unknown-K (0.2915 ARI), showing strong results on specific omics cohorts (e.g., 0.779 Fixed-K ARI on lung_bhattacharjee).",),
            ],
        },
        {
            "name": "7. FS_MWK_PP — Feature-Selection Minkowski Weighted K-Means++",
            "badge": "PART OF NACC: NO (External Competition Method — Info. Sci. 2026)",
            "source": "NACC-ALGORITHM-COMPETITION/src/competition/methods/fs_mwk_pp.py",
            "bullets": [
                ("<b>1. Minkowski Weighted KMeans++ Engine:</b> Uses component-wise generalized Minkowski 1D centers (convex IRLS for p != 2) and probabilistic mwkmeans++ seeding weighted by w_0^p. Alternates between assigning points under cluster-specific weighted L_p distances and updating feature weights inversely proportional to within-cluster L_p dispersion.",),
                ("<b>2. Multi-Exponent Consensus & Unknown-K Selection:</b> Probes official IMWKmeans (anomalous cluster extraction) to anchor k_imwk, then grid-searches k in k_range and p in {1.5, 2.0, 2.5}, maximizing 0.50 * norm_CH + 0.35 * norm_Sil + 0.15 * prox(k, k_imwk). Performs 5-replication final fits across p in [1.2, 3.0].",),
                ("<b>3. Benchmark Performance:</b> Ranks #7 overall in both Fixed-K (0.3329 ARI) and Unknown-K (0.3016 ARI), with strong Unknown-K omics performance (e.g., 0.882 on ap_breast_kidney, 0.890 on ap_ovary_kidney), at higher runtime cost (53.77s Unknown-K mean).",),
            ],
        },
        {
            "name": "8. WARD — Classical Ward Minimum-Variance Agglomerative Clustering",
            "badge": "PART OF NACC: NO (Classical Hierarchical Baseline)",
            "source": "scripts/run_external_60ds_benchmark.py & NACC-NEXTGEN/baselines/clustering/algorithms.py",
            "bullets": [
                ("<b>1. Bottom-Up Variance Minimization:</b> Starts with each observation as its own singleton cluster and iteratively merges the pair of clusters that yields the smallest increase in total within-cluster sum-of-squares (SSE).",),
                ("<b>2. Landmark Scaling & Unknown-K:</b> Runs exact AgglomerativeClustering(linkage='ward') when N <= 2,500; for N > 2,500, fits Ward on a 2,500-point random landmark subsample and inductively assigns remaining rows to nearest cluster centroids. When K is unknown, selects K maximizing Silhouette score on up to 1,500 dev rows.",),
                ("<b>3. Benchmark Performance:</b> Despite its simplicity and sub-second speed (0.05s Fixed-K, 0.48s Unknown-K), WARD is #2 in Fixed-K Rank (5.10, Mean ARI 0.3867) and #1 overall in Unknown-K (5.27 Mean Rank, 0.3644 Mean ARI), including #1 on Large-N benchmarks (0.4912 Fixed-K, 0.3969 Unknown-K).",),
            ],
        },
        {
            "name": "9. SPECTRAL_RBF — Classical k-NN Graph Spectral Clustering",
            "badge": "PART OF NACC: NO (Classical Graph Spectral Baseline)",
            "source": "scripts/run_external_60ds_benchmark.py",
            "bullets": [
                ("<b>1. Graph Affinity & Laplacian Embedding:</b> Builds a 15-nearest-neighbor affinity graph (affinity='nearest_neighbors'), computes the normalized graph Laplacian eigenvectors, and clusters the spectral embedding via KMeans.",),
                ("<b>2. Landmark Scaling & Unknown-K:</b> Fits directly for N <= 2,500 and uses a 2,500-row landmark + centroid assignment for larger datasets; selects K by Silhouette maximization on up to 1,500 dev rows.",),
                ("<b>3. Benchmark Performance:</b> Ranks #5 in Fixed-K (0.3465 ARI) and #4 in Unknown-K (0.3366 ARI, 5.40 Mean Rank), excelling on non-linear manifolds and high-D omics (e.g., 0.996 on tcga_pancan_uci401, 1.000 on synth_nonlinear_batch).",),
            ],
        },
        {
            "name": "10. KMEANS_PP — Classical K-Means++ / MiniBatchKMeans",
            "badge": "PART OF NACC: NO (Classical Centroid Baseline)",
            "source": "scripts/run_external_60ds_benchmark.py",
            "bullets": [
                ("<b>1. Smart Seeding & Lloyd Iterations:</b> Uses k-means++ D^2-weighted probabilistic centroid initialization (n_init=8, max_iter=150) for N <= 20,000, and switches to MiniBatchKMeans (batch_size=2048) + batched cdist projection for N > 20,000.",),
                ("<b>2. Unknown-K & Performance:</b> Selects K via Silhouette maximization over k_range. Ranks #6 Fixed-K (0.3481 ARI) and #5 Unknown-K (0.3408 ARI), achieving the lowest Unknown-K |K-K_hat| MAE (1.55) across all 12 methods.",),
            ],
        },
        {
            "name": "11. GMM_DIAG — Diagonal-Covariance Gaussian Mixture Model",
            "badge": "PART OF NACC: NO (Classical Probabilistic Baseline)",
            "source": "scripts/run_external_60ds_benchmark.py",
            "bullets": [
                ("<b>1. EM with Diagonal Covariances:</b> Fits a K-component Gaussian Mixture Model (covariance_type='diag', up to 64 leading features when d > 128, regularization fallback 1e-4 -> 1e-2 -> 1e-1) via Expectation-Maximization.",),
                ("<b>2. Unknown-K & Performance:</b> Selects K by minimizing Bayesian Information Criterion (BIC). Ranks #8 Fixed-K (0.3078) and #9 Unknown-K (0.2593) overall, but dominates the 13 synthetic benchmarks (#1 Mean ARI: 0.5709 Fixed-K, 0.5404 Unknown-K).",),
            ],
        },
        {
            "name": "12. HDBSCAN — Hierarchical Density-Based Spatial Clustering",
            "badge": "PART OF NACC: NO (Classical Density Baseline — Unknown-K Only)",
            "source": "scripts/run_external_60ds_benchmark.py",
            "bullets": [
                ("<b>1. Density Hierarchy & Stability Extraction:</b> Estimates mutual reachability distances, builds a minimum spanning tree, condenses the cluster hierarchy using min_cluster_size = clip(0.02*n, 5, 30), and extracts maximally persistent clusters (labeling outliers as -1).",),
                ("<b>2. Landmark Projection & Limitations:</b> Fits on up to 2,500 dev rows and projects larger evaluation sets to nearest non-noise cluster centroids. Does not accept fixed_k (logged as NOT_SUPPORTED_FIXED_K). Ranks #12 in Unknown-K (0.2233 Mean ARI, 0.0590 Median ARI) due to density sensitivity in high-dimensional spaces.",),
            ],
        },
    ]

    for alg in algorithms_detail:
        block = [
            Paragraph(alg["name"], h2_style),
            Paragraph(f"<b>{alg['badge']}</b> &nbsp;|&nbsp; <i>Source: {alg['source']}</i>", body_style),
        ]
        for (b_text,) in alg["bullets"]:
            block.append(Paragraph(f"&bull; {b_text}", bullet_style))
        block.append(Spacer(1, 5))
        story.append(KeepTogether(block))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"PDF generated: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    build_pdf()
