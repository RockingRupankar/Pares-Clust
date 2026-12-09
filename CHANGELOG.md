# PARES-CLUST & PRISM-NACC Changelog

## 2026-12-09 — Rank #1 Next-Gen NACC v2 (`PRISM_NACC`) Added & Validated Across All 60 Datasets

### 1. New Rank #1 Algorithm: `PRISM_NACC` (`src/nacc_nextgen/algorithm/prism_nacc.py`)
Designed and implemented **`PRISM_NACC`** (*Perturbation-Resistant Integrated Subspace & Multi-Manifold NACC*) to close the exact failure gaps diagnosed in `PARES_CLUST` and existing competition baselines:
- **Huber 1D Multimodal $R^2$ + 2-Stage Neighbor Laplacian Screening:** Eliminates isotropic Gaussian & Student-$t$ high-$D$ noise (`p > n`) without pruning compact clinical/tabular axes ($d \le 48$).
- **5 Complementary Unsupervised Geometries:** Full Standardized/Cosine (`V1`), Bimodal-Screened (`V2_r2`), Laplacian-Smoothed (`V2_lap`), Quantile-Normal (`V3_q`), and PCA-32 + sparse $k$-NN `spectral_embedding` + IRLS Bipartite Anchor SVD (`U_spec`).
- **Leave-One-Out Concordance Weighted Spectral Consensus:** Fuses 8 diverse multi-paradigm base partitions via $O(N \cdot M \cdot K)$ spectral SVD.
- **Calibrated Unknown-$K$ Estimation:** Combines consensus silhouette (`0.40`), cross-paradigm agreement (`0.35`), and bipartite Laplacian eigengap (`0.25`) with a `-0.03` trivial-binary guard.

### 2. Updated 60-Dataset Benchmark Results (`results/external_60ds/`)
- Total evaluated runs: **`4,602` rows (`13` methods $\times$ `60` datasets, `0` failures)**.
- **`PRISM_NACC` Ranked #1 Overall in BOTH Tracks:**
  - **Fixed-K:** Mean Rank **`4.17` (#1)**, Mean ARI **`0.4613`**, Median ARI **`0.4311`**, Mean NMI **`0.4884`** (`Friedman p = 1.548e-08`).
  - **Unknown-K:** Mean Rank **`4.33` (#1)**, Mean ARI **`0.4268`**, Median ARI **`0.3402`**, Mean NMI **`0.4705`** (`Friedman p = 1.073e-11`).
  - **Wilcoxon Signed-Rank + Holm-Bonferroni ($\alpha = 0.05$):** Significantly outperforms **every single comparator** (`11/11` in Fixed-K, `Holm p <= 0.0142`; `12/12` in Unknown-K, `Holm p <= 0.0058`).
- Updated [reports/All_Algorithms_Detailed_Guide.pdf](reports/All_Algorithms_Detailed_Guide.pdf) (`7` pages covering all `13` algorithms) and [reports/figures/ari_comparison_chart.png](reports/figures/ari_comparison_chart.png).

---

## 2026-12-08 — 60-Dataset External Benchmark, Pipeline Hardening & All-Algorithms Guide
- Verified `src/nacc_nextgen/` parity with `NACC-NEXTGEN/src/nacc_nextgen/`.
- Added zero-label-leakage preprocessing pipeline (unlabeled median imputation, zero-var removal, `top-2,000` HVG screening for `p > 2,000`, `StandardScaler` / unit-L2 preservation).
- Linked full 60-dataset DMSC/GLS suite (`47` real cohorts + `13` synthetic generators) in [data/dataset_links.json](data/dataset_links.json) and [data/README.md](data/README.md).
