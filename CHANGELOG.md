# PARES-CLUST & PRISM-NACC Changelog

## 2026-12-09 — Rank #1 Next-Gen NACC v2 (`PRISM_NACC`), Full 60-Dataset Validation & Repo Cleanup

### 1. New Rank #1 Algorithm: `PRISM_NACC` (`src/nacc_nextgen/algorithm/prism_nacc.py`)
Designed and built specifically for this project as **Next-Generation NACC v2** (*Perturbation-Resistant Integrated Subspace & Multi-Manifold NACC*) — a general-purpose, strictly zero-label-leakage clustering algorithm solving the failure gaps diagnosed in `PARES_CLUST` and existing baselines:
- **Huber 1D Multimodal $R^2$ + 2-Stage Neighbor Laplacian Screening:** Huber-clips extreme outliers (`[-3.5, 3.5]`), scans 1D threshold splits to isolate axes exceeding the Gaussian null ceiling ($2/\pi \approx 0.637$), and filters via PCA $k$-NN neighbor smoothness (`V2_r2` / `V2_lap`) while using soft weights on compact tabular spaces ($d \le 48$).
- **5 Complementary Unsupervised Geometries:** Standardized/Cosine (`V1`), Bimodal-Screened (`V2_r2`), Laplacian-Smoothed (`V2_lap`), Quantile-Normal (`V3_q`), and PCA-32 (`V4_pca`), plus precomputed sparse $k$-NN `spectral_embedding` (`E_v1`, `E_v2`) and IRLS auto-weighted multi-view bipartite anchor SVD (`U_spec`).
- **Leave-One-Out Concordance Weighted Spectral Consensus:** Fuses 8 diverse multi-paradigm base partitions (`4x Ward`, `2x Spectral`, `Bipartite SVD`, `KMeans++`) via $O(N \cdot M \cdot K)$ spectral SVD with batched nearest-centroid inductive projection for large $N$.
- **Calibrated Unknown-$K$ Estimation:** Combines consensus silhouette (`0.40`), cross-paradigm agreement (`0.35`), and bipartite Laplacian eigengap (`0.25`) with a `-0.03` trivial-binary guard.

### 2. Full 60-Dataset Benchmark Results (`results/external_60ds/`)
- **Total Merged Benchmark:** **`4,602` rows** across **`13` methods $\times$ `60` datasets** (`47` real cohorts + `13` synthetic generators; `0` failures).
- **`PRISM_NACC` Coverage:** **`354` runs** (`177` Fixed-K + `177` Unknown-K across all `60/60` datasets, `0` failures).
- **`PRISM_NACC` Overall Standing:**
  - **Fixed-K:** **Rank #1** (`4.17` Mean Rank, **`0.4613`** Mean ARI, **`0.4311`** Median ARI, **`0.4884`** Mean NMI; `Friedman p = 1.548e-08`).
  - **Unknown-K:** **Rank #1** (`4.33` Mean Rank, **`0.4268`** Mean ARI, **`0.3402`** Median ARI, **`0.4705`** Mean NMI; `Friedman p = 1.073e-11`).
- **Subgroup Leadership:**
  - **Small/High-D Omics (`41` datasets):** **#1 Fixed-K** (`4.05` rank, `0.4671` Mean ARI) & **#1 Unknown-K** (`4.38` rank, `0.4466` Mean ARI).
  - **Clinical/UCI Tabular (`14` datasets):** **#1 Fixed-K** (`5.00` rank, `0.4303` Mean ARI) & **#1 Unknown-K** (`3.86` rank, `0.3998` Mean ARI).
  - **Large-$N$ ($\ge 10\text{k}$, `5` datasets):** **#1 Fixed-K** (`2.80` rank, `0.5000` Mean ARI); **#2 Rank Unknown-K** (`5.30`).
  - **Real Cohorts (`47` datasets):** **#1 Fixed-K** (`4.07` rank, `0.4509` Mean ARI) & **#1 Unknown-K** (`4.07` rank, `0.4143` Mean ARI).
- **Wilcoxon Signed-Rank + Holm-Bonferroni ($\alpha = 0.05$):** Significantly outperforms **every comparator** (`11/11` in Fixed-K, `Holm p <= 0.0142`; `12/12` in Unknown-K, `Holm p <= 0.0058`).

### 3. Documentation, Structure & Standalone Verification
- Updated [reports/All_Algorithms_Detailed_Guide.pdf](reports/All_Algorithms_Detailed_Guide.pdf) (`7` pages covering all `13` algorithms and `3` NACC family members) and [reports/figures/ari_comparison_chart.png](reports/figures/ari_comparison_chart.png).
- Added [docs/BENCHMARK_60DS_METHODOLOGY.md](docs/BENCHMARK_60DS_METHODOLOGY.md), `.gitignore`, and relative GitHub-compatible Markdown links across `README.md`, `CHANGELOG.md`, and `data/README.md`.
- Verified SHA-256 parity across `75` files (`results/`, `reports/`, `src/`, `scripts/`) and passed `python -m pytest -q` (`4 passed`).

---

## 2026-12-08 — 60-Dataset External Benchmark, Pipeline Hardening & All-Algorithms Guide
- Verified `src/nacc_nextgen/` parity with `NACC-NEXTGEN/src/nacc_nextgen/`.
- Added zero-label-leakage preprocessing pipeline (unlabeled median imputation, zero-var removal, `top-2,000` HVG screening for `p > 2,000`, `StandardScaler` / unit-L2 preservation).
- Linked full 60-dataset DMSC/GLS suite (`47` real cohorts + `13` synthetic generators) in [data/dataset_links.json](data/dataset_links.json) and [data/README.md](data/README.md).
