# 60-Dataset External Benchmark Methodology & Algorithm Classification

## 1. Scope & Datasets
- **Total Datasets:** `60` (`47` real cohorts + `13` synthetic stress-test generators) from the unified `DMSC / GLS` schema (`features.parquet` + `labels.csv`), linked in [data/README.md](../data/README.md) and [data/dataset_links.json](../data/dataset_links.json).
- **Subgroups:**
  - **Small / High-D Omics (`p > n`, $N < 10\text{k}$):** `41` datasets
  - **Clinical / UCI Tabular (`p <= n`, $N < 10\text{k}$):** `14` datasets
  - **Large-$N$ ($N \ge 10\text{k}$):** `5` datasets (`har`, `dry_bean`, `cifar10`, `covertype`, `unsw_nb15`)

## 2. Zero-Label-Leakage Preprocessing
1. **Unlabeled Median Imputation:** Missing values (`arrhythmia`: 408 NaNs, `dermatology`: 8 NaNs, `lymphoma3_alizadeh`: 12,269 NaNs) are imputed column-wise using `dev`-split medians only.
2. **Constant-Feature Removal & Variance Screening:** Zero-variance columns are dropped; for ultra-high-dimensional cohorts ($p > 2,000$, up to `chemo_taxane` $p = 61,359$), the top `2,000` highest-variance features are retained strictly without labels.
3. **Scaling:** `StandardScaler` is applied to Euclidean cohorts; unit-$L_2$ normalization is preserved on DINOv2 `cifar10` embeddings.
4. **Post-Hoc Evaluation Only:** Ground-truth labels `y_true` enter exclusively inside `adjusted_rand_score` and `normalized_mutual_info_score`.

## 3. Evaluated Algorithms & NACC Membership (`13` Total)
- **NACC Family (`3` methods):**
  - `PRISM_NACC` — Next-Generation NACC v2 (**Rank #1 Overall** in Fixed-K and Unknown-K)
  - `PARES_CLUST` — Next-Generation NACC v1 (`DeGSA-FS` + `SR-K` + 5-objective `NSGA-II` + Stage-B router + `SR-ABGC`)
  - `6_NACC_GA_NO_ENSEMBLE` — Original NACC v1 Baseline (`DIVI` dispersion gates + single-objective GA + `MiniBatchKMeans`)
- **External Competition Methods (`5` methods):** `TWMVC_BG`, `WGAE_CE`, `UNTANGLED`, `GAUFS`, `FS_MWK_PP`
- **Classical Baselines (`5` methods):** `WARD`, `SPECTRAL_RBF`, `KMEANS_PP`, `GMM_DIAG`, `HDBSCAN` (`unknown_k` only)

## 4. Execution & Statistical Testing
- **Concurrency & Thread Pinning:** Single-threaded BLAS (`OMP/OPENBLAS/MKL/VECLIB/NUMEXPR=1`, `torch.set_num_threads(1)`), `6` parallel workers for $N < 50\text{k}$ (`3` seeds: `42, 43, 44`), and `1` sequential worker for $N \ge 50\text{k}$ (`2` seeds: `42, 43`).
- **Completion:** `4,425 / 4,602` runs completed with `status == OK` (`177` explicit `NOT_SUPPORTED_FIXED_K` for `HDBSCAN`; `0` failures, `0` skipped datasets).
- **Statistical Comparison:** Friedman omnibus test + pairwise Wilcoxon signed-rank tests with Holm-Bonferroni correction in [external_60ds_comparison.md](../results/external_60ds/external_60ds_comparison.md).
- **Detailed Guide:** See [All_Algorithms_Detailed_Guide.pdf](../reports/All_Algorithms_Detailed_Guide.pdf) (`7` pages) and [ari_comparison_chart.png](../reports/figures/ari_comparison_chart.png).
