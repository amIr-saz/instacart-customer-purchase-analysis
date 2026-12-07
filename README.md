# Instacart Customer Purchase Analysis

Linear Algebra practical project — **Discovering customer purchase patterns and identifying
sales opportunities using PCA and SVD**.

The full pipeline is implemented with **NumPy / Pandas / Matplotlib only**. All core PCA math
(centering, covariance matrix, eigendecomposition with `np.linalg.eigh`, sorting eigenvectors,
component selection, dimensionality reduction) is implemented manually — no ready-made PCA,
no recommender library, no machine-learning framework.

> **Data note:** the repository ships with the *instructor-provided synthetic practice dataset*
> (`DEMO_SYNTHETIC_*` matrices). Results are therefore **not** real Instacart findings and must
> not be presented as real transaction analysis. The real Kaggle CSVs can be dropped in later
> with the same pipeline.

## Dataset (in `data/`)

| File | Content |
| --- | --- |
| `DEMO_SYNTHETIC_X_prior.csv` | Training purchase matrix: 1,000 customers × 200 products (`user_id`, `product_001` … `product_200`) |
| `DEMO_SYNTHETIC_Y_next_order.csv` | Next-order matrix for evaluation (same columns) |
| `DEMO_SYNTHETIC_products.csv` | `product_id`, `product_name`, `department_id` |
| `instacart_departments_real.csv` | Real Instacart department list (21 departments) |
| `instacart_aisles_real.csv` | Real Instacart aisle list (134 aisles) — metadata only, **not used** by the pipeline (the synthetic products file has no `aisle_id`) |

Column `product_001` … `product_200` corresponds to `product_id` 1 … 200.

## How to run

```bash
pip install -r requirements.txt
python main.py            # data is expected in ./data
python main.py --data-dir /path/to/csv_folder   # alternative location
```

Everything runs in order in the terminal (GUI/web is not required by the assignment).
Random seed is fixed (`RANDOM_STATE = 42`), so every run reproduces identical results.

## Pipeline (the 8 assignment steps)

| Step | What the code does | Key output |
| --- | --- | --- |
| 1. Data preparation | Read & validate the CSVs, check columns/rows/binary values | `data_preparation_summary.csv` |
| 2. Customer–product matrix | `X: 1000 × 200` binary matrix; zero %, top products, avg variety | `matrix_summary.csv`, `product_purchase_summary.csv` |
| 3. Covariance & correlation | `Xc = X - mean`, `C = (Xc.T @ Xc) / 999`, correlation matrix, verified against `np.cov` | `covariance_matrix.csv`, `correlation_matrix.csv`, `top_5_positive_correlations.csv`, `covariance_manual_vs_numpy_check.csv` |
| 4. PCA (manual) | `np.linalg.eigh(C)`, sort eigenvalues, explained/cumulative variance, k for ≥90%, project with k = 5/10/20, 2-D scatter | `pca_eigenvalues_and_explained_variance.csv`, `pca_loadings_W_k*.csv`, `pca_scores_k*.csv`, `top_pca_product_loadings.csv`, `pca_cumulative_variance.png`, `pca_customers_2d.png` |
| 5. SVD & low-rank approximation | `np.linalg.svd(X)`, `X_hat = Uk @ Sk @ Vtk` for k = 5/10/20/40, relative Frobenius error, SVD↔PCA eigenvalue link `s²/(n−1)` on **centered** data | `svd_reconstruction_errors.csv`, `svd_reconstructed_matrix_k20.csv`, `pca_svd_eigenvalue_comparison.csv` |
| 6. Recommender | Rank unpurchased products by `X_hat` scores (purchased items masked to `−inf`), top-5 per customer, 10 sample customers × k = 10/20/40 | `10_sample_customers_svd_recommendations_all_k.csv` |
| 7. Sales opportunities | Department matrix `B`, 20 nearest neighbors in PCA space (Euclidean distance, self excluded), potential customers (non-buyer with ≥70% similar-buyer neighbors), top-3 departments per k | `sales_opportunity_department_statistics_all_pca_k.csv`, `sales_opportunity_top3_sensitivity.csv`, `potential_customer_examples.csv`, `sales_opportunity_potential_customers.png` |
| 8. Evaluation | Precision@5 vs next order (fixed denominator 5), popularity baseline comparison, next-order purchase rate of potential vs other non-buyers, sensitivity to PCA k | `recommendation_precision_comparison.csv` |

## Outputs

- `outputs/results/` — the assignment tables (covariance/correlation, PCA eigenvalues & loadings &
  scores, SVD reconstruction errors and the k=20 approximation, the 10-sample-customer
  recommendation lists, recommendation precision, department opportunity statistics)
- `outputs/figures/` — the three required charts (cumulative variance, PCA 2-D projection,
  sales opportunities)
- `data/processed/` — `customer_product_matrix_X.csv`
- the console prints the matrix dimensions of every step as it runs

## Headline results (instructor synthetic data)

- X is 77.42% zeros; average 45.2 distinct products per customer.
- Manual covariance matches `np.cov` to 2.8e-17; SVD↔PCA eigenvalue link matches to 2.6e-15.
- 149 components are needed for ≥90% variance (synthetic data has no strong latent structure —
  variance is spread almost evenly).
- Precision@5: SVD k=5 → **0.106**, k=10 → 0.100, k=20 → 0.094, k=40 → 0.086 vs
  popularity baseline → 0.083. SVD beats the baseline at every k; the smallest k wins here,
  so lower reconstruction error did **not** mean better recommendations.
- Top-3 opportunity departments: `produce`, `dairy eggs`, `snacks` (stable across k = 5/10/20).

## Method notes

- The customer-product matrix is binary: repeated purchases stay 1.
- Covariance uses the sample denominator `n − 1 = 999`.
- Recommendation scores are reconstructed matrix values, **not** calibrated purchase probabilities.
- Precision@5 uses a fixed denominator of 5 for every customer, as specified in the assignment.
- Next-order data (`Y`) is never used for product selection, PCA/SVD computation or recommendation
  generation — only for evaluation.
- Department opportunity is a heuristic (20 PCA-space neighbors, 70% threshold); identifying a
  potential customer does not guarantee a future purchase.
