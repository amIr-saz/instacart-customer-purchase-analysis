# Instacart Customer Purchase Analysis

Linear Algebra practical project using manually implemented PCA, SVD, customer similarity, product recommendations and department-level sales opportunity analysis.

## Requirements

- Python 3.10+
- NumPy
- Pandas
- Matplotlib

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run with the synthetic practice package

Extract `instacart_metadata_and_practice_dataset.zip` into `data/demo/`, then run:

```bash
python main.py --mode demo
```

**Important:** this mode uses synthetic matrices for testing the code. Its results are not real Instacart findings and must not be presented as real transaction analysis.

## Run with the original Instacart data

Download the six CSV files from:

https://www.kaggle.com/competitions/instacart-market-basket-analysis/data

Place them in `data/raw/`:

- `orders.csv`
- `order_products__prior.csv`
- `order_products__train.csv`
- `products.csv`
- `departments.csv`
- `aisles.csv`

Then run:

```bash
python main.py --mode real
```

The script selects 1,000 customers with prior and train orders using seed 42. It selects the 200 most frequent products using only prior purchases from those customers. The train-order products are held out for evaluation.

## Outputs

- `outputs/results/`: CSV matrices, PCA eigenvalue tables, correlations, recommendations, reconstruction errors, customer-neighbor indices, department opportunity tables and evaluation metrics.
- `outputs/figures/`: PCA cumulative variance, PCA 2D projection, SVD reconstruction error and department opportunity plots.
- `data/processed/`: customer-product and next-order matrices.

## Method notes

- The customer-product matrix is binary: repeated purchases remain 1.
- Covariance uses the sample denominator `n - 1`.
- PCA is implemented using `numpy.linalg.eigh` on the covariance matrix.
- SVD is implemented using `numpy.linalg.svd` and truncated low-rank reconstruction.
- Recommendation scores are reconstructed matrix values, not calibrated probabilities.
- Precision@5 uses a fixed denominator of 5 for every customer, as specified in the assignment.
- Department opportunity is a heuristic based on the 20 nearest PCA-space customers and a 70% neighbor-purchase threshold; it does not prove a customer will purchase.

## Git workflow

Work on `develop`, commit each meaningful completed stage, run the full script and inspect outputs before merging `develop` into `main`.