#!/usr/bin/env python3
"""Instacart customer purchase analysis using NumPy, Pandas and Matplotlib.

Uses the original Instacart CSV files in data/raw/ only.
No sklearn, ready-made PCA, or recommender-system package is used.
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RANDOM_STATE = 42
N_CUSTOMERS = 1000
N_PRODUCTS = 200
TOP_K_VALUES = (5, 10, 20, 40)
PCA_K_VALUES = (5, 10, 20)
N_NEIGHBORS = 20
POTENTIAL_THRESHOLD = 0.70
N_RECOMMENDATIONS = 5

# ---------------------------------------------------------------------------
# General utilities 
# ---------------------------------------------------------------------------

def make_output_dirs(root: Path) -> tuple[Path, Path, Path]: #  otput directories رو میخونه  و اگه وجود نداشتن ایجادشون میکنه
    results = root / "outputs" / "results"
    figures = root / "outputs" / "figures"
    processed = root / "data" / "processed"
    for folder in (results, figures, processed):
        folder.mkdir(parents=True, exist_ok=True)
    return results, figures, processed

def require_columns(frame: pd.DataFrame, columns: list[str], filename: str) -> None: # ستون های ضروری رو چک میکنه یهو فایل اشتباهی رو نخونه 
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{filename}: missing required columns: {missing}")

def save_csv(frame: pd.DataFrame, path: Path, index: bool = False) -> None:  # ذخیره دیتافریم در اکسل و ایجاد مسیر در صورت عدم وجود
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index)

def print_section(title: str) -> None: # چاپ عنوان بخش با خط جداکننده
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

def product_metadata_table( # جدول اطلاعات تکمیلی محصولات  اتصال اتطالاعات محصول و دپارتمان
    product_ids: np.ndarray,
    products: pd.DataFrame,
    departments: pd.DataFrame,
) -> pd.DataFrame:
    """Return product metadata in exactly the same order as matrix columns."""
    require_columns(products, ["product_id", "product_name", "department_id"], "products.csv")
    require_columns(departments, ["department_id", "department"], "departments.csv")
    products_for_merge = products.drop(columns=["department"], errors="ignore") #احتمالا  ‌بعدا با دیتا فریم دیگری ترکیب میکنیم 
    meta = products_for_merge.merge(departments[["department_id", "department"]], on="department_id", how="left") # ,و تمام ردیف های سمت چپ حفظ میشوند  on ‌یعنی برا اساس این ستون مشترک بهم وصل کن 
    meta = meta.drop_duplicates("product_id").set_index("product_id")# ردیف هایی که ایدی محصول تکراری دارن حذف کن  و این ستون رو به عنوان شاخص ردیف ها انتخاب کن
    rows = []
    for product_id in product_ids:
        if int(product_id) in meta.index:
            row = meta.loc[int(product_id)]
            rows.append({
                "product_id": int(product_id),
                "product_name": str(row["product_name"]),
                "department_id": int(row["department_id"]),
                "department": str(row["department"]) if pd.notna(row["department"]) else "Unknown",
            })
        else:
            rows.append({
                "product_id": int(product_id),
                "product_name": f"Unknown product {product_id}",
                "department_id": -1,
                "department": "Unknown",
            })
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Data loading: original Instacart data
# ---------------------------------------------------------------------------

def read_selected_order_lines( # ‌انتخاب خط های سفارش و خواندن انها    (مشتریان منتخب)
    csv_path: Path,
    selected_order_ids: set[int],
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    """Read only order lines belonging to selected orders (memory-conscious)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Required file not found: {csv_path}")
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        csv_path,
        usecols=["order_id", "product_id"],
        dtype={"order_id": "int32", "product_id": "int32"},
        chunksize=chunksize,
    ):
        selected = chunk[chunk["order_id"].isin(selected_order_ids)]
        if not selected.empty:
            pieces.append(selected)

    if not pieces:
        return pd.DataFrame(columns=["order_id", "product_id"])
    return pd.concat(pieces, ignore_index=True)

def load_real_instacart(data_dir: Path, results_dir: Path, processed_dir: Path):  # تابع مهم که میاد انتخاب مشتری و محصول انجام میده از دیتاست واقعی و  x , y میسازه 
    """Select 1000 eligible users and 200 prior-only frequent products."""
    required_files = [
        "orders.csv",
        "order_products__prior.csv",
        "order_products__train.csv",
        "products.csv",
        "departments.csv",
        "aisles.csv",
    ]
    missing = [name for name in required_files if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing original Instacart files in " + str(data_dir) + ": " + ", ".join(missing)
        )
    print("Reading orders.csv ...")
    orders = pd.read_csv(
        data_dir / "orders.csv",
        usecols=["order_id", "user_id", "eval_set"],
        dtype={"order_id": "int32", "user_id": "int32", "eval_set": "category"},
)
    prior_users = set(orders.loc[orders["eval_set"] == "prior", "user_id"].unique())
    train_orders = orders.loc[orders["eval_set"] == "train", ["order_id", "user_id"]].copy()
    train_users = set(train_orders["user_id"].unique())
    eligible_users = np.array(sorted(prior_users.intersection(train_users)), dtype=np.int32)
    if len(eligible_users)  <  N_CUSTOMERS:
        raise ValueError(
            f"Only {len(eligible_users)} users have both prior and train orders; "
            f"at least {N_CUSTOMERS} are required."
        )
    rng = np.random.RandomState(RANDOM_STATE)
    selected_users = rng.choice(eligible_users, size=N_CUSTOMERS, replace=False)
    selected_user_set = set(map(int, selected_users))
    selected_train_orders = train_orders[train_orders["user_id"].isin(selected_user_set)].copy()
    user_to_row = {int(user_id): row for row, user_id in enumerate(selected_users)}
    
    selected_prior_order_rows = orders[
        (orders["eval_set"] == "prior") & (orders["user_id"].isin(selected_user_set))
    ][["order_id", "user_id"]].copy()
    prior_order_ids = set(map(int, selected_prior_order_rows["order_id"].unique()))
    train_order_ids = set(map(int, selected_train_orders["order_id"].unique()))

    print(f"Eligible customers: {len(eligible_users):,}")
    print(f"Selected customers: {len(selected_users):,}")
    print("Reading selected prior order lines in chunks ...")
    prior_lines = read_selected_order_lines(data_dir / "order_products__prior.csv", prior_order_ids)
    if prior_lines.empty:
        raise ValueError("No prior purchase lines found for the selected customers.")
    
    order_to_user = selected_prior_order_rows.set_index("order_id")["user_id"].to_dict()
    prior_lines["user_id"] = prior_lines["order_id"].map(order_to_user).astype("int32")

    # Product selection is based only on prior purchases of the selected users.
    product_frequency = (
        prior_lines.groupby("product_id").size().rename("purchase_line_count").reset_index()
    )
    product_frequency = product_frequency.sort_values(
        ["purchase_line_count", "product_id"], ascending=[False, True]
    )
    selected_product_ids = product_frequency.head(N_PRODUCTS)["product_id"].to_numpy(dtype=np.int32)
    if len(selected_product_ids) != N_PRODUCTS:
        raise ValueError(f"Only {len(selected_product_ids)} distinct products found; {N_PRODUCTS} required.")
    
    product_to_col = {int(product_id): col for col, product_id in enumerate(selected_product_ids)}
    X = np.zeros((N_CUSTOMERS, N_PRODUCTS), dtype=np.float64)
    prior_selected = prior_lines[prior_lines["product_id"].isin(product_to_col)].copy()
    row_indices = prior_selected["user_id"].map(user_to_row).to_numpy(dtype=np.int64)
    col_indices = prior_selected["product_id"].map(product_to_col).to_numpy(dtype=np.int64)
    X[row_indices, col_indices] = 1.0
    
    print("Reading selected train order lines for evaluation only ...")
    train_lines = read_selected_order_lines(data_dir / "order_products__train.csv", train_order_ids)
    train_order_to_user = selected_train_orders.set_index("order_id")["user_id"].to_dict()
    if not train_lines.empty:
        train_lines["user_id"] = train_lines["order_id"].map(train_order_to_user).astype("int32")
        train_lines = train_lines[train_lines["product_id"].isin(product_to_col)].copy()
    
    Y = np.zeros((N_CUSTOMERS, N_PRODUCTS), dtype=np.float64)
    if not train_lines.empty:
        y_rows = train_lines["user_id"].map(user_to_row).to_numpy(dtype=np.int64)
        y_cols = train_lines["product_id"].map(product_to_col).to_numpy(dtype=np.int64)
        Y[y_rows, y_cols] = 1.0
    
    products = pd.read_csv(data_dir / "products.csv")
    departments = pd.read_csv(data_dir / "departments.csv")
    product_meta = product_metadata_table(selected_product_ids, products, departments)
    
    save_csv(product_frequency.head(N_PRODUCTS), results_dir / "selected_top_200_products_by_prior_frequency.csv")
    save_csv(pd.DataFrame({"user_id": selected_users}), results_dir / "selected_customers.csv")
    save_csv(pd.DataFrame(X, columns=[str(x) for x in selected_product_ids]), processed_dir / "X_prior_matrix.csv")
    save_csv(pd.DataFrame(Y, columns=[str(x) for x in selected_product_ids]), processed_dir / "Y_next_order_matrix.csv")
    
    prep_summary = pd.DataFrame([
        {"item": "eligible_customers", "value": len(eligible_users)},
        {"item": "selected_customers", "value": len(selected_users)},
        {"item": "selected_prior_order_count", "value": len(prior_order_ids)},
        {"item": "selected_prior_purchase_lines", "value": len(prior_lines)},
        {"item": "selected_distinct_products", "value": len(selected_product_ids)},
        {"item": "selected_train_order_count", "value": len(train_order_ids)},
        {"item": "selected_next_order_lines_in_top_200", "value": len(train_lines)},
        {"item": "customers_with_at_least_one_next_order_item_in_top_200", "value": int((Y.sum(axis=1) > 0).sum())},
    ])
    save_csv(prep_summary, results_dir / "data_preparation_summary.csv")
    return X, Y, selected_users, selected_product_ids, product_meta, "real"

# ---------------------------------------------------------------------------
# Analysis: matrix, covariance, correlation and PCA
# ---------------------------------------------------------------------------
def analyze_matrix(X: np.ndarray, product_meta: pd.DataFrame, results_dir: Path):
    n_customers, n_products = X.shape
    zero_percentage = float((X == 0).mean() * 100)
    product_counts = X.sum(axis=0).astype(int)
    customer_counts = X.sum(axis=1)
    
    product_summary = product_meta.copy()
    product_summary["customer_count"] = product_counts
    product_summary = product_summary.sort_values("customer_count", ascending=False)
    save_csv(product_summary, results_dir / "product_purchase_summary.csv")
    
    matrix_summary = pd.DataFrame([
        {"metric": "customers", "value": n_customers},
        {"metric": "products", "value": n_products},
        {"metric": "matrix_zero_percentage", "value": zero_percentage},
        {"metric": "average_distinct_products_per_customer", "value": float(customer_counts.mean())},
        {"metric": "minimum_distinct_products_per_customer", "value": int(customer_counts.min())},
        {"metric": "maximum_distinct_products_per_customer", "value": int(customer_counts.max())},
    ])
    save_csv(matrix_summary, results_dir / "matrix_summary.csv")

    print_section("CUSTOMER-PRODUCT MATRIX")
    print(f"X shape: {X.shape}")
    print(f"Zero cells: {zero_percentage:.2f}%")
    print(f"Average distinct products per customer: {customer_counts.mean():.2f}")
    print("Top 5 products by number of customers:")
    print(product_summary.head(5)[["product_id", "product_name", "customer_count", "department"]].to_string(index=False))

def covariance_and_correlation(X: np.ndarray, product_meta: pd.DataFrame, results_dir: Path):
    X_mean = X.mean(axis=0)
    Xc = X - X_mean
    C = (Xc.T @ Xc) / (X.shape[0] - 1)
    save_csv(pd.DataFrame(Xc, columns=product_meta["product_name"].astype(str)), results_dir / "centered_customer_product_matrix_Xc.csv")

    std = np.sqrt(np.maximum(np.diag(C), 0.0))
    denominator = np.outer(std, std)
    corr = np.full(C.shape, np.nan, dtype=np.float64)
    np.divide(C, denominator, out=corr, where=denominator > 0)

    product_names = product_meta["product_name"].astype(str).to_numpy()
    product_ids = product_meta["product_id"].to_numpy()
    save_csv(pd.DataFrame(C, index=product_names, columns=product_names), results_dir / "covariance_matrix.csv", index=True)
    save_csv(pd.DataFrame(corr, index=product_names, columns=product_names), results_dir / "correlation_matrix.csv", index=True)

    upper_i, upper_j = np.triu_indices_from(corr, k=1)
    values = corr[upper_i, upper_j]
    valid = np.isfinite(values) & (values > 0)
    valid_positions = np.flatnonzero(valid)
    if len(valid_positions):
        ordered = valid_positions[np.argsort(values[valid_positions])[::-1]][:5]
        pair_rows = []
        for pos in ordered:
            i, j = int(upper_i[pos]), int(upper_j[pos])
            pair_rows.append({
                "product_1_id": int(product_ids[i]),
                "product_1": product_names[i],
                "department_1": product_meta.iloc[i]["department"],
                "product_2_id": int(product_ids[j]),
                "product_2": product_names[j],
                "department_2": product_meta.iloc[j]["department"],
                "correlation": float(corr[i, j]),
                "covariance": float(C[i, j]),
            })
        pairs = pd.DataFrame(pair_rows)
    else:
        pairs = pd.DataFrame(columns=["product_1", "product_2", "correlation", "covariance"])
    save_csv(pairs, results_dir / "top_5_positive_correlations.csv")

    return Xc, C, corr, pairs

def run_pca(Xc: np.ndarray, product_meta: pd.DataFrame, results_dir: Path, figures_dir: Path):
    C = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    eigenvalues = np.maximum(eigenvalues, 0.0)

    total_variance = eigenvalues.sum()
    if total_variance <= 0:
        raise ValueError("Total covariance variance is zero; PCA cannot be interpreted.")
    explained_ratio = eigenvalues / total_variance
    cumulative = np.cumsum(explained_ratio)
    k_90 = int(np.searchsorted(cumulative, 0.90) + 1)

    eigen_table = pd.DataFrame({
        "component": np.arange(1, len(eigenvalues) + 1),
        "eigenvalue": eigenvalues,
        "explained_variance_ratio": explained_ratio,
        "cumulative_explained_variance": cumulative,
    })
    save_csv(eigen_table, results_dir / "pca_eigenvalues_and_explained_variance.csv")

    # Plot cumulative explained variance.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, marker=".", linewidth=1.5)
    ax.axhline(0.90, linestyle="--", label="90% threshold")
    ax.axvline(k_90, linestyle="--", label=f"k={k_90}")
    ax.set(title="PCA Cumulative Explained Variance", xlabel="Number of components", ylabel="Cumulative explained variance")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "pca_cumulative_variance.png", dpi=160)
    plt.close(fig)
    
    scores_by_k = {}
    for requested_k in PCA_K_VALUES:
        k = min(requested_k, Xc.shape[1])
        Wk = eigenvectors[:, :k]
        T = Xc @ Wk
        scores_by_k[requested_k] = T
        save_csv(pd.DataFrame(Wk, columns=[f"PC{i+1}" for i in range(k)]), results_dir / f"pca_loadings_W_k{requested_k}.csv")
        save_csv(pd.DataFrame(T, columns=[f"PC{i+1}" for i in range(k)]), results_dir / f"pca_scores_k{requested_k}.csv")

    # 2D projection using first two principal components.
    T2 = Xc @ eigenvectors[:, :2]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(T2[:, 0], T2[:, 1], s=14, alpha=0.6)
    ax.set(title="Customers in the First Two Principal Components", xlabel="PC1", ylabel="PC2")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "pca_customers_2d.png", dpi=160)
    plt.close(fig)

    # Products with largest absolute loadings on PC1 and PC2.
    loading_rows = []
    for component_index in range(2):
        vector = eigenvectors[:, component_index]
        top = np.argsort(np.abs(vector))[::-1][:10]
        for rank, product_index in enumerate(top, start=1):
            loading_rows.append({
                "component": f"PC{component_index + 1}",
                "rank": rank,
                "product_id": int(product_meta.iloc[product_index]["product_id"]),
                "product_name": product_meta.iloc[product_index]["product_name"],
                "department": product_meta.iloc[product_index]["department"],
                "loading": float(vector[product_index]),
                "absolute_loading": float(abs(vector[product_index])),
            })

    save_csv(pd.DataFrame(loading_rows), results_dir / "top_pca_product_loadings.csv")
    print_section("PCA")
    print(f"Covariance matrix shape: {C.shape}")
    print(f"Components required for at least 90% variance: {k_90}")
    print(f"Explained variance by first 2 components: {cumulative[1] * 100:.2f}%")
    print(eigen_table.head(10).to_string(index=False))
    return eigenvalues, eigenvectors, explained_ratio, cumulative, k_90, scores_by_k
# ---------------------------------------------------------------------------
# SVD, reconstruction, recommender and baseline
# ---------------------------------------------------------------------------
def recommend_from_scores(scores: np.ndarray, purchased_row: np.ndarray, top_n: int = 5) -> np.ndarray:
    adjusted = scores.copy()
    adjusted[purchased_row.astype(bool)] = -np.inf
    available = np.flatnonzero(~purchased_row.astype(bool))
    if len(available) == 0:
        return np.array([], dtype=int)
    ranked = available[np.argsort(adjusted[available])[::-1]]
    return ranked[:top_n]

def evaluate_recommendations(
    X: np.ndarray,
    Y: np.ndarray,
    score_matrix: np.ndarray | None,
    popularity_order: np.ndarray | None,
    product_ids: np.ndarray,
    users: np.ndarray,
    product_meta: pd.DataFrame,
    k_label: int | str,
    results_dir: Path,
) -> tuple[float, pd.DataFrame]:
    hit_precisions = []
    rows = []
    n_with_next_selected_item = int((Y.sum(axis=1) > 0).sum())

    for i in range(X.shape[0]):
        if score_matrix is not None:
            recommended_indices = recommend_from_scores(score_matrix[i], X[i], N_RECOMMENDATIONS)
        else:
            candidate_mask = X[i] == 0
            candidates = popularity_order[candidate_mask[popularity_order]]
            recommended_indices = candidates[:N_RECOMMENDATIONS]

        hits = int(Y[i, recommended_indices].sum()) if len(recommended_indices) else 0
        precision = hits / N_RECOMMENDATIONS  # Keep denominator 5, as specified in the assignment.
        hit_precisions.append(precision)

        row = {
            "user_id": users[i],
            "model": str(k_label),
            "recommended_count": len(recommended_indices),
            "hits_in_next_order": hits,
            "precision_at_5": precision,
        }
        for rank in range(N_RECOMMENDATIONS):
            if rank < len(recommended_indices):
                col = int(recommended_indices[rank])
                meta = product_meta.iloc[col]
                row[f"recommendation_{rank+1}_product_id"] = int(product_ids[col])
                row[f"recommendation_{rank+1}_product_name"] = meta["product_name"]
                row[f"recommendation_{rank+1}_score"] = (
                    float(score_matrix[i, col]) if score_matrix is not None else float(X[:, col].sum())
                )
            else:
                row[f"recommendation_{rank+1}_product_id"] = np.nan
                row[f"recommendation_{rank+1}_product_name"] = ""
                row[f"recommendation_{rank+1}_score"] = np.nan
        rows.append(row)

    detail = pd.DataFrame(rows)
    mean_precision = float(np.mean(hit_precisions)) if hit_precisions else 0.0
    save_csv(detail, results_dir / f"recommendations_{str(k_label).replace(' ', '_')}.csv")
    return mean_precision, detail

def run_svd_and_recommender(
    X: np.ndarray,
    Xc: np.ndarray,
    Y: np.ndarray,
    users: np.ndarray,
    product_ids: np.ndarray,
    product_meta: pd.DataFrame,
    results_dir: Path,
    figures_dir: Path,
):
    print_section("SVD ON ORIGINAL BINARY MATRIX X")
    U, singular_values, Vt = np.linalg.svd(X, full_matrices=False)
    print(f"U shape: {U.shape}; singular values shape: {singular_values.shape}; Vt shape: {Vt.shape}")

    reconstruction_rows = []
    recommendation_rows = []
    svd_scores_by_k = {}

    for requested_k in TOP_K_VALUES:
        k = min(requested_k, len(singular_values))
        Uk = U[:, :k]
        Sk = np.diag(singular_values[:k])
        Vtk = Vt[:k, :]
        X_hat = Uk @ Sk @ Vtk
        relative_error = float(np.linalg.norm(X - X_hat, ord="fro") / np.linalg.norm(X, ord="fro"))
        reconstruction_rows.append({"k": k, "relative_frobenius_error": relative_error})
        svd_scores_by_k[requested_k] = X_hat
        if requested_k == 20:
            save_csv(pd.DataFrame(X_hat, columns=[str(x) for x in product_ids]), results_dir / "svd_reconstructed_matrix_k20.csv")
    
        precision, _ = evaluate_recommendations(
            X, Y, X_hat, None, product_ids, users, product_meta,
            f"svd_k{requested_k}", results_dir,
        )
        recommendation_rows.append({"method": f"SVD k={requested_k}", "k": requested_k, "precision_at_5": precision})

    reconstruction_table = pd.DataFrame(reconstruction_rows)
    save_csv(reconstruction_table, results_dir / "svd_reconstruction_errors.csv")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(reconstruction_table["k"], reconstruction_table["relative_frobenius_error"], marker="o")
    ax.set(title="SVD Relative Reconstruction Error", xlabel="Number of singular components (k)", ylabel="Relative Frobenius error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "svd_reconstruction_error.png", dpi=160)
    plt.close(fig)
    
    # Popularity baseline: most frequent products in X, excluding prior purchases per customer.
    popularity_order = np.argsort(X.sum(axis=0))[::-1]
    baseline_precision, baseline_detail = evaluate_recommendations(
        X, Y, None, popularity_order, product_ids, users, product_meta,
        "popularity_baseline", results_dir,
    )
    recommendation_rows.append({"method": "Popularity baseline", "k": np.nan, "precision_at_5": baseline_precision})
    recommendation_table = pd.DataFrame(recommendation_rows)
    save_csv(recommendation_table, results_dir / "recommendation_precision_comparison.csv")
    
    # SVD-PCA connection: SVD on centered data and compare sigma^2/(n-1) to PCA eigenvalues.
    Uc, sc, Vtc = np.linalg.svd(Xc, full_matrices=False)
    centered_svd_eigenvalues = (sc ** 2) / (X.shape[0] - 1)
    # Xc.T @ Xc/(n-1) has the same eigenvalues; eigh is recomputed for explicit comparison.
    C = (Xc.T @ Xc) / (X.shape[0] - 1)
    eig_check = np.linalg.eigh(C)[0][::-1]
    comparison = pd.DataFrame({
        "component": np.arange(1, len(sc) + 1),
        "eigenvalue_from_covariance": eig_check,
        "singular_value_squared_over_n_minus_1": centered_svd_eigenvalues,
        "absolute_difference": np.abs(eig_check - centered_svd_eigenvalues),
    })
    save_csv(comparison, results_dir / "pca_svd_eigenvalue_comparison.csv")
    
    # Ten reproducible example customers, using the k=20 SVD recommendations.
    sample_size = min(10, X.shape[0])
    sample_indices = np.random.RandomState(RANDOM_STATE).choice(X.shape[0], size=sample_size, replace=False)
    sample_rows = []
    X_hat_20 = svd_scores_by_k[20]
    for i in sample_indices:
        indices = recommend_from_scores(X_hat_20[i], X[i], N_RECOMMENDATIONS)
        for rank, col in enumerate(indices, start=1):
            sample_rows.append({
                "user_id": users[i],
                "rank": rank,
                "product_id": int(product_ids[col]),
                "product_name": product_meta.iloc[col]["product_name"],
                "department": product_meta.iloc[col]["department"],
                "svd_score": float(X_hat_20[i, col]),
                "in_next_order": int(Y[i, col]),
            })
    save_csv(pd.DataFrame(sample_rows), results_dir / "10_sample_customers_svd_recommendations_k20.csv")
    
    print("SVD reconstruction errors:")
    print(reconstruction_table.to_string(index=False))
    print("Recommendation Precision@5 comparison:")
    print(recommendation_table.to_string(index=False))
    print(f"Customers with >=1 selected product in next order: {(Y.sum(axis=1) > 0).sum()} / {len(Y)}")

    return svd_scores_by_k, reconstruction_table, recommendation_table, comparison
    
# ---------------------------------------------------------------------------
# Customer similarity and department-level sales opportunities
# ---------------------------------------------------------------------------
    
def build_department_matrix(
    X: np.ndarray,
    Y: np.ndarray,
    product_meta: pd.DataFrame,
):
    department_names = sorted(product_meta["department"].fillna("Unknown").astype(str).unique())
    dept_to_col = {name: j for j, name in enumerate(department_names)}
    product_department_indices = np.array([
        dept_to_col[str(name) if pd.notna(name) else "Unknown"]
        for name in product_meta["department"]
    ], dtype=int)

    B = np.zeros((X.shape[0], len(department_names)), dtype=np.int8)
    B_next = np.zeros((Y.shape[0], len(department_names)), dtype=np.int8)
    for dept_index in range(len(department_names)):
        product_cols = np.flatnonzero(product_department_indices == dept_index)
        if len(product_cols):
            B[:, dept_index] = (X[:, product_cols].sum(axis=1) > 0).astype(np.int8)
            B_next[:, dept_index] = (Y[:, product_cols].sum(axis=1) > 0).astype(np.int8)
    return B, B_next, department_names

def find_nearest_neighbors(T: np.ndarray, n_neighbors: int = N_NEIGHBORS) -> np.ndarray:
    n = T.shape[0]
    neighbors = np.empty((n, min(n_neighbors, max(n - 1, 0))), dtype=int)
    for i in range(n):
        distances = np.linalg.norm(T - T[i], axis=1)
        distances[i] = np.inf  # Exclude the customer itself.
        neighbors[i] = np.argsort(distances)[:neighbors.shape[1]]
    return neighbors

def sales_opportunity_analysis(
    pca_scores: dict[int, np.ndarray],
    X: np.ndarray,  
    Y: np.ndarray,
    users: np.ndarray,
    product_meta: pd.DataFrame,
    results_dir: Path,
    figures_dir: Path,
):
    B, B_next, department_names = build_department_matrix(X, Y, product_meta)
    all_stats = []
    sensitivity_rows = []
    potential_masks = {}

    for requested_k in PCA_K_VALUES:
        T = pca_scores[requested_k]
        neighbors = find_nearest_neighbors(T, N_NEIGHBORS)
        neighbor_user_table = pd.DataFrame(neighbors, columns=[f"neighbor_{j+1}_row_index" for j in range(neighbors.shape[1])])
        neighbor_user_table.insert(0, "customer_row_index", np.arange(len(users)))
        neighbor_user_table.insert(1, "user_id", users)
        for j in range(neighbors.shape[1]):
            neighbor_user_table[f"neighbor_{j+1}_user_id"] = users[neighbors[:, j]]
        save_csv(neighbor_user_table, results_dir / f"nearest_neighbors_pca_k{requested_k}.csv")

        potential = np.zeros_like(B, dtype=bool)
        for customer_index in range(X.shape[0]):
            neighbor_indices = neighbors[customer_index]
            if len(neighbor_indices) == 0:
                continue
            neighbor_purchase_rate = B[neighbor_indices].mean(axis=0)
            potential[customer_index] = (B[customer_index] == 0) & (neighbor_purchase_rate >= POTENTIAL_THRESHOLD)
        potential_masks[requested_k] = potential

        stats_for_k = []
        for dept_index, department in enumerate(department_names):
            buyers = int(B[:, dept_index].sum())
            nonbuyers = int(X.shape[0] - buyers)
            potential_count = int(potential[:, dept_index].sum())
            ratio = potential_count / nonbuyers if nonbuyers else np.nan

            potential_indices = np.flatnonzero(potential[:, dept_index])
            other_nonbuyer_indices = np.flatnonzero((B[:, dept_index] == 0) & (~potential[:, dept_index]))
            potential_next_rate = (
                float(B_next[potential_indices, dept_index].mean()) if len(potential_indices) else np.nan
            )
            other_next_rate = (
                float(B_next[other_nonbuyer_indices, dept_index].mean()) if len(other_nonbuyer_indices) else np.nan
            )

            row = {
                "pca_k": requested_k,
                "department": department,
                "current_buyers": buyers,
                "current_nonbuyers": nonbuyers,
                "potential_customers": potential_count,
                "potential_to_nonbuyer_ratio": ratio,
                "next_order_purchase_rate_potential": potential_next_rate,
                "next_order_purchase_rate_other_nonbuyers": other_next_rate,
                "potential_customers_with_next_order_purchase": int(B_next[potential_indices, dept_index].sum()) if len(potential_indices) else 0,
            }
            stats_for_k.append(row)
            all_stats.append(row)

        top3 = sorted(stats_for_k, key=lambda x: x["potential_customers"], reverse=True)[:3]
        for rank, row in enumerate(top3, start=1):
            sensitivity_rows.append({"pca_k": requested_k, "rank": rank, "department": row["department"], "potential_customers": row["potential_customers"]})

        # Export examples of potential customers for each department.
        example_rows = []
        for dept_index, department in enumerate(department_names):
            for customer_index in np.flatnonzero(potential[:, dept_index])[:10]:
                example_rows.append({"pca_k": requested_k, "user_id": users[customer_index], "department": department})
        save_csv(pd.DataFrame(example_rows), results_dir / f"potential_customer_examples_pca_k{requested_k}.csv")
    stats = pd.DataFrame(all_stats)
    save_csv(stats, results_dir / "sales_opportunity_department_statistics_all_pca_k.csv")
    save_csv(pd.DataFrame(sensitivity_rows), results_dir / "sales_opportunity_top3_sensitivity.csv")
    # Main opportunity chart uses 20 PCA components, as one of the requested settings.
    main_stats = stats[stats["pca_k"] == 20].sort_values("potential_customers", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(main_stats["department"], main_stats["potential_customers"])
    ax.set(title="Potential Customers by Department (PCA k=20)", xlabel="Department", ylabel="Potential customers")
    ax.tick_params(axis="x", rotation=55)
    fig.tight_layout()
    fig.savefig(figures_dir / "sales_opportunity_potential_customers.png", dpi=160)
    plt.close(fig)

    print_section("SALES OPPORTUNITIES (PCA k=20)")
    print(main_stats[[
        "department", "current_buyers", "current_nonbuyers", "potential_customers",
        "potential_to_nonbuyer_ratio", "next_order_purchase_rate_potential",
        "next_order_purchase_rate_other_nonbuyers",
    ]].head(10).to_string(index=False))
    return stats, potential_masks
# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------
def run_project(data_dir: Path, project_root: Path) -> None:
    results_dir, figures_dir, processed_dir = make_output_dirs(project_root)
    print_section("DATA LOADING (REAL INSTACART DATA)")
    X, Y, users, product_ids, product_meta, _ = load_real_instacart(
        data_dir, results_dir, processed_dir
    )
    if X.ndim != 2 or X.shape != Y.shape:
        raise ValueError(f"Expected X and Y to be matching 2D matrices; got {X.shape} and {Y.shape}.")
    if not np.isin(X, [0, 1]).all() or not np.isin(Y, [0, 1]).all():
        raise ValueError("X and Y must be binary matrices containing only 0 and 1.")
    if X.shape[1] != len(product_meta):
        raise ValueError("Product metadata order/length does not match matrix columns.")

    analyze_matrix(X, product_meta, results_dir)
    Xc, C, corr, top_pairs = covariance_and_correlation(X, product_meta, results_dir)
    print_section("TOP POSITIVE PRODUCT CORRELATIONS")
    if top_pairs.empty:
        print("No valid positive correlations found (possibly constant columns).")
    else:
        print(top_pairs.to_string(index=False))

    eigenvalues, eigenvectors, explained_ratio, cumulative, k_90, pca_scores = run_pca(
        Xc, product_meta, results_dir, figures_dir
    )

    svd_scores, reconstruction_table, recommendation_table, pca_svd_comparison = run_svd_and_recommender(
        X, Xc, Y, users, product_ids, product_meta, results_dir, figures_dir
    )

    sales_stats, potential_masks = sales_opportunity_analysis(
        pca_scores, X, Y, users, product_meta, results_dir, figures_dir
    )
    # Explicit dimension inventory for the mathematical report.
    dimension_rows = [
        {"matrix": "X", "rows": X.shape[0], "columns": X.shape[1]},
        {"matrix": "Xc", "rows": Xc.shape[0], "columns": Xc.shape[1]},
        {"matrix": "C", "rows": C.shape[0], "columns": C.shape[1]},
        {"matrix": "U (reduced SVD)", "rows": X.shape[0], "columns": min(X.shape)},
        {"matrix": "Sigma (reduced SVD)", "rows": min(X.shape), "columns": min(X.shape)},
        {"matrix": "Vt (reduced SVD)", "rows": min(X.shape), "columns": X.shape[1]},
    ]
    for k in PCA_K_VALUES:
        dimension_rows.extend([
            {"matrix": f"W_{k}", "rows": X.shape[1], "columns": min(k, X.shape[1])},
            {"matrix": f"T_{k}", "rows": X.shape[0], "columns": min(k, X.shape[1])},
        ])
    for k in TOP_K_VALUES:
        kk = min(k, min(X.shape))
        dimension_rows.extend([
            {"matrix": f"U_{k}", "rows": X.shape[0], "columns": kk},
            {"matrix": f"Sigma_{k}", "rows": kk, "columns": kk},
            {"matrix": f"Vt_{k}", "rows": kk, "columns": X.shape[1]},
            {"matrix": f"X_hat_{k}", "rows": X.shape[0], "columns": X.shape[1]},
        ])
    save_csv(pd.DataFrame(dimension_rows), results_dir / "matrix_dimensions.csv")

    # Final machine-readable run summary.
    summary_lines = [
        f"X shape: {X.shape}",
        f"Y shape: {Y.shape}",
        f"PCA components for >=90% explained variance: {k_90}",
        f"Mean next-order selected-product count: {Y.sum(axis=1).mean():.4f}",
        "Recommendation metrics are in outputs/results/recommendation_precision_comparison.csv",
        "Sales opportunity metrics are in outputs/results/sales_opportunity_department_statistics_all_pca_k.csv",
    ]
    (project_root / "outputs" / "run_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print_section("PROJECT COMPLETED")
    print("All tables and figures were saved under outputs/.")
    print(f"Results: {results_dir}")
    print(f"Figures: {figures_dir}")
    print(f"Processed matrices: {processed_dir}")

def main(data_dir: Path | str | None = None,
         project_root: Path | str | None = None) -> None:
    """
    Run the project with the original Instacart dataset.

    In Jupyter, call:
        main(data_dir="/path/to/data/raw",
             project_root="/path/to/project")

    If no paths are supplied, the project folder is the directory containing
    this Python file and the dataset is expected in its data/raw/ subfolder.
    """
    root = Path(project_root).expanduser().resolve() if project_root else Path(__file__).resolve().parent
    input_dir = Path(data_dir).expanduser().resolve() if data_dir else root / "data" / "raw"

    try:
        run_project(input_dir, root)
    except Exception as exc:
        print(f"\\nERROR: {exc}", file=sys.stderr)
        print(
            "Check that the original Instacart CSV files exist in data/raw/ "
            "or pass the correct data_dir.",
            file=sys.stderr,
        )
        raise


if __name__ == "__main__":
    main()
