#!/usr/bin/env python3
"""تحلیل الگوهای خرید مشتریان و شناسایی فرصت‌های افزایش فروش با PCA و SVD
پروژه عملی دوم درس جبر خطی — نسخه واحد، مخصوص داده‌های تمرین استاد (۵ فایل CSV داخل پوشه data/)

توجه مهم: ماتریس‌های داده تمرین، ساختگی (DEMO_SYNTHETIC) هستند و نتایج، یافته واقعی اینستاکارت نیست.

فقط از NumPy، Pandas و Matplotlib استفاده شده است؛ محاسبات اصلی PCA
(مرکزکردن، تشکیل کوواریانس، مرتب‌سازی بردارهای ویژه، انتخاب مؤلفه‌ها و کاهش ابعاد)
بدون هیچ تابع آماده‌ی PCA یا سیستم پیشنهادگر آماده، دستی پیاده‌سازی شده است.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # اجرای بدون محیط گرافیکی (ترمینال)
import matplotlib.pyplot as plt

# --- ثابت‌های پروژه (همه انتخاب‌های مهم باید قابل توضیح باشند) ---
RANDOM_STATE = 42          # بذر تصادفی ثابت طبق خواسته استاد تا نتایج هر بار اجرا یکسان باشد
N_NEIGHBORS = 20           # تعداد مشتریان مشابه هر مشتری (گام هفتم)
POTENTIAL_THRESHOLD = 0.70 # آستانه نسبت خریداران بین همسایه‌ها برای «مشتری بالقوه»
N_RECOMMENDATIONS = 5      # تعداد کالای پیشنهادی به هر مشتری (Precision@5)
PCA_K_VALUES = (5, 10, 20) # تعداد مؤلفه‌های اصلی برای کاهش ابعاد و تحلیل حساسیت
SVD_K_VALUES = (5, 10, 20, 40)  # مقادیر k برای تقریب کمرتبه SVD
VARIANCE_TARGET = 0.90     # حداقل واریانس تجمعی مطلوب در PCA
N_SAMPLE_CUSTOMERS = 10    # تعداد مشتری نمونه برای نمایش پیشنهادها


# ---------------------------------------------------------------------------
# ابزارهای عمومی
# ---------------------------------------------------------------------------

def make_output_dirs(project_root: Path) -> tuple[Path, Path, Path]:
    """ساخت پوشه‌های خروجی: نتایج CSV، نمودارها و ماتریس‌های پردازش‌شده."""
    results = project_root / "outputs" / "results"
    figures = project_root / "outputs" / "figures"
    processed = project_root / "data" / "processed"
    for folder in (results, figures, processed):
        folder.mkdir(parents=True, exist_ok=True)
    return results, figures, processed


def require_columns(frame: pd.DataFrame, columns: list[str], filename: str) -> None:
    """کنترل وجود ستون‌های ضروری؛ اگر فایل اشتباهی خوانده شود پیام روشن می‌دهد."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{filename}: missing required columns: {missing}")


def save_csv(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    """ذخیره دیتافریم با ساخت خودکار مسیر پوشه."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index)


def print_section(title: str) -> None:
    """چاپ عنوان بخش با خط جداکننده برای خوانایی خروجی ترمینال."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def product_metadata_table(
    product_ids: np.ndarray,
    products: pd.DataFrame,
    departments: pd.DataFrame,
    aisles: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """جدول اطلاعات تکمیلی محصولات، دقیقاً هم‌تراز با ستون‌های ماتریس X.

    هر سطرِ خروجی متناظر با یک ستون از X است؛ نام کالا و گروه آن برای نمایش
    «نتایج با نام واقعی کالاها» به جدول‌های تحلیل اضافه می‌شود.
    """
    require_columns(products, ["product_id", "product_name", "department_id"], "products.csv")
    require_columns(departments, ["department_id", "department"], "departments.csv")

    products_for_merge = products.drop(columns=["department"], errors="ignore")
    # merge: اتصال نام گروه به هر کالا از طریق کلید مشترک department_id (how=left یعنی همه سطرهای کالا حفظ شود)
    meta = products_for_merge.merge(
        departments[["department_id", "department"]], on="department_id", how="left"
    )
    if aisles is not None and "aisle_id" in meta.columns:
        # در داده واقعی هر کالا زیرگروه (aisle) هم دارد؛ در داده تمرین ساختگی نیست
        meta = meta.merge(aisles[["aisle_id", "aisle"]], on="aisle_id", how="left")

    meta = meta.drop_duplicates("product_id").set_index("product_id")
    rows = []
    for product_id in product_ids:
        product_id = int(product_id)
        if product_id in meta.index:
            row = meta.loc[product_id]
            entry = {
                "product_id": product_id,
                "product_name": str(row["product_name"]),
                "department_id": int(row["department_id"]),
                "department": str(row["department"]) if pd.notna(row["department"]) else "Unknown",
            }
            if aisles is not None and "aisle" in meta.columns:
                entry["aisle"] = str(row["aisle"]) if pd.notna(row["aisle"]) else "Unknown"
            rows.append(entry)
        else:
            entry = {
                "product_id": product_id,
                "product_name": f"Unknown product {product_id}",
                "department_id": -1,
                "department": "Unknown",
            }
            if aisles is not None and "aisle" in meta.columns:
                entry["aisle"] = "Unknown"
            rows.append(entry)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# گام اول: خواندن، بررسی و آماده‌سازی داده‌ها
# ---------------------------------------------------------------------------

def load_dataset(data_dir: Path, results_dir: Path, processed_dir: Path):
    """خواندن پنج فایل داده تمرین استاد و ساخت ماتریس‌های X (خرید قبلی) و Y (سفارش بعدی).

    ساختار فایل‌ها:
      DEMO_SYNTHETIC_X_prior.csv       user_id + product_001 ... product_200  (ماتریس آموزش)
      DEMO_SYNTHETIC_Y_next_order.csv  user_id + همان ستون‌ها                 (سفارش بعدی، فقط برای ارزیابی)
      DEMO_SYNTHETIC_products.csv      product_id, product_name, department_id
      instacart_departments_real.csv   department_id, department
      instacart_aisles_real.csv        aisle_id, aisle  (فراداده واقعی گروه‌ها)
    """
    required_files = [
        "DEMO_SYNTHETIC_X_prior.csv",
        "DEMO_SYNTHETIC_Y_next_order.csv",
        "DEMO_SYNTHETIC_products.csv",
        "instacart_departments_real.csv",
        "instacart_aisles_real.csv",
    ]
    missing = [name for name in required_files if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing instructor dataset files in " + str(data_dir) + ": " + ", ".join(missing)
        )

    print("Reading the five instructor CSV files ...")
    x_frame = pd.read_csv(data_dir / "DEMO_SYNTHETIC_X_prior.csv")
    y_frame = pd.read_csv(data_dir / "DEMO_SYNTHETIC_Y_next_order.csv")
    products = pd.read_csv(data_dir / "DEMO_SYNTHETIC_products.csv")
    departments = pd.read_csv(data_dir / "instacart_departments_real.csv")
    aisles = pd.read_csv(data_dir / "instacart_aisles_real.csv")

    # --- بررسی تعداد سطر/ستون و نام ستون‌ها (فعالیت ۱ و ۲ گام اول) ---
    for frame, name in ((x_frame, "DEMO_SYNTHETIC_X_prior.csv"), (y_frame, "DEMO_SYNTHETIC_Y_next_order.csv")):
        require_columns(frame, ["user_id"], name)
    require_columns(products, ["product_id", "product_name", "department_id"], "DEMO_SYNTHETIC_products.csv")
    require_columns(departments, ["department_id", "department"], "instacart_departments_real.csv")
    require_columns(aisles, ["aisle_id", "aisle"], "instacart_aisles_real.csv")

    x_product_columns = [c for c in x_frame.columns if c != "user_id"]
    y_product_columns = [c for c in y_frame.columns if c != "user_id"]

    if x_product_columns != y_product_columns:
        raise ValueError(
            "Product columns in the X and Y files must match exactly and in the same order."
        )
    expected_columns = [f"product_{i:03d}" for i in range(1, len(x_product_columns) + 1)]
    if x_product_columns != expected_columns:
        raise ValueError(
            "Unexpected product-column names. Expected product_001, product_002, ... "
            "in both matrix files."
        )

    if not np.array_equal(x_frame["user_id"].to_numpy(), y_frame["user_id"].to_numpy()):
        raise ValueError("Customer IDs/order differ between the X and Y files.")

    # ستون product_001 ... product_200 دقیقاً به product_id برابر 1 ... 200 نگاشت می‌شود
    product_ids = np.arange(1, len(x_product_columns) + 1, dtype=np.int32)
    if len(products) != len(product_ids) or not np.array_equal(
        products["product_id"].to_numpy(dtype=np.int32), product_ids
    ):
        raise ValueError(
            "Product metadata IDs must be exactly 1 ... "
            f"{len(product_ids)} in order, to match the matrix columns."
        )

    X = x_frame[x_product_columns].to_numpy(dtype=np.float64)
    Y = y_frame[y_product_columns].to_numpy(dtype=np.float64)
    users = x_frame["user_id"].to_numpy(dtype=np.int32)

    if X.shape != (len(users), len(product_ids)) or Y.shape != X.shape:
        raise ValueError(
            f"Expected matching customer-product matrices; got X={X.shape}, Y={Y.shape}."
        )
    if not np.isin(X, [0, 1]).all() or not np.isin(Y, [0, 1]).all():
        raise ValueError("X and Y matrices must contain only binary values 0 and 1.")

    product_meta = product_metadata_table(product_ids, products, departments, aisles)

    # خروجی مورد انتظار گام اول: جدول خلاصه آماده‌سازی داده‌ها
    customers_with_new_item = int(((Y == 1) & (X == 0)).any(axis=1).sum())
    prep_summary = pd.DataFrame([
        {"item": "data_source", "value": "instructor-provided synthetic practice dataset"},
        {"item": "selected_customers", "value": X.shape[0]},
        {"item": "selected_products", "value": X.shape[1]},
        {"item": "training_matrix_purchase_entries", "value": int(X.sum())},
        {"item": "next_order_matrix_purchase_entries", "value": int(Y.sum())},
        {"item": "customers_with_at_least_one_next_order_item", "value": int((Y.sum(axis=1) > 0).sum())},
        {"item": "customers_with_at_least_one_new_product_in_next_order", "value": customers_with_new_item},
        {"item": "departments_in_product_metadata", "value": int(product_meta["department"].nunique())},
        {"item": "aisle_metadata_rows_loaded", "value": len(aisles)},
        {"item": "aisle_product_mapping", "value": "not available: synthetic products file has no aisle_id column"},
    ])
    save_csv(prep_summary, results_dir / "data_preparation_summary.csv")

    # ذخیره ماتریس‌های پایه برای گزارش و استفاده بعدی
    save_csv(x_frame, processed_dir / "customer_product_matrix_X.csv")
    save_csv(y_frame, processed_dir / "next_order_matrix_Y.csv")

    print(f"Loaded X: {X.shape} (customers x products), Y: {Y.shape}")
    print(f"Purchase entries in X: {int(X.sum())} | in Y: {int(Y.sum())}")
    print(f"Customers with >=1 new product in next order: {customers_with_new_item}")
    return X, Y, users, product_ids, product_meta


# ---------------------------------------------------------------------------
# گام دوم: تشکیل و بررسی ماتریس مشتری–کالا
# ---------------------------------------------------------------------------

def analyze_matrix(X: np.ndarray, product_meta: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """بررسی ابعاد، درصد صفرها، میانگین تنوع خرید هر مشتری و پرفروش‌ترین کالاها."""
    n_customers, n_products = X.shape
    zero_percentage = float((X == 0).mean() * 100)
    product_counts = X.sum(axis=0).astype(int)
    customer_counts = X.sum(axis=1)

    # جدول هر کالا با تعداد خریدار واقعی + فراداده (نام کالا و گروه) — مرتب از پرفروش‌ترین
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

    print_section("STEP 2 - CUSTOMER-PRODUCT MATRIX X")
    print(f"X shape: {X.shape}  (must be 1000 x 200)")
    print(f"Zero cells: {zero_percentage:.2f}%  -> sparse (binary) matrix")
    print(f"Average distinct products per customer: {customer_counts.mean():.2f}")
    print("Top 5 products by number of customers:")
    print(
        product_summary.head(5)[["product_id", "product_name", "department", "customer_count"]]
        .to_string(index=False)
    )
    return product_summary


# ---------------------------------------------------------------------------
# گام سوم: کوواریانس و همبستگی بین کالاها
# ---------------------------------------------------------------------------

def covariance_and_correlation(X: np.ndarray, product_meta: pd.DataFrame, results_dir: Path):
    """مرکزکردن داده، تشکیل C = (Xc.T @ Xc) / (n-1) و ماتریس همبستگی.

    C ماتریس متقارن 200x200 است؛ قطر آن واریانس هر کالا و درایه‌های خارج
    از قطر، کوواریانس جفتی دو کالا هستند (فصل 17 جزوه).
    """
    n_customers = X.shape[0]
    X_mean = X.mean(axis=0)          # میانگین هر ستون (هر کالا در بین 1000 مشتری)
    Xc = X - X_mean                  # ماتریس مرکزشده 1000x200 (broadcasting سطری)
    C = (Xc.T @ Xc) / (n_customers - 1)   # ماتریس کوواریانس نمونه‌ای، مخرج 999

    # مقایسه محاسبه دستی با np.cov طبق خواسته استاد (فقط برای صحت‌سنجی)
    cov_numpy = np.cov(X, rowvar=False, ddof=1)
    max_abs_difference = float(np.abs(C - cov_numpy).max())
    cov_check = pd.DataFrame([
        {"metric": "max_absolute_difference_manual_vs_np_cov", "value": max_abs_difference},
        {"metric": "manual_method", "value": "C = (Xc.T @ Xc) / (n - 1)"},
        {"metric": "numpy_method", "value": "np.cov(X, rowvar=False, ddof=1)"},
    ])
    save_csv(cov_check, results_dir / "covariance_manual_vs_numpy_check.csv")

    # ماتریس همبستگی: تقسیم کوواریانس بر انحراف معیار دو کالا
    # ستون‌هایی با واریانس صفر (هیچ خریدی) باعث تقسیم بر صفر می‌شوند -> NaN نگه داشته می‌شوند
    std = np.sqrt(np.maximum(np.diag(C), 0.0))
    denominator = np.outer(std, std)
    corr = np.full(C.shape, np.nan, dtype=np.float64)
    np.divide(C, denominator, out=corr, where=denominator > 0)

    product_names = product_meta["product_name"].astype(str).to_numpy()
    product_ids = product_meta["product_id"].to_numpy()
    save_csv(pd.DataFrame(C, index=product_names, columns=product_names),
             results_dir / "covariance_matrix.csv", index=True)
    save_csv(pd.DataFrame(corr, index=product_names, columns=product_names),
             results_dir / "correlation_matrix.csv", index=True)

    # پنج جفت کالا با بیشترین همبستگی مثبت (فقط مثلث بالایی ماتریس متقارن)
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

    print_section("STEP 3 - COVARIANCE AND CORRELATION")
    print(f"Xc shape: {Xc.shape} | C shape: {C.shape} (must be 200 x 200)")
    print(f"Manual covariance vs np.cov max absolute difference: {max_abs_difference:.3e}")
    print("Top 5 positive product correlations:")
    if pairs.empty:
        print("No valid positive correlations (possibly constant columns).")
    else:
        print(pairs.to_string(index=False))

    return Xc, C, corr, pairs


# ---------------------------------------------------------------------------
# گام چهارم: اجرای PCA و کاهش ابعاد (پیاده‌سازی دستی)
# ---------------------------------------------------------------------------

def run_pca(Xc: np.ndarray, product_meta: pd.DataFrame, results_dir: Path, figures_dir: Path):
    """PCA دستی روی ماتریس کوواریانس C: مقادیر/بردارهای ویژه، واریانس تجمعی، کاهش ابعاد.

    C متقارن است، پس از np.linalg.eigh استفاده می‌شود (فصل 15 و 18 جزوه).
    Wk (200 x k) ماتریس k بردار ویژه برتر و T = Xc @ Wk (1000 x k) مختصات
    جدید مشتریان در فضای مؤلفه‌های اصلی است.
    """
    C = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(C)   # خروجی eigh صعودی است
    order = np.argsort(eigenvalues)[::-1]           # مرتب‌سازی نزولی مقادیر ویژه
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]           # جابه‌جایی بردارها مطابق همان ترتیب
    eigenvalues = np.maximum(eigenvalues, 0.0)      # حذف خطای گرد کردن مقادیر منفی جزئی

    total_variance = eigenvalues.sum()
    if total_variance <= 0:
        raise ValueError("Total covariance variance is zero; PCA cannot be interpreted.")
    explained_ratio = eigenvalues / total_variance
    cumulative = np.cumsum(explained_ratio)
    # اولین k که واریانس تجمعی آن حداقل 90٪ است
    k_90 = int(np.searchsorted(cumulative, VARIANCE_TARGET) + 1)

    eigen_table = pd.DataFrame({
        "component": np.arange(1, len(eigenvalues) + 1),
        "eigenvalue": eigenvalues,
        "explained_variance_ratio": explained_ratio,
        "cumulative_explained_variance": cumulative,
    })
    save_csv(eigen_table, results_dir / "pca_eigenvalues_and_explained_variance.csv")

    # نمودار واریانس تجمعی (خروجی مورد انتظار گام چهارم)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, marker=".", linewidth=1.5)
    ax.axhline(VARIANCE_TARGET, linestyle="--", label="90% threshold")
    ax.axvline(k_90, linestyle="--", label=f"k={k_90}")
    ax.set(title="PCA Cumulative Explained Variance",
           xlabel="Number of components", ylabel="Cumulative explained variance")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "pca_cumulative_variance.png", dpi=160)
    plt.close(fig)

    # کاهش ابعاد با 5، 10 و 20 مؤلفه: ذخیره Wk و T = Xc @ Wk
    scores_by_k: dict[int, np.ndarray] = {}
    for requested_k in PCA_K_VALUES:
        k = min(requested_k, Xc.shape[1])
        Wk = eigenvectors[:, :k]
        T = Xc @ Wk
        scores_by_k[requested_k] = T
        save_csv(pd.DataFrame(Wk, columns=[f"PC{i+1}" for i in range(k)]),
                 results_dir / f"pca_loadings_W_k{requested_k}.csv")
        save_csv(pd.DataFrame(T, columns=[f"PC{i+1}" for i in range(k)]),
                 results_dir / f"pca_scores_k{requested_k}.csv")

    # نمایش دوبعدی مشتریان با دو مؤلفه اول
    T2 = Xc @ eigenvectors[:, :2]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(T2[:, 0], T2[:, 1], s=14, alpha=0.6)
    ax.set(title="Customers in the First Two Principal Components", xlabel="PC1", ylabel="PC2")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "pca_customers_2d.png", dpi=160)
    plt.close(fig)

    # کالاهایی با بزرگ‌ترین |ضرایب| در بردارهای ویژه اول و دوم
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

    print_section("STEP 4 - PCA")
    print(f"Covariance matrix shape: {C.shape}")
    print(f"Components required for at least 90% variance: {k_90}")
    print(f"Explained variance by first 2 components: {cumulative[1] * 100:.2f}%")
    print(eigen_table.head(10).to_string(index=False))
    return eigenvalues, eigenvectors, explained_ratio, cumulative, k_90, scores_by_k


# ---------------------------------------------------------------------------
# گام پنجم: SVD و تقریب کمرتبه + گام ششم: سیستم پیشنهاد کالا
# ---------------------------------------------------------------------------

def recommend_from_scores(scores: np.ndarray, purchased_row: np.ndarray, top_n: int = N_RECOMMENDATIONS) -> np.ndarray:
    """پیشنهاد از میان کالاهای خریدنشده، بر اساس امتیاز بازسازیشده SVD.

    امتیاز کالاهایی که مشتری قبلاً خریده به -inf قرار می‌گیرد تا در رتبه‌بندی
    وارد پیشنهاد نشوند (طبق دستورالعمل گام ششم).
    """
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
) -> tuple[float, pd.DataFrame]:
    """محاسبه Precision@5 برای همه مشتریان در برابر سفارش بعدی (Y).

    اگر score_matrix داده شود روش SVD و در غیر این صورت روش پایه پرفروش‌ها ارزیابی می‌شود.
    مخرج Precision@5 طبق صورت تمرین ثابت 5 است.
    چون پیشنهادها فقط از کالاهای خریدنشده انتخاب می‌شوند، هر برخورد با Y
    به‌طور خودکار «کالای جدید» است.
    """
    hit_precisions = []
    rows = []
    for i in range(X.shape[0]):
        if score_matrix is not None:
            recommended_indices = recommend_from_scores(score_matrix[i], X[i], N_RECOMMENDATIONS)
        else:
            # روش پایه: پرفروش‌ترین کالاهایی که این مشتری هنوز نخریده
            candidate_mask = X[i] == 0
            candidates = popularity_order[candidate_mask[popularity_order]]
            recommended_indices = candidates[:N_RECOMMENDATIONS]

        hits = int(Y[i, recommended_indices].sum()) if len(recommended_indices) else 0
        precision = hits / N_RECOMMENDATIONS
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
    """تجزیه X با SVD، تقریب کمرتبه برای k=5,10,20,40، پیشنهاد کالا و ارزیابی.

    X = U @ Sigma @ Vt با full_matrices=False (فصل 16 جزوه).
    امتیاز پیشنهاد هر (مشتری، کالا) همان مقدار بازسازیشده در X_hat است؛
    این امتیاز احتمال واقعی خرید نیست (طبق نکات مهم تمرین).
    """
    print_section("STEP 5 - SVD ON THE BINARY MATRIX X")
    U, singular_values, Vt = np.linalg.svd(X, full_matrices=False)
    print(f"U shape: {U.shape}; Sigma shape: {singular_values.shape}; Vt shape: {Vt.shape}")

    reconstruction_rows = []
    recommendation_rows = []
    svd_scores_by_k: dict[int, np.ndarray] = {}

    for requested_k in SVD_K_VALUES:
        k = min(requested_k, len(singular_values))
        Uk = U[:, :k]                       # 1000 x k
        Sk = np.diag(singular_values[:k])   # k x k (ماتریس قطری از بردار مقادیر منفرد)
        Vtk = Vt[:k, :]                     # k x 200
        X_hat = Uk @ Sk @ Vtk               # بازسازی کمرتبه 1000 x 200
        relative_error = float(np.linalg.norm(X - X_hat, ord="fro") / np.linalg.norm(X, ord="fro"))
        reconstruction_rows.append({"k": k, "relative_frobenius_error": relative_error})
        svd_scores_by_k[requested_k] = X_hat
        if requested_k == 20:
            save_csv(pd.DataFrame(X_hat, columns=[str(x) for x in product_ids]),
                     results_dir / "svd_reconstructed_matrix_k20.csv")

        # ارزیابی Precision@5 برای همین k (گام هشتم بخش اول)
        precision, _ = evaluate_recommendations(
            X, Y, X_hat, None, product_ids, users, product_meta, f"svd_k{requested_k}",
        )
        recommendation_rows.append({"method": f"SVD k={requested_k}", "k": requested_k,
                                    "precision_at_5": precision})

    reconstruction_table = pd.DataFrame(reconstruction_rows)
    save_csv(reconstruction_table, results_dir / "svd_reconstruction_errors.csv")

    # نمودار تغییر خطای بازسازی نسبت به k
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(reconstruction_table["k"], reconstruction_table["relative_frobenius_error"], marker="o")
    ax.set(title="SVD Relative Reconstruction Error", xlabel="Number of singular components (k)",
           ylabel="Relative Frobenius error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "svd_reconstruction_error.png", dpi=160)
    plt.close(fig)

    # گام هشتم بخش دوم: روش پایه «پرفروش‌ترین کالاها» برای مقایسه معنادار بودن SVD
    popularity_order = np.argsort(X.sum(axis=0))[::-1]
    baseline_precision, baseline_detail = evaluate_recommendations(
        X, Y, None, popularity_order, product_ids, users, product_meta, "popularity_baseline",
    )
    save_csv(baseline_detail, results_dir / "recommendations_popularity_baseline_detail.csv")
    recommendation_rows.append({"method": "Popularity baseline", "k": np.nan,
                                "precision_at_5": baseline_precision})
    recommendation_table = pd.DataFrame(recommendation_rows)
    save_csv(recommendation_table, results_dir / "recommendation_precision_comparison.csv")
    # جدول تفصیلی پیشنهادهای بهترین k برای گزارش (شناسه مشتری، ۵ کالا، امتیازها)
    best_precision_row = recommendation_table.iloc[
        recommendation_table["precision_at_5"].astype(float).idxmax()
    ]
    best_k = int(best_precision_row["k"]) if pd.notna(best_precision_row["k"]) else 20
    _, best_detail = evaluate_recommendations(
        X, Y, svd_scores_by_k[best_k], None, product_ids, users, product_meta, f"svd_k{best_k}",
    )
    save_csv(best_detail, results_dir / f"recommendations_svd_k{best_k}_detail.csv")

    # ارتباط SVD با PCA: SVD روی ماتریس مرکزشده Xc
    # مقدار ویژه کوواریانس = (مربع مقدار منفرد متناظر) / (n - 1)
    # چون PCA از ماتریس کوواریانسِ داده مرکزشده تعریف می‌شود، مقایسه باید با Xc انجام
    # شود نه X؛ برای X بدون مرکزکردن، s^2/(n-1) واریانس حول مبدأ (گشتاور دوم) می‌دهد.
    Uc, sc, Vtc = np.linalg.svd(Xc, full_matrices=False)
    centered_svd_eigenvalues = (sc ** 2) / (X.shape[0] - 1)
    C = (Xc.T @ Xc) / (X.shape[0] - 1)
    eig_check = np.linalg.eigh(C)[0][::-1]  # نزولی؛ فقط برای مقایسه صریح دوباره محاسبه می‌شود
    comparison = pd.DataFrame({
        "component": np.arange(1, len(sc) + 1),
        "eigenvalue_from_covariance": eig_check,
        "singular_value_squared_over_n_minus_1": centered_svd_eigenvalues,
        "absolute_difference": np.abs(eig_check - centered_svd_eigenvalues),
    })
    save_csv(comparison, results_dir / "pca_svd_eigenvalue_comparison.csv")

    # گام ششم: فهرست پیشنهاد ۱۰ مشتری نمونه برای k=10, 20, 40 (تحلیل اثر k)
    rng = np.random.RandomState(RANDOM_STATE)
    sample_size = min(N_SAMPLE_CUSTOMERS, X.shape[0])
    sample_indices = rng.choice(X.shape[0], size=sample_size, replace=False)
    sample_rows = []
    for requested_k in (10, 20, 40):
        X_hat = svd_scores_by_k[requested_k]
        for i in sample_indices:
            indices = recommend_from_scores(X_hat[i], X[i], N_RECOMMENDATIONS)
            for rank, col in enumerate(indices, start=1):
                sample_rows.append({
                    "user_id": users[i],
                    "svd_k": requested_k,
                    "rank": rank,
                    "product_id": int(product_ids[col]),
                    "product_name": product_meta.iloc[col]["product_name"],
                    "department": product_meta.iloc[col]["department"],
                    "svd_score": float(X_hat[i, col]),
                    "in_next_order": int(Y[i, col]),
                })
    save_csv(pd.DataFrame(sample_rows),
             results_dir / "10_sample_customers_svd_recommendations_all_k.csv")

    print("SVD reconstruction errors:")
    print(reconstruction_table.to_string(index=False))
    print("Recommendation Precision@5 comparison:")
    print(recommendation_table.to_string(index=False))
    customers_with_new = int(((Y == 1) & (X == 0)).any(axis=1).sum())
    print(f"Customers with >=1 new product in next order: {customers_with_new} / {len(Y)}")
    print(f"PCA-SVD eigenvalue link max abs difference: {comparison['absolute_difference'].max():.3e}")

    return svd_scores_by_k, reconstruction_table, recommendation_table, comparison


# ---------------------------------------------------------------------------
# گام هفتم: شناسایی گروه‌های کالایی دارای فرصت فروش
# ---------------------------------------------------------------------------

def build_department_matrix(X: np.ndarray, Y: np.ndarray, product_meta: pd.DataFrame):
    """ماتریس B (مشتری × گروه کالایی): ۱ اگر مشتری حداقل یک کالای آن گروه خریده باشد.

    از ارتباط products ↔ departments استفاده می‌شود؛ ستون‌های محصولات هر گروه در X
    پیدا و جمع خرید هر مشتری در آن گروه محاسبه می‌شود.
    """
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
    """۲۰ مشتری با کمترین فاصله اقلیدسی در فضای PCA، بدون خود مشتری.

    d(i, j) = ||T[i, :] - T[j, :]||_2 با np.linalg.norm (فصل 8 جزوه: نرم بردار).
    """
    n = T.shape[0]
    neighbors = np.empty((n, min(n_neighbors, max(n - 1, 0))), dtype=int)
    for i in range(n):
        distances = np.linalg.norm(T - T[i], axis=1)
        distances[i] = np.inf  # خود مشتری در فهرست مشابه‌ها نباید بیاید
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
    processed_dir: Path,
):
    """مشتریان بالقوه هر گروه: خرید نکرده اما همسایه‌های مشابهش در PCA خریده‌اند.

    برای k = 5, 10, 20 تکرار می‌شود تا حساسیت نتایج به تعداد مؤلفه‌ها سنجیده شود
    (گام هشتم بخش چهارم). مشتری بالقوه: از گروه نخریده و >=70٪ همسایه‌ها خریده باشند.
    """
    B, B_next, department_names = build_department_matrix(X, Y, product_meta)
    save_csv(pd.DataFrame(B, columns=department_names),
             processed_dir / "department_matrix_B.csv", index=False)

    all_stats = []
    sensitivity_rows = []
    neighbor_sample_rows = []
    potential_example_rows = []

    for requested_k in PCA_K_VALUES:
        T = pca_scores[requested_k]
        neighbors = find_nearest_neighbors(T, N_NEIGHBORS)

        # نمونه ۱۰ مشتری برای نمایش فهرست همسایه‌ها (بررسی حساسیت فهرست مشابه‌ها)
        rng = np.random.RandomState(RANDOM_STATE)
        sample_indices = rng.choice(X.shape[0], size=min(N_SAMPLE_CUSTOMERS, X.shape[0]), replace=False)
        for customer_index in sample_indices:
            row = {"pca_k": requested_k, "user_id": users[customer_index]}
            for rank, neighbor_index in enumerate(neighbors[customer_index], start=1):
                row[f"neighbor_{rank}_user_id"] = users[neighbor_index]
            neighbor_sample_rows.append(row)

        # بخش سوم گام هفتم: شناسایی مشتریان بالقوه
        potential = np.zeros_like(B, dtype=bool)
        for customer_index in range(X.shape[0]):
            neighbor_indices = neighbors[customer_index]
            if len(neighbor_indices) == 0:
                continue
            neighbor_purchase_rate = B[neighbor_indices].mean(axis=0)  # نسبت خریداران هر گروه بین همسایه‌ها
            potential[customer_index] = (
                (B[customer_index] == 0) & (neighbor_purchase_rate >= POTENTIAL_THRESHOLD)
            )

        # بخش چهارم گام هفتم: آمار هر گروه + ارزیابی با سفارش بعدی (گام هشتم بخش سوم)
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

        # سه گروه برتر برای هر k (مقایسه حساسیت سه گروه دارای بیشترین فرصت)
        top3 = sorted(stats_for_k, key=lambda x: x["potential_customers"], reverse=True)[:3]
        for rank, row in enumerate(top3, start=1):
            sensitivity_rows.append({"pca_k": requested_k, "rank": rank,
                                     "department": row["department"],
                                     "potential_customers": row["potential_customers"]})

        # نمونه مشتریان بالقوه هر گروه برای تبلیغات هدفمند
        for dept_index, department in enumerate(department_names):
            for customer_index in np.flatnonzero(potential[:, dept_index])[:10]:
                potential_example_rows.append(
                    {"pca_k": requested_k, "user_id": users[customer_index], "department": department}
                )

    stats = pd.DataFrame(all_stats)
    save_csv(stats, results_dir / "sales_opportunity_department_statistics_all_pca_k.csv")
    save_csv(pd.DataFrame(potential_example_rows), results_dir / "potential_customer_examples_all_pca_k.csv")
    save_csv(pd.DataFrame(neighbor_sample_rows), results_dir / "sample_customer_neighbors_pca_sensitivity.csv")
    save_csv(pd.DataFrame(sensitivity_rows), results_dir / "sales_opportunity_top3_sensitivity.csv")

    # نمودار تعداد مشتریان بالقوه هر گروه برای k=20
    main_stats = stats[stats["pca_k"] == 20].sort_values("potential_customers", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(main_stats["department"], main_stats["potential_customers"])
    ax.set(title="Potential Customers by Department (PCA k=20)", xlabel="Department",
           ylabel="Potential customers")
    ax.tick_params(axis="x", rotation=55)
    fig.tight_layout()
    fig.savefig(figures_dir / "sales_opportunity_potential_customers.png", dpi=160)
    plt.close(fig)

    print_section("STEP 7 - SALES OPPORTUNITIES (PCA k=20)")
    print(main_stats[[
        "department", "current_buyers", "current_nonbuyers", "potential_customers",
        "potential_to_nonbuyer_ratio", "next_order_purchase_rate_potential",
        "next_order_purchase_rate_other_nonbuyers",
    ]].head(10).to_string(index=False))
    print("\nTop-3 opportunity departments per PCA k:")
    print(pd.DataFrame(sensitivity_rows).to_string(index=False))
    return stats


# ---------------------------------------------------------------------------
# ارکستراسیون نهایی پروژه
# ---------------------------------------------------------------------------

def run_project(data_dir: Path, project_root: Path) -> None:
    results_dir, figures_dir, processed_dir = make_output_dirs(project_root)

    print_section("STEP 1 - DATA LOADING (INSTRUCTOR-PROVIDED PRACTICE DATA)")
    X, Y, users, product_ids, product_meta = load_dataset(data_dir, results_dir, processed_dir)

    analyze_matrix(X, product_meta, results_dir)
    Xc, C, corr, top_pairs = covariance_and_correlation(X, product_meta, results_dir)

    eigenvalues, eigenvectors, explained_ratio, cumulative, k_90, pca_scores = run_pca(
        Xc, product_meta, results_dir, figures_dir
    )

    svd_scores, reconstruction_table, recommendation_table, pca_svd_comparison = run_svd_and_recommender(
        X, Xc, Y, users, product_ids, product_meta, results_dir, figures_dir
    )

    sales_stats = sales_opportunity_analysis(
        pca_scores, X, Y, users, product_meta, results_dir, figures_dir, processed_dir
    )

    # فهرست ابعاد همه ماتریس‌ها (نکته مهم تمرین: تمام ابعاد در هر مرحله گزارش شود)
    dimension_rows = [
        {"matrix": "X", "rows": X.shape[0], "columns": X.shape[1]},
        {"matrix": "Xc", "rows": Xc.shape[0], "columns": Xc.shape[1]},
        {"matrix": "C (covariance)", "rows": C.shape[0], "columns": C.shape[1]},
        {"matrix": "U (reduced SVD)", "rows": X.shape[0], "columns": min(X.shape)},
        {"matrix": "Sigma (reduced SVD)", "rows": min(X.shape), "columns": min(X.shape)},
        {"matrix": "Vt (reduced SVD)", "rows": min(X.shape), "columns": X.shape[1]},
    ]
    for k in PCA_K_VALUES:
        dimension_rows.extend([
            {"matrix": f"W_{k} (PCA loadings)", "rows": X.shape[1], "columns": min(k, X.shape[1])},
            {"matrix": f"T_{k} (PCA scores)", "rows": X.shape[0], "columns": min(k, X.shape[1])},
        ])
    for k in SVD_K_VALUES:
        kk = min(k, min(X.shape))
        dimension_rows.extend([
            {"matrix": f"U_{k}", "rows": X.shape[0], "columns": kk},
            {"matrix": f"Sigma_{k}", "rows": kk, "columns": kk},
            {"matrix": f"Vt_{k}", "rows": kk, "columns": X.shape[1]},
            {"matrix": f"X_hat_{k}", "rows": X.shape[0], "columns": X.shape[1]},
        ])
    B, B_next, department_names = build_department_matrix(X, Y, product_meta)
    dimension_rows.extend([
        {"matrix": "B (customer x department)", "rows": B.shape[0], "columns": B.shape[1]},
    ])

    # خلاصه قابل‌مطالعه اجرا (متن + جدول ابعاد)
    summary_lines = [
        f"X shape: {X.shape}",
        f"Y shape: {Y.shape}",
        "",
        "Matrix dimensions:",
        *[f"{row['matrix']}: {row['rows']} x {row['columns']}" for row in dimension_rows],
        "",
        f"PCA components for >=90% explained variance: {k_90}",
        f"Explained variance by first 2 components: {cumulative[1] * 100:.2f}%",
        f"Mean next-order selected-product count: {Y.sum(axis=1).mean():.4f}",
        f"Customers with >=1 new product in next order: {int(((Y == 1) & (X == 0)).any(axis=1).sum())}",
        f"SVD-PCA eigenvalue link max abs difference: {pca_svd_comparison['absolute_difference'].max():.3e}",
        "",
        "Recommendation Precision@5 comparison:",
        recommendation_table.to_string(index=False),
        "Top-3 opportunity departments per PCA k:",
        sales_stats.sort_values(["pca_k", "potential_customers"], ascending=[True, False])
        .groupby("pca_k", group_keys=False).head(3)[["pca_k", "department", "potential_customers"]]
        .to_string(index=False),
        "",
        "All detailed tables are in outputs/results/, figures in outputs/figures/.",
    ]
    (project_root / "outputs" / "run_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print_section("PROJECT COMPLETED")
    print("All 8 assignment steps executed in order.")
    print(f"Results: {results_dir}")
    print(f"Figures: {figures_dir}")
    print(f"Processed matrices: {processed_dir}")
    print("Note: data is the instructor-provided synthetic practice set; "
          "results are not real Instacart findings.")


def main(data_dir: Path | str | None = None, project_root: Path | str | None = None) -> None:
    """اجرای کل پروژه.

    اگر مسیری داده نشود، پوشه پروژه همان محل فایل main.py و داده‌ها در data/ است.
    در ژوپیتر هم می‌توانید بنویسید:  main(data_dir="...", project_root="...")
    """
    root = Path(project_root).expanduser().resolve() if project_root else (
        Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
    )
    input_dir = Path(data_dir).expanduser().resolve() if data_dir else root / "data"

    try:
        run_project(input_dir, root)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        print(
            "Expected the five instructor files inside data/: "
            "DEMO_SYNTHETIC_X_prior.csv, DEMO_SYNTHETIC_Y_next_order.csv, "
            "DEMO_SYNTHETIC_products.csv, instacart_departments_real.csv, "
            "instacart_aisles_real.csv. You can also pass their folder with --data-dir.",
            file=sys.stderr,
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Instacart purchase-pattern analysis with PCA and SVD (Linear Algebra project)."
    )
    parser.add_argument("--data-dir", default=None,
                        help="Folder containing the five instructor CSV files (default: ./data)")
    parser.add_argument("--project-root", default=None,
                        help="Project root for outputs/ and data/processed (default: folder of main.py)")
    args = parser.parse_args()
    main(data_dir=args.data_dir, project_root=args.project_root)
