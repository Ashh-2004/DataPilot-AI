"""Dataset-aware ML intelligence: schema inspection, algorithm recommendation, modeling, and experiment tracking."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LOGGER = logging.getLogger(__name__)


def _is_id_col(col: str) -> bool:
    cl = str(col).lower().strip()
    return cl == "id" or cl.endswith(("_id", "_key", "_code")) or cl in {
        "orderid", "customerid", "productid", "userid", "recordid", "transactionid"
    }


def _detect_derived_triplets(df: pd.DataFrame, numeric_cols: list[str]) -> list[tuple[str, str, str]]:
    """Detect multiplicative triplets (qty, unit_price, total) where total ≈ qty * unit_price."""
    qty_cands = [c for c in numeric_cols if any(k in c.lower() for k in ("quantity", "qty", "units"))]
    price_cands = [
        c for c in numeric_cols
        if any(k in c.lower() for k in ("price_per_unit", "unit_price", "price", "unit_cost"))
        and "total" not in c.lower()
    ]
    total_cands = [
        c for c in numeric_cols
        if any(k in c.lower() for k in ("total_spent", "total_amount", "total_price", "total", "revenue", "amount", "sales"))
        and c not in qty_cands
        and c not in price_cands
    ]
    triplets: list[tuple[str, str, str]] = []
    for q in qty_cands:
        for p in price_cands:
            for t in total_cands:
                sub = df[[q, p, t]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(sub) < 3:
                    continue
                tol = (sub[t].abs() * 0.01).clip(lower=0.02)
                rate = float(((sub[t] - (sub[q] * sub[p])).abs() <= tol).mean())
                if rate >= 0.7:
                    triplets.append((q, p, t))
    return triplets


def inspect_dataset_for_ml(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect schema, data types, missingness, cardinality, distributions, and target viability."""
    n_rows = int(len(df))
    n_cols = int(len(df.columns))

    id_cols = [str(c) for c in df.columns if _is_id_col(str(c))]
    has_customer_id = any(
        any(k in c.lower() for k in ("customer", "client", "user", "member", "account"))
        for c in id_cols
    )
    tx_id_col = next(
        (c for c in id_cols if any(k in c.lower() for k in ("transaction", "order", "invoice", "basket", "receipt"))),
        id_cols[0] if id_cols else None,
    )
    has_multi_item_baskets = False
    if tx_id_col and n_rows > 0:
        non_null_tx = df[tx_id_col].dropna()
        if not non_null_tx.empty and non_null_tx.nunique() < len(non_null_tx) * 0.95:
            # Repeated transaction/order IDs across multiple item rows
            has_multi_item_baskets = True

    datetime_cols: list[str] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    missingness: dict[str, float] = {}
    cardinality: dict[str, int] = {}
    distributions: dict[str, dict[str, float]] = {}

    for col in df.columns:
        cname = str(col)
        s = df[col]
        missingness[cname] = round(float(s.isna().mean() * 100.0), 2) if n_rows > 0 else 0.0
        cardinality[cname] = int(s.nunique(dropna=True))

        if cname in id_cols:
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            datetime_cols.append(cname)
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean_num = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if clean_num.nunique() > 1:
                numeric_cols.append(cname)
                distributions[cname] = {
                    "mean": round(float(clean_num.mean()), 4),
                    "median": round(float(clean_num.median()), 4),
                    "std": round(float(clean_num.std(ddof=1)), 4) if len(clean_num) > 1 else 0.0,
                    "min": round(float(clean_num.min()), 4),
                    "max": round(float(clean_num.max()), 4),
                }
        else:
            # Check if string column is actually a date
            if any(k in cname.lower() for k in ("date", "time", "timestamp", "created", "updated")):
                parsed = pd.to_datetime(s.dropna().head(20), errors="coerce", format="mixed")
                if len(parsed) > 0 and parsed.notna().mean() >= 0.6:
                    datetime_cols.append(cname)
                    continue
            if 2 <= cardinality[cname] <= 30:
                categorical_cols.append(cname)

    derived_triplets = _detect_derived_triplets(df, numeric_cols)

    # Identify meaningful classification targets (2 to 10 classes, >= 4 samples per class)
    classification_targets: list[str] = []
    for col in categorical_cols:
        vc = df[col].dropna().value_counts()
        if 2 <= len(vc) <= 10 and int(vc.min()) >= 4:
            classification_targets.append(col)

    return {
        "row_count": n_rows,
        "column_count": n_cols,
        "id_columns": id_cols,
        "has_customer_id": has_customer_id,
        "has_multi_item_baskets": has_multi_item_baskets,
        "datetime_columns": datetime_cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missingness_pct": missingness,
        "cardinality": cardinality,
        "numeric_distributions": distributions,
        "derived_triplets": [
            {"quantity": q, "unit_price": p, "total": t} for q, p, t in derived_triplets
        ],
        "classification_targets": classification_targets,
    }


def recommend_ml_operations(df: pd.DataFrame, table_name: str | None = None) -> dict[str, Any]:
    """Recommend dataset-aware ML operations based on actual schema, types, cardinality, and sample size."""
    profile = inspect_dataset_for_ml(df)
    n_rows = profile["row_count"]
    num_cols = profile["numeric_columns"]
    cat_cols = profile["categorical_columns"]
    dt_cols = profile["datetime_columns"]
    derived = profile["derived_triplets"]
    cls_targets = profile["classification_targets"]

    derived_totals = {d["total"] for d in derived}
    derived_inputs_by_target = {d["total"]: {d["quantity"], d["unit_price"]} for d in derived}

    recommendations: list[dict[str, Any]] = []
    not_recommended: list[dict[str, str]] = []

    # Gate: Customer Segmentation & Market Basket Analysis
    if not profile["has_customer_id"]:
        not_recommended.append({
            "operation": "customer_segmentation",
            "reason": "No customer identifier column (e.g., customer_id) exists; use transaction-level segmentation instead.",
        })
    if not profile["has_multi_item_baskets"]:
        not_recommended.append({
            "operation": "market_basket_analysis",
            "reason": "Dataset does not contain multi-item transaction baskets (rows represent individual transactions rather than grouped item baskets).",
        })

    # 1. Isolation Forest Anomaly Detection
    if n_rows >= 10 and len(num_cols) >= 1:
        recommendations.append({
            "operation": "isolation_forest",
            "title": "Isolation Forest Anomaly Detection",
            "suitable": True,
            "why_suitable": f"Dataset has {n_rows:,} rows and {len(num_cols)} non-constant numeric feature(s) ({', '.join(num_cols)}).",
            "features_to_use": num_cols,
            "expected_output": "Per-record anomaly scores, flagged transaction IDs, feature contributions, normal-distribution comparison, and business-rule checks.",
            "limitations": "Unsupervised; flags statistical isolation rather than guaranteed data errors. Domain review is required.",
            "evaluation_metrics": ["flagged_count", "flagged_pct", "score_distribution", "contamination"],
        })

    # 2. K-Means Transaction / Entity Segmentation
    if n_rows >= 10 and len(num_cols) >= 2:
        seg_label = "Customer Segmentation (K-Means)" if profile["has_customer_id"] else "K-Means Transaction Segmentation"
        recommendations.append({
            "operation": "kmeans_segmentation",
            "title": seg_label,
            "suitable": True,
            "why_suitable": f"Dataset has {len(num_cols)} scaled numeric features ({', '.join(num_cols)}) suitable for distance-based clustering.",
            "features_to_use": num_cols,
            "expected_output": "Optimal cluster count k selected by silhouette score, cluster sizes, and per-cluster feature profiles.",
            "limitations": "Assumes spherical clusters in standardized space; sensitive to extreme outliers.",
            "evaluation_metrics": ["silhouette_score", "cluster_sizes"],
        })

    # 3. DBSCAN Clustering
    if n_rows >= 15 and len(num_cols) >= 2:
        recommendations.append({
            "operation": "dbscan_clustering",
            "title": "DBSCAN Density-Based Clustering",
            "suitable": True,
            "why_suitable": f"Identifies dense transaction clusters and isolates sparse noise points across {', '.join(num_cols)} without requiring k upfront.",
            "features_to_use": num_cols,
            "expected_output": "Density-based cluster labels, noise point count/percentage, cluster sizes, and silhouette score on clustered points.",
            "limitations": "Sensitive to eps and min_samples hyperparameters in varying-density datasets.",
            "evaluation_metrics": ["silhouette_score", "cluster_sizes", "noise_count", "noise_pct"],
        })

    # 4. PCA
    if n_rows >= 10 and len(num_cols) >= 2:
        recommendations.append({
            "operation": "pca",
            "title": "Principal Component Analysis (PCA)",
            "suitable": True,
            "why_suitable": f"Reduces {len(num_cols)} correlated numeric features ({', '.join(num_cols)}) into orthogonal variance components.",
            "features_to_use": num_cols,
            "expected_output": "Explained variance ratio per component and feature loadings.",
            "limitations": "Captures only linear variance relationships; components require interpretation via loadings.",
            "evaluation_metrics": ["explained_variance_ratio", "cumulative_variance_ratio"],
        })

    # 5. Regression (strictly guarding against algebraic leakage)
    if n_rows >= 20 and len(num_cols) >= 1:
        reg_target = next((c for c in num_cols if c not in derived_totals), num_cols[-1])
        excluded_inputs = derived_inputs_by_target.get(reg_target, set())
        reg_features = [c for c in (num_cols + cat_cols) if c != reg_target and c not in excluded_inputs]
        if reg_features:
            leakage_note = (
                f" Excluded algebraically derived inputs ({', '.join(sorted(excluded_inputs))}) to avoid trivial formula reconstruction."
                if excluded_inputs
                else ""
            )
            recommendations.append({
                "operation": "regression",
                "title": f"Regression (Predict '{reg_target}')",
                "suitable": True,
                "why_suitable": (
                    f"Predicts '{reg_target}' from non-derived features ({', '.join(reg_features[:6])}) across {n_rows:,} records."
                    + leakage_note
                ),
                "target_column": reg_target,
                "features_to_use": reg_features,
                "expected_output": "Holdout predictions and residual error metrics.",
                "limitations": (
                    "Linear Ridge regression captures additive effects; if target is determined by unmeasured factors (e.g. customer demand), R² may be modest."
                ),
                "evaluation_metrics": ["mae", "rmse", "r2"],
            })

    # 6. Daily / Weekly / Monthly Sales Forecasting
    if n_rows >= 12 and dt_cols and num_cols:
        val_col = next((c for c in num_cols if any(k in c.lower() for k in ("total", "revenue", "sales", "amount"))), num_cols[0])
        recommendations.append({
            "operation": "forecasting",
            "title": f"Daily / Weekly / Monthly Forecasting ('{val_col}')",
            "suitable": True,
            "why_suitable": f"Dataset contains datetime column '{dt_cols[0]}' and numeric KPI '{val_col}' for chronological aggregation.",
            "date_column": dt_cols[0],
            "value_column": val_col,
            "features_to_use": [dt_cols[0], val_col],
            "expected_output": "Aggregated historical series, future horizon forecasts with 95% intervals, and baseline comparisons.",
            "limitations": "Requires sufficient historical periods (>= 6 aggregated periods) and assumes stable trend/seasonality.",
            "evaluation_metrics": ["mae", "rmse", "baseline_comparisons"],
        })

    # 7. Classification (only when a valid categorical/binary target exists)
    if n_rows >= 20 and cls_targets:
        clf_target = cls_targets[0]
        clf_features = [c for c in (num_cols + cat_cols) if c != clf_target]
        if clf_features:
            recommendations.append({
                "operation": "classification",
                "title": f"Classification (Predict '{clf_target}')",
                "suitable": True,
                "why_suitable": f"Column '{clf_target}' has {profile['cardinality'][clf_target]} valid classes with >= 4 samples per class across {n_rows:,} rows.",
                "target_column": clf_target,
                "features_to_use": clf_features,
                "expected_output": "Stratified holdout class predictions, precision/recall/F1, and confusion matrix.",
                "limitations": "Class imbalance or weak feature-target signal can limit predictive accuracy.",
                "evaluation_metrics": ["precision", "recall", "f1", "confusion_matrix"],
            })
    else:
        not_recommended.append({
            "operation": "classification",
            "reason": "No valid categorical/binary target variable with >= 2 classes and sufficient samples per class was found.",
        })

    return {
        "table_name": table_name,
        "dataset_profile": profile,
        "recommendations": recommendations,
        "not_recommended": not_recommended,
    }


def run_dbscan(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    eps: float = 0.6,
    min_samples: int = 5,
) -> dict[str, Any]:
    """Run density-based DBSCAN clustering with median imputation and StandardScaler."""
    if len(df) < 10:
        return {"status": "skipped", "reason": "Need at least 10 rows for DBSCAN clustering."}

    cols = feature_cols or [
        c for c in df.select_dtypes(include=[np.number]).columns
        if not _is_id_col(str(c)) and df[c].replace([np.inf, -np.inf], np.nan).nunique(dropna=True) > 1
    ]
    if len(cols) < 2:
        return {"status": "skipped", "reason": "Need at least 2 non-constant numeric features for DBSCAN."}

    X_raw = df[cols].replace([np.inf, -np.inf], np.nan)
    X_scaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]).fit_transform(X_raw)

    model = DBSCAN(eps=float(eps), min_samples=max(2, int(min_samples)))
    labels = model.fit_predict(X_scaled)

    unique_clusters = sorted(int(lbl) for lbl in set(labels) if lbl != -1)
    noise_count = int((labels == -1).sum())
    cluster_sizes = {str(lbl): int((labels == lbl).sum()) for lbl in unique_clusters}

    non_noise_mask = labels != -1
    sil_score: float | None = None
    if len(unique_clusters) >= 2 and int(non_noise_mask.sum()) > len(unique_clusters):
        sil_score = round(float(silhouette_score(X_scaled[non_noise_mask], labels[non_noise_mask])), 4)

    return {
        "status": "completed",
        "algorithm": "DBSCAN",
        "features_used": cols,
        "hyperparameters": {"eps": float(eps), "min_samples": int(min_samples)},
        "n_clusters": len(unique_clusters),
        "cluster_sizes": cluster_sizes,
        "noise_count": noise_count,
        "noise_pct": round(noise_count / len(df) * 100.0, 2),
        "silhouette_score": sil_score,
        "preprocessing": ["SimpleImputer(median)", "StandardScaler"],
    }


def run_pca(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    n_components: int | None = None,
) -> dict[str, Any]:
    """Run PCA dimensionality reduction on standardized numeric features."""
    if len(df) < 5:
        return {"status": "skipped", "reason": "Need at least 5 rows for PCA."}

    cols = feature_cols or [
        c for c in df.select_dtypes(include=[np.number]).columns
        if not _is_id_col(str(c)) and df[c].replace([np.inf, -np.inf], np.nan).nunique(dropna=True) > 1
    ]
    if len(cols) < 2:
        return {"status": "skipped", "reason": "Need at least 2 non-constant numeric features for PCA."}

    X_raw = df[cols].replace([np.inf, -np.inf], np.nan)
    X_scaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]).fit_transform(X_raw)

    k = min(len(cols), len(df), int(n_components) if n_components else min(3, len(cols)))
    pca = PCA(n_components=k, random_state=42)
    pca.fit(X_scaled)

    evr = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    cum_evr = [round(float(v), 4) for v in np.cumsum(pca.explained_variance_ratio_)]
    loadings = {
        f"PC{i + 1}": {cols[j]: round(float(pca.components_[i][j]), 4) for j in range(len(cols))}
        for i in range(k)
    }
    return {
        "status": "completed",
        "algorithm": "PCA",
        "features_used": cols,
        "n_components": k,
        "explained_variance_ratio": evr,
        "cumulative_variance_ratio": cum_evr,
        "component_loadings": loadings,
        "preprocessing": ["SimpleImputer(median)", "StandardScaler"],
    }


def run_regression(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Train and evaluate a leakage-safe Ridge regression model reporting MAE, RMSE, and R²."""
    if len(df) < 20:
        return {"status": "skipped", "reason": "Need at least 20 rows for regression."}
    if target_col not in df.columns:
        return {"status": "skipped", "reason": f"Target column '{target_col}' not found."}

    y_all = pd.to_numeric(df[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_mask = y_all.notna()
    work = df.loc[valid_mask].copy()
    y = y_all.loc[valid_mask].astype(float)
    if len(work) < 20 or y.nunique() <= 1:
        return {"status": "skipped", "reason": "Insufficient non-null or varying target values for regression."}

    # Guard against algebraic leakage (e.g. predicting total_spent from quantity & price_per_unit)
    num_all = [c for c in work.select_dtypes(include=[np.number]).columns if not _is_id_col(str(c))]
    derived = _detect_derived_triplets(work, num_all)
    blocked_inputs: set[str] = set()
    for q, p, t in derived:
        if t == target_col:
            blocked_inputs.update({q, p})

    candidates = feature_cols if feature_cols is not None else [
        str(c) for c in work.columns if str(c) != target_col and not _is_id_col(str(c))
    ]
    candidates = [c for c in candidates if c != target_col and c not in blocked_inputs and not pd.api.types.is_datetime64_any_dtype(work[c])]

    num_feats = [
        c for c in candidates
        if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c])
        and work[c].replace([np.inf, -np.inf], np.nan).notna().any()
    ]
    cat_feats = [
        c for c in candidates
        if c not in num_feats and 2 <= work[c].nunique(dropna=True) <= 25
    ]
    used_feats = num_feats + cat_feats
    if not used_feats:
        return {"status": "skipped", "reason": "No suitable non-derived features remain for regression."}

    X = work[used_feats].copy()
    for c in num_feats:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    transformers = []
    if num_feats:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_feats))
    if cat_feats:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_feats))

    pipe = Pipeline([
        ("prep", ColumnTransformer(transformers)),
        ("reg", Ridge(alpha=1.0)),
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(root_mean_squared_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    return {
        "status": "completed",
        "algorithm": "RidgeRegression",
        "target_column": target_col,
        "features_used": used_feats,
        "excluded_derived_features": sorted(blocked_inputs),
        "hyperparameters": {"alpha": 1.0},
        "train_test_methodology": "75/25 random holdout split (random_state=42)",
        "model_performance": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
        },
        "preprocessing": ["SimpleImputer", "StandardScaler", "OneHotEncoder"],
    }


def run_classification(
    df: pd.DataFrame,
    target_col: str | None = None,
    feature_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Train and evaluate a binary or multi-class classifier reporting precision, recall, F1, and confusion matrix."""
    if len(df) < 20:
        return {"status": "skipped", "reason": "Need at least 20 rows for classification."}

    if target_col is None:
        profile = inspect_dataset_for_ml(df)
        if not profile["classification_targets"]:
            return {"status": "skipped", "reason": "No valid categorical/binary target column found."}
        target_col = profile["classification_targets"][0]

    if target_col not in df.columns:
        return {"status": "skipped", "reason": f"Target column '{target_col}' not found."}

    valid_mask = df[target_col].notna()
    work = df.loc[valid_mask].copy()
    y = work[target_col].astype(str).str.strip()
    vc = y.value_counts()
    if len(vc) < 2 or int(vc.min()) < 4:
        return {"status": "skipped", "reason": f"Target '{target_col}' needs >= 2 classes with >= 4 samples each."}

    candidates = feature_cols if feature_cols is not None else [
        str(c) for c in work.columns if str(c) != target_col and not _is_id_col(str(c))
    ]
    candidates = [c for c in candidates if c != target_col and not pd.api.types.is_datetime64_any_dtype(work[c])]

    num_feats = [
        c for c in candidates
        if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c])
        and work[c].replace([np.inf, -np.inf], np.nan).notna().any()
    ]
    cat_feats = [
        c for c in candidates
        if c not in num_feats and 2 <= work[c].nunique(dropna=True) <= 25
    ]
    used_feats = num_feats + cat_feats
    if not used_feats:
        return {"status": "skipped", "reason": "No suitable features for classification."}

    X = work[used_feats].copy()
    for c in num_feats:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    transformers = []
    if num_feats:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_feats))
    if cat_feats:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_feats))

    pipe = Pipeline([
        ("prep", ColumnTransformer(transformers)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    labels = sorted(y.unique().tolist())
    avg_mode = "binary" if len(labels) == 2 else "weighted"
    pos_label = labels[1] if len(labels) == 2 else None

    prec_kwargs: dict[str, Any] = {"average": avg_mode, "zero_division": 0}
    if pos_label is not None and avg_mode == "binary":
        prec_kwargs["pos_label"] = pos_label

    return {
        "status": "completed",
        "algorithm": "LogisticRegression",
        "target_column": target_col,
        "class_labels": labels,
        "features_used": used_feats,
        "hyperparameters": {"max_iter": 1000, "class_weight": "balanced"},
        "train_test_methodology": "75/25 stratified holdout split (random_state=42)",
        "model_performance": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, **prec_kwargs)), 4),
            "recall": round(float(recall_score(y_test, y_pred, **prec_kwargs)), 4),
            "f1": round(float(f1_score(y_test, y_pred, **prec_kwargs)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        },
        "preprocessing": ["SimpleImputer", "StandardScaler", "OneHotEncoder"],
    }


class ExperimentTracker:
    """Persists ML experiment metadata, hyperparameters, and metrics in DuckDB."""

    @staticmethod
    def _ensure_table(conn: Any) -> None:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS _ml_experiments (
                experiment_id VARCHAR PRIMARY KEY,
                algorithm_name VARCHAR,
                table_name VARCHAR,
                dataset_version INTEGER,
                model_version VARCHAR,
                selected_features JSON,
                preprocessing_operations JSON,
                hyperparameters JSON,
                train_test_methodology VARCHAR,
                evaluation_metrics JSON,
                results JSON,
                execution_timestamp VARCHAR
            )
        """)

    @classmethod
    def log_experiment(
        cls,
        database_path: str,
        *,
        algorithm_name: str,
        table_name: str,
        selected_features: list[str],
        preprocessing_operations: list[str],
        hyperparameters: dict[str, Any],
        train_test_methodology: str,
        evaluation_metrics: dict[str, Any],
        results: dict[str, Any],
        dataset_version: int | None = None,
    ) -> dict[str, Any]:
        """Record an ML experiment run in DuckDB and return the full tracking record."""
        from app.mcp.duckdb_tool import duckdb_connection

        exp_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()

        with duckdb_connection(database_path) as conn:
            cls._ensure_table(conn)
            if dataset_version is None:
                try:
                    row = conn.execute(
                        "SELECT MAX(version) FROM _dataset_versions WHERE table_name = ?",
                        [table_name],
                    ).fetchone()
                    dataset_version = int(row[0]) if row and row[0] is not None else 1
                except Exception:
                    dataset_version = 1

            cnt_row = conn.execute(
                "SELECT COUNT(*) FROM _ml_experiments WHERE table_name = ? AND algorithm_name = ?",
                [table_name, algorithm_name],
            ).fetchone()
            model_version = f"v{(int(cnt_row[0]) if cnt_row else 0) + 1}"

            conn.execute(
                """
                INSERT INTO _ml_experiments (
                    experiment_id, algorithm_name, table_name, dataset_version,
                    model_version, selected_features, preprocessing_operations,
                    hyperparameters, train_test_methodology, evaluation_metrics,
                    results, execution_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?::JSON, ?::JSON, ?::JSON, ?, ?::JSON, ?::JSON, ?)
                """,
                [
                    exp_id,
                    algorithm_name,
                    table_name,
                    int(dataset_version),
                    model_version,
                    json.dumps(selected_features),
                    json.dumps(preprocessing_operations),
                    json.dumps(hyperparameters),
                    train_test_methodology,
                    json.dumps(evaluation_metrics, default=str),
                    json.dumps(results, default=str),
                    ts,
                ],
            )

        return {
            "experiment_id": exp_id,
            "algorithm_name": algorithm_name,
            "table_name": table_name,
            "dataset_version": int(dataset_version),
            "model_version": model_version,
            "selected_features": selected_features,
            "preprocessing_operations": preprocessing_operations,
            "hyperparameters": hyperparameters,
            "train_test_methodology": train_test_methodology,
            "evaluation_metrics": evaluation_metrics,
            "results": results,
            "execution_timestamp": ts,
        }

    @classmethod
    def list_experiments(cls, database_path: str, table_name: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        """List persisted ML experiments, optionally filtered by table_name."""
        from app.mcp.duckdb_tool import duckdb_connection

        with duckdb_connection(database_path) as conn:
            cls._ensure_table(conn)
            if table_name:
                rows = conn.execute(
                    "SELECT * FROM _ml_experiments WHERE table_name = ? ORDER BY execution_timestamp DESC LIMIT ?",
                    [table_name, int(limit)],
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM _ml_experiments ORDER BY execution_timestamp DESC LIMIT ?",
                    [int(limit)],
                ).fetchall()
            cols = [d[0] for d in conn.description]

        out: list[dict[str, Any]] = []
        json_cols = {"selected_features", "preprocessing_operations", "hyperparameters", "evaluation_metrics", "results"}
        for r in rows:
            item = dict(zip(cols, r))
            for jc in json_cols:
                if isinstance(item.get(jc), str):
                    try:
                        item[jc] = json.loads(item[jc])
                    except Exception:
                        pass
            out.append(item)
        return out
