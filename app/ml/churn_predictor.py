"""Churn / binary outcome prediction pipeline with strict leakage prevention."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_POSITIVE_TOKENS = {"1", "true", "yes", "churn", "churned", "canceled", "cancelled", "inactive", "left"}
_NEGATIVE_TOKENS = {"0", "false", "no", "active", "retained", "stayed", "subscribed"}
_LEAKAGE_KEYWORDS = ("cancel", "churn_date", "exit_date", "termination", "reason")


class ChurnPredictor:
    """Trains a leakage-safe binary classification pipeline only when a valid labelled target exists."""

    @staticmethod
    def _find_target_column(df: pd.DataFrame, explicit_target: str | None = None) -> str | None:
        if explicit_target and explicit_target in df.columns:
            return explicit_target
        for col in df.columns:
            cl = str(col).lower()
            if any(k in cl for k in ("churn", "is_churn", "churned", "canceled", "cancelled", "attrition")):
                if "date" not in cl:
                    return col
        for col in df.columns:
            if str(col).lower() in ("status", "state", "outcome"):
                vals = set(df[col].dropna().astype(str).str.strip().str.lower().unique())
                if len(vals) == 2 and vals.issubset(_POSITIVE_TOKENS | _NEGATIVE_TOKENS):
                    return col
        return None

    @staticmethod
    def _encode_binary_target(series: pd.Series) -> pd.Series | None:
        if pd.api.types.is_bool_dtype(series):
            return series.astype(int)
        if pd.api.types.is_numeric_dtype(series):
            uniq = set(series.dropna().unique())
            if uniq.issubset({0, 1, 0.0, 1.0}) and len(uniq) == 2:
                return series.astype(float)
            return None
        mapped = series.astype(str).str.strip().str.lower().map(
            lambda v: 1 if v in _POSITIVE_TOKENS else (0 if v in _NEGATIVE_TOKENS else np.nan)
        )
        if mapped.dropna().nunique() == 2:
            return mapped
        return None

    @classmethod
    def predict(cls, df: pd.DataFrame, target_col: str | None = None) -> dict[str, Any]:
        """Train and evaluate a churn classifier if a valid binary target and >= 20 rows exist."""
        if len(df) < 20:
            return {"status": "skipped", "reason": "Insufficient labelled records (need >= 20 rows)."}

        chosen_target = cls._find_target_column(df, explicit_target=target_col)
        if not chosen_target:
            return {"status": "skipped", "reason": "No valid binary churn/status target column found."}

        y_raw = cls._encode_binary_target(df[chosen_target])
        if y_raw is None:
            return {"status": "skipped", "reason": f"Target '{chosen_target}' is not binary-encoded."}

        valid_mask = y_raw.notna()
        df_valid = df.loc[valid_mask].copy()
        y = y_raw.loc[valid_mask].astype(int)

        class_counts = y.value_counts()
        if len(class_counts) < 2 or int(class_counts.min()) < 4:
            return {"status": "skipped", "reason": "Insufficient minority class samples (need >= 4 per class)."}

        # Drop target, ID columns, datetime columns, and potential target-leakage columns
        drop_cols = {chosen_target}
        for col in df_valid.columns:
            cl = str(col).lower()
            if cl == "id" or cl.endswith(("_id", "_key", "_code")):
                drop_cols.add(col)
            elif any(lk in cl for lk in _LEAKAGE_KEYWORDS):
                drop_cols.add(col)
            elif pd.api.types.is_datetime64_any_dtype(df_valid[col]):
                drop_cols.add(col)

        feature_cols = [c for c in df_valid.columns if c not in drop_cols]
        if not feature_cols:
            return {"status": "skipped", "reason": "No non-leakage predictive features remain."}

        X = df_valid[feature_cols].copy()
        num_cols = [
            c for c in X.select_dtypes(include=[np.number]).columns
            if X[c].replace([np.inf, -np.inf], np.nan).notna().any()
        ]
        for c in num_cols:
            X[c] = X[c].replace([np.inf, -np.inf], np.nan)
        cat_cols = [c for c in feature_cols if c not in X.select_dtypes(include=[np.number]).columns and X[c].nunique(dropna=True) <= 25]
        used_cols = num_cols + cat_cols
        if not used_cols:
            return {"status": "skipped", "reason": "No suitable numeric or low-cardinality categorical features."}

        X = X[used_cols]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )

        transformers = []
        if num_cols:
            transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
        if cat_cols:
            transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols))

        pipe = Pipeline([
            ("prep", ColumnTransformer(transformers)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_prob)) if y_test.nunique() == 2 else None

        feature_names = pipe.named_steps["prep"].get_feature_names_out()
        coefs = pipe.named_steps["clf"].coef_[0]
        ranked = sorted(
            zip(feature_names, coefs),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:5]
        top_drivers = [
            {"feature": str(name), "coefficient": round(float(coef), 4), "direction": "increases_risk" if coef > 0 else "reduces_risk"}
            for name, coef in ranked
        ]

        return {
            "status": "completed",
            "target_column": chosen_target,
            "features_used": used_cols,
            "positive_rate_pct": round(float(y.mean() * 100.0), 1),
            "model_performance": {
                "model": "LogisticRegression (balanced)",
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            },
            "top_risk_factors": top_drivers,
            "limitations": [
                "Model coefficients reflect statistical associations in historical data, not causal proof.",
                "ID and post-outcome leakage columns were excluded prior to train/test splitting.",
            ],
        }
