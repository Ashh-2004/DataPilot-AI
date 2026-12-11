"""Customer / entity segmentation using KMeans with StandardScaler and silhouette evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class CustomerSegmenter:
    """Segments records using scaled numeric features and selects k via silhouette score."""

    @staticmethod
    def segment(
        df: pd.DataFrame,
        feature_cols: list[str] | None = None,
        max_k: int = 5,
    ) -> dict[str, Any]:
        """Run KMeans clustering with preprocessing and silhouette evaluation."""
        if len(df) < 10:
            return {"status": "skipped", "reason": "Need at least 10 rows for clustering."}

        if feature_cols is not None:
            if not feature_cols:
                return {"status": "skipped", "reason": "No feature columns were specified for segmentation."}
            missing = [c for c in feature_cols if c not in df.columns]
            if missing:
                return {
                    "status": "skipped",
                    "reason": f"Requested feature column(s) not found: {', '.join(missing)}.",
                }
            non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
            if non_numeric:
                return {
                    "status": "skipped",
                    "reason": f"Requested feature column(s) are not numeric: {', '.join(non_numeric)}.",
                }
            constant = [
                c for c in feature_cols
                if df[c].replace([np.inf, -np.inf], np.nan).nunique(dropna=True) <= 1
            ]
            if constant:
                return {
                    "status": "skipped",
                    "reason": f"Requested feature column(s) are constant or lack variation: {', '.join(constant)}.",
                }
            cols = list(dict.fromkeys(feature_cols))
        else:
            cols = [
                c for c in df.select_dtypes(include=[np.number]).columns
                if not str(c).lower().endswith("_id") and str(c).lower() != "id"
                and df[c].replace([np.inf, -np.inf], np.nan).nunique(dropna=True) > 1
            ]

        if len(cols) < 2:
            return {"status": "skipped", "reason": "Need at least 2 non-constant numeric features for segmentation."}

        X_raw = df[cols].replace([np.inf, -np.inf], np.nan).copy()
        preprocessor = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        X_scaled = preprocessor.fit_transform(X_raw)

        upper_k = min(max_k, len(df) - 1, 6)
        if upper_k < 2:
            return {"status": "skipped", "reason": "Insufficient distinct samples for >= 2 clusters."}

        best_k = 2
        best_score = -1.0
        best_labels: np.ndarray | None = None

        for k in range(2, upper_k + 1):
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = km.fit_predict(X_scaled)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(X_scaled, labels))
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = labels

        if best_labels is None:
            return {"status": "skipped", "reason": "Could not form >= 2 distinct clusters."}

        work = df[cols].copy()
        work["_segment"] = best_labels
        profiles: list[dict[str, Any]] = []
        total = len(work)
        for seg_id, grp in work.groupby("_segment"):
            means = {c: round(float(grp[c].mean()), 2) for c in cols if pd.notna(grp[c].mean())}
            profiles.append({
                "segment_id": int(seg_id),
                "size": int(len(grp)),
                "share_pct": round(len(grp) / total * 100.0, 1),
                "feature_means": means,
            })

        return {
            "status": "completed",
            "features_used": cols,
            "n_clusters": int(best_k),
            "silhouette_score": round(best_score, 4),
            "cluster_sizes": {str(p["segment_id"]): p["size"] for p in profiles},
            "cluster_profiles": profiles,
            "assumptions": [
                "Features imputed (median) and standardized (z-score) prior to Euclidean KMeans clustering.",
            ],
            "limitations": [
                "KMeans assumes spherical, similarly sized clusters in scaled feature space.",
            ],
        }
