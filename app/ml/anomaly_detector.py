"""Anomaly detection with IsolationForest + SHAP/counterfactual explainability and Z-score fallback."""

import logging
import os
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

LOGGER = logging.getLogger(__name__)

# Try optional imports
try:
    import shap
    from sklearn.ensemble import IsolationForest
    _SKLEARN_AVAILABLE = True
except Exception as exc:
    LOGGER.warning("sklearn/shap not available (%s); falling back to statistical anomaly detection", exc)
    shap = None
    IsolationForest = None
    _SKLEARN_AVAILABLE = False


class AnomalyDetector:
    """Detect numeric outliers and explain their influential columns, distribution context, and rule status."""

    def __init__(self, contamination: float | None = None, min_rows: int | None = None) -> None:
        """Configure the detector from arguments or environment variables."""
        load_dotenv()
        raw_contam = contamination if contamination is not None else float(os.getenv("ANOMALY_CONTAMINATION", "0.05"))
        raw_min_rows = min_rows if min_rows is not None else int(os.getenv("ANOMALY_MIN_ROWS", "10"))
        self.contamination = min(max(float(raw_contam), 1e-4), 0.5)
        self.min_rows = max(1, int(raw_min_rows))

    def detect(self, df: pd.DataFrame) -> dict[str, Any]:
        """Return flagged rows, rich per-record explanations, anomaly columns, scores, and detection status."""
        empty_result = self._empty_result()
        if len(df) < self.min_rows:
            return empty_result

        numeric_df = df.select_dtypes(include=[np.number]).copy()
        # Exclude ID-like, postal/zip, rank, year, and zero-variance columns when other numeric metrics exist
        _skip_cols = {"id", "zip", "zip_code", "zipcode", "postal_code", "rank", "year", "years", "phone", "ssn"}
        non_id_cols = [
            c for c in numeric_df.columns
            if not str(c).lower().endswith("_id") and str(c).lower() not in _skip_cols
        ]
        if non_id_cols:
            numeric_df = numeric_df[non_id_cols]
        numeric_df = numeric_df.dropna(axis=1, how="all")
        non_const_cols = [c for c in numeric_df.columns if numeric_df[c].nunique(dropna=True) > 1]
        if non_const_cols:
            numeric_df = numeric_df[non_const_cols]
        if numeric_df.empty:
            return empty_result

        numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)
        medians = numeric_df.median().fillna(0.0)
        numeric_df = numeric_df.fillna(medians).fillna(0.0)
        features_used = list(numeric_df.columns)

        if _SKLEARN_AVAILABLE and IsolationForest is not None:
            try:
                model = IsolationForest(contamination=self.contamination, random_state=42)
                predictions = model.fit_predict(numeric_df)
                anomaly_indices = np.flatnonzero(predictions == -1)
                scores = -model.score_samples(numeric_df)
                decision_values = model.decision_function(numeric_df)
                score_threshold = float(-model.offset_)

                shap_contribs = self._compute_feature_contributions(model, numeric_df, anomaly_indices, medians)
                anomaly_columns = sorted({
                    contrib["feature"]
                    for idx in anomaly_indices
                    for contrib in shap_contribs.get(int(idx), [])[:3]
                })

                normal_mask = predictions == 1
                normal_df = numeric_df.loc[normal_mask] if normal_mask.any() else numeric_df
                normal_stats = self._compute_normal_stats(normal_df)
                id_col = self._detect_id_column(df)
                math_cols = self._detect_math_triplet(df, features_used)

                flagged_records: list[dict[str, Any]] = []
                anomaly_rows: list[dict[str, Any]] = []
                for index in anomaly_indices:
                    idx_int = int(index)
                    raw_row = df.iloc[idx_int].to_dict()
                    safe_row = self._json_safe_row(raw_row)
                    anomaly_rows.append({**safe_row, "_anomaly_score": float(scores[idx_int])})

                    flagged_records.append(
                        self._build_record_explanation(
                            row_index=idx_int,
                            raw_row=raw_row,
                            safe_row=safe_row,
                            numeric_row=numeric_df.iloc[idx_int],
                            id_col=id_col,
                            score=float(scores[idx_int]),
                            decision_value=float(decision_values[idx_int]),
                            score_threshold=score_threshold,
                            features_used=features_used,
                            normal_stats=normal_stats,
                            contributions=shap_contribs.get(idx_int, []),
                            math_cols=math_cols,
                        )
                    )

                return {
                    "anomaly_rows": anomaly_rows,
                    "flagged_records": flagged_records,
                    "anomaly_count": int(len(anomaly_indices)),
                    "flagged_pct": round(len(anomaly_indices) / max(1, len(df)) * 100.0, 2),
                    "anomaly_columns": anomaly_columns,
                    "affected_metric": anomaly_columns[0] if anomaly_columns else None,
                    "has_anomaly": bool(len(anomaly_indices)),
                    "anomaly_scores": [float(score) for score in scores],
                    "score_distribution": self._score_distribution(scores),
                    "decision_threshold": round(score_threshold, 6),
                    "contamination": float(self.contamination),
                    "features_used": features_used,
                    "method": "isolation_forest",
                    "severity": "high" if len(anomaly_indices) >= max(3, int(0.1 * len(df))) else "medium",
                }
            except Exception:
                LOGGER.warning("IsolationForest failed, falling back to Z-score", exc_info=True)

        # Fallback: Robust Z-score anomaly detection
        return self._statistical_detect(df, numeric_df)

    def _statistical_detect(self, df: pd.DataFrame, numeric_df: pd.DataFrame) -> dict[str, Any]:
        """Pure-numpy Z-score fallback for anomaly detection with full per-record explanations."""
        means = numeric_df.mean()
        stds = numeric_df.std().replace(0, 1.0)
        z_scores = ((numeric_df - means) / stds).abs()
        max_z = z_scores.max(axis=1)

        threshold = max(2.5, float(np.percentile(max_z, 100 * (1 - self.contamination))))
        anomaly_mask = max_z >= threshold
        anomaly_indices = np.flatnonzero(anomaly_mask)
        features_used = list(numeric_df.columns)

        normal_df = numeric_df.loc[~anomaly_mask] if (~anomaly_mask).any() else numeric_df
        normal_stats = self._compute_normal_stats(normal_df)
        id_col = self._detect_id_column(df)
        math_cols = self._detect_math_triplet(df, features_used)

        flagged_cols: set[str] = set()
        anomaly_rows: list[dict[str, Any]] = []
        flagged_records: list[dict[str, Any]] = []

        for idx in anomaly_indices:
            idx_int = int(idx)
            row_z = z_scores.iloc[idx_int]
            top_cols = row_z.nlargest(3).index.tolist()
            flagged_cols.update(top_cols)

            raw_row = df.iloc[idx_int].to_dict()
            safe_row = self._json_safe_row(raw_row)
            score_val = float(max_z.iloc[idx_int])
            anomaly_rows.append({**safe_row, "_anomaly_score": score_val})

            total_z = float(row_z.sum()) or 1.0
            contribs = [
                {
                    "feature": col,
                    "attribution": round(float(row_z[col]), 4),
                    "contribution_pct": round(float(row_z[col]) / total_z * 100.0, 1),
                    "method": "z_score",
                }
                for col in row_z.sort_values(ascending=False).index
            ]

            flagged_records.append(
                self._build_record_explanation(
                    row_index=idx_int,
                    raw_row=raw_row,
                    safe_row=safe_row,
                    numeric_row=numeric_df.iloc[idx_int],
                    id_col=id_col,
                    score=score_val,
                    decision_value=float(threshold - score_val),
                    score_threshold=float(threshold),
                    features_used=features_used,
                    normal_stats=normal_stats,
                    contributions=contribs,
                    math_cols=math_cols,
                )
            )

        return {
            "anomaly_rows": anomaly_rows,
            "flagged_records": flagged_records,
            "anomaly_count": int(len(anomaly_indices)),
            "flagged_pct": round(len(anomaly_indices) / max(1, len(df)) * 100.0, 2),
            "anomaly_columns": sorted(flagged_cols),
            "affected_metric": sorted(flagged_cols)[0] if flagged_cols else None,
            "has_anomaly": bool(len(anomaly_indices)),
            "anomaly_scores": [float(s) for s in max_z],
            "score_distribution": self._score_distribution(max_z.to_numpy(dtype=float)),
            "decision_threshold": round(float(threshold), 6),
            "contamination": float(self.contamination),
            "features_used": features_used,
            "method": "z_score_fallback",
            "severity": "high" if len(anomaly_indices) >= max(3, int(0.1 * len(df))) else "medium",
        }

    def _compute_feature_contributions(
        self,
        model: Any,
        numeric_df: pd.DataFrame,
        anomaly_indices: np.ndarray,
        medians: pd.Series,
    ) -> dict[int, list[dict[str, Any]]]:
        """Compute per-feature anomaly contributions via SHAP TreeExplainer or counterfactual median replacement."""
        if not len(anomaly_indices):
            return {}

        cols = list(numeric_df.columns)
        # 1. Try SHAP TreeExplainer first
        if shap is not None:
            try:
                flagged_slice = numeric_df.iloc[anomaly_indices]
                shap_values = shap.TreeExplainer(model).shap_values(flagged_slice)
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]
                shap_array = np.asarray(shap_values, dtype=float)
                if shap_array.ndim == 2 and shap_array.shape[1] == len(cols):
                    out: dict[int, list[dict[str, Any]]] = {}
                    for pos, orig_idx in enumerate(anomaly_indices):
                        abs_vals = np.abs(shap_array[pos])
                        total = float(abs_vals.sum()) or 1.0
                        order = np.argsort(abs_vals)[::-1]
                        out[int(orig_idx)] = [
                            {
                                "feature": cols[c_idx],
                                "attribution": round(float(shap_array[pos][c_idx]), 4),
                                "contribution_pct": round(float(abs_vals[c_idx]) / total * 100.0, 1),
                                "method": "shap_tree_explainer",
                            }
                            for c_idx in order
                        ]
                    return out
            except Exception:
                LOGGER.debug("SHAP TreeExplainer failed; using counterfactual median-replacement attribution", exc_info=True)

        # 2. Counterfactual median-replacement attribution:
        # Measure how much the anomaly score drops when each feature is replaced with the dataset median.
        out = {}
        flagged_slice = numeric_df.iloc[anomaly_indices]
        base_scores = -model.score_samples(flagged_slice)
        for pos, orig_idx in enumerate(anomaly_indices):
            base_s = float(base_scores[pos])
            deltas: list[tuple[str, float]] = []
            for col in cols:
                cf = flagged_slice.iloc[[pos]].copy()
                cf[col] = float(medians[col])
                cf_score = float(-model.score_samples(cf)[0])
                # Positive delta means replacing this feature with median reduces anomaly score
                deltas.append((col, max(0.0, base_s - cf_score)))
            total_delta = sum(d for _, d in deltas) or 1.0
            deltas.sort(key=lambda item: item[1], reverse=True)
            out[int(orig_idx)] = [
                {
                    "feature": col,
                    "attribution": round(delta, 6),
                    "contribution_pct": round(delta / total_delta * 100.0, 1),
                    "method": "counterfactual_median_replacement",
                }
                for col, delta in deltas
            ]
        return out

    @staticmethod
    def _compute_normal_stats(normal_df: pd.DataFrame) -> dict[str, dict[str, float]]:
        """Compute mean, median, std, p25, and p75 for normal (inlier) records."""
        stats: dict[str, dict[str, float]] = {}
        for col in normal_df.columns:
            s = pd.to_numeric(normal_df[col], errors="coerce").dropna()
            if s.empty:
                continue
            std_val = float(s.std(ddof=1)) if len(s) > 1 else 0.0
            stats[col] = {
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "std": round(std_val, 4),
                "p25": round(float(s.quantile(0.25)), 4),
                "p75": round(float(s.quantile(0.75)), 4),
            }
        return stats

    @staticmethod
    def _detect_id_column(df: pd.DataFrame) -> str | None:
        """Return the primary identifier column name if present."""
        for col in df.columns:
            cl = str(col).lower().strip()
            if cl in ("transaction_id", "order_id", "record_id", "id") or cl.endswith("_id"):
                return str(col)
        return None

    @staticmethod
    def _detect_math_triplet(df: pd.DataFrame, numeric_cols: list[str]) -> tuple[str, str, str] | None:
        """Detect (quantity, unit_price, total) columns when present for business-rule validation."""
        qty = next((c for c in numeric_cols if any(k in c.lower() for k in ("quantity", "qty", "units"))), None)
        price = next(
            (c for c in numeric_cols if any(k in c.lower() for k in ("price_per_unit", "unit_price", "price")) and "total" not in c.lower()),
            None,
        )
        total = next(
            (c for c in numeric_cols if any(k in c.lower() for k in ("total_spent", "total_amount", "total", "revenue", "amount")) and c not in (qty, price)),
            None,
        )
        if qty and price and total:
            return (qty, price, total)
        return None

    @staticmethod
    def _score_distribution(scores: np.ndarray) -> dict[str, float]:
        """Summarize the anomaly score distribution across all evaluated rows."""
        if len(scores) == 0:
            return {}
        return {
            "min": round(float(np.min(scores)), 6),
            "p25": round(float(np.percentile(scores, 25)), 6),
            "median": round(float(np.median(scores)), 6),
            "p75": round(float(np.percentile(scores, 75)), 6),
            "p95": round(float(np.percentile(scores, 95)), 6),
            "max": round(float(np.max(scores)), 6),
            "mean": round(float(np.mean(scores)), 6),
        }

    def _build_record_explanation(
        self,
        row_index: int,
        raw_row: dict[str, Any],
        safe_row: dict[str, Any],
        numeric_row: pd.Series,
        id_col: str | None,
        score: float,
        decision_value: float,
        score_threshold: float,
        features_used: list[str],
        normal_stats: dict[str, dict[str, float]],
        contributions: list[dict[str, Any]],
        math_cols: tuple[str, str, str] | None,
    ) -> dict[str, Any]:
        """Assemble a complete, structured explanation for one flagged record."""
        record_id = safe_row.get(id_col) if id_col else f"row_{row_index}"
        original_feature_values = {f: safe_row.get(f) for f in features_used}

        # Distribution comparison
        distribution_comparison: dict[str, dict[str, Any]] = {}
        for f in features_used:
            val = float(numeric_row[f])
            st = normal_stats.get(f, {})
            mean_v = st.get("mean", val)
            std_v = st.get("std", 0.0)
            z_vs_normal = round((val - mean_v) / std_v, 2) if std_v > 0 else 0.0
            distribution_comparison[f] = {
                "value": safe_row.get(f),
                "normal_mean": mean_v,
                "normal_median": st.get("median"),
                "normal_std": std_v,
                "normal_p25": st.get("p25"),
                "normal_p75": st.get("p75"),
                "z_score_vs_normal": z_vs_normal,
                "direction": "above_normal" if val > mean_v else ("below_normal" if val < mean_v else "at_mean"),
            }

        # Business-rule validation
        rule_violations: list[str] = []
        data_quality_errors: list[str] = []

        for f in features_used:
            raw_v = raw_row.get(f)
            if raw_v is None or (isinstance(raw_v, float) and np.isnan(raw_v)):
                data_quality_errors.append(f"Missing value in '{f}' (imputed for scoring)")
            elif float(numeric_row[f]) < 0:
                data_quality_errors.append(f"Negative value in '{f}' ({numeric_row[f]})")

        if math_cols is not None:
            q_col, p_col, t_col = math_cols
            qv = raw_row.get(q_col)
            pv = raw_row.get(p_col)
            tv = raw_row.get(t_col)
            if qv is not None and pv is not None and tv is not None:
                try:
                    qf, pf, tf = float(qv), float(pv), float(tv)
                    if not (np.isnan(qf) or np.isnan(pf) or np.isnan(tf)):
                        expected = round(qf * pf, 2)
                        tol = max(0.02, 0.01 * abs(tf))
                        if abs(tf - expected) > tol:
                            rule_violations.append(
                                f"Math rule mismatch: {t_col}={tf} != {q_col}*{p_col} ({qf}*{pf}={expected})"
                            )
                except (TypeError, ValueError):
                    pass

        # Distinguish anomaly category (statistically unusual != automatically erroneous)
        if data_quality_errors:
            category = "data_quality_error"
            recommended_action = "Clean or quarantine this record: fix missing or negative numeric values."
        elif rule_violations:
            category = "business_rule_violation"
            recommended_action = "Audit against source POS/billing system to reconcile total vs quantity * unit price."
        else:
            # Valid record mathematically & type-wise: check if extreme tail operational event vs statistical combo
            max_abs_z = max((abs(d["z_score_vs_normal"]) for d in distribution_comparison.values()), default=0.0)
            if max_abs_z >= 3.0:
                category = "potential_operational_irregularity"
                recommended_action = (
                    "Verify whether this reflects a legitimate bulk order, VIP purchase, or pricing tier "
                    "before excluding it from analysis."
                )
            else:
                category = "statistical_anomaly"
                recommended_action = (
                    "Valid transaction with an unusual combination of feature values; retain unless domain review "
                    "confirms an operational issue."
                )

        top_drivers = [c["feature"] for c in contributions[:2]]
        driver_parts = []
        for c in contributions[:2]:
            fname = c["feature"]
            comp = distribution_comparison.get(fname, {})
            driver_parts.append(
                f"{fname}={comp.get('value')} (normal median={comp.get('normal_median')}, "
                f"z={comp.get('z_score_vs_normal')}, {c['contribution_pct']}% attribution via {c['method']})"
            )

        possible_reason = (
            "; ".join(data_quality_errors + rule_violations)
            if (data_quality_errors or rule_violations)
            else (
                f"Unusual feature values/combination compared to normal transactions: {'; '.join(driver_parts)}."
                if driver_parts
                else "Flagged by multivariate isolation depth."
            )
        )

        return {
            "row_index": row_index,
            "record_id": record_id,
            "id_column": id_col,
            "original_feature_values": original_feature_values,
            "anomaly_score": round(score, 6),
            "model_decision": "anomaly",
            "decision_function_value": round(decision_value, 6),
            "decision_threshold": round(score_threshold, 6),
            "contamination": float(self.contamination),
            "features_used": features_used,
            "feature_contributions": contributions,
            "top_contributing_features": top_drivers,
            "normal_distribution_comparison": distribution_comparison,
            "business_rule_validation": {
                "passed": not bool(data_quality_errors or rule_violations),
                "data_quality_errors": data_quality_errors,
                "rule_violations": rule_violations,
            },
            "anomaly_category": category,
            "possible_reason": possible_reason,
            "recommended_action": recommended_action,
        }

    @staticmethod
    def _empty_result() -> dict[str, Any]:
        """Return the stable result shape for skipped or clean inputs."""
        return {
            "anomaly_rows": [],
            "flagged_records": [],
            "anomaly_count": 0,
            "flagged_pct": 0.0,
            "anomaly_columns": [],
            "affected_metric": None,
            "has_anomaly": False,
            "anomaly_scores": [],
            "score_distribution": {},
            "decision_threshold": None,
            "contamination": 0.05,
            "features_used": [],
            "method": "skipped",
            "severity": "none",
        }

    @staticmethod
    def _json_safe_row(row: dict[str, Any]) -> dict[str, Any]:
        """Convert Pandas and NumPy scalar values into JSON-safe values."""
        safe_row: dict[str, Any] = {}
        for key, value in row.items():
            try:
                is_na = not isinstance(value, (list, tuple, dict, np.ndarray)) and bool(pd.isna(value))
            except Exception:
                is_na = False
            if is_na:
                safe_row[key] = None
            elif hasattr(value, "isoformat") and callable(getattr(value, "isoformat")):
                safe_row[key] = value.isoformat()
            elif isinstance(value, np.generic):
                safe_row[key] = value.item()
            else:
                safe_row[key] = value
        return safe_row
