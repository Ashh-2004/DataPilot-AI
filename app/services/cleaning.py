"""Automatic dataset cleaning with databroom, safety rails, and pandas fallback.

Pipeline: databroom clean -> safety checks -> deduplication & empty drop -> type inference -> report.
If databroom fails, falls back to a minimal pandas cleaner.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Safety thresholds
# ---------------------------------------------------------------------------
MAX_ROW_DROP_FRACTION = 0.20  # never silently drop >20% of rows
MIN_COLUMN_POPULATED_FRACTION = 0.50  # keep columns that are >50% populated


@dataclass
class CleaningResult:
    """Outcome of clean_dataset()."""

    cleaned_df: pd.DataFrame
    column_mapping: dict[str, str]  # raw name -> cleaned name
    report: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def clean_dataset(
    df: pd.DataFrame,
    source_name: str,
    options: dict[str, Any] | None = None,
) -> CleaningResult:
    """Clean a raw DataFrame, apply safety rules, and infer types.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame as read from the uploaded file.
    source_name : str
        Human-readable name of the source (used in log messages).
    options : dict, optional
        Optional cleaning flags: drop_duplicates, drop_negative_values,
        drop_invalid_dates, drop_missing_critical, normalize_casing, impute_nulls.

    Returns
    -------
    CleaningResult
        Contains the cleaned DataFrame, column mapping, report, and warnings.
    """
    opts = options or {}
    drop_duplicates = bool(opts.get("drop_duplicates", opts.get("deduplicate_keys", True)))
    normalize_casing = bool(opts.get("normalize_casing", True))
    drop_negative_values = bool(opts.get("drop_negative_values", True))
    drop_invalid_dates = bool(opts.get("drop_invalid_dates", True))
    drop_missing_critical = bool(opts.get("drop_missing_critical", True))
    impute_nulls = bool(opts.get("impute_nulls", False))
    flag_negatives = bool(opts.get("flag_negatives", True))
    recover_math = bool(opts.get("recover_math", True))
    fix_math_inconsistencies = bool(opts.get("fix_math_inconsistencies", False))
    drop_math_inconsistencies = bool(opts.get("drop_math_inconsistencies", False))
    missing_categorical_strategy = str(opts.get("missing_categorical_strategy", "keep_null")).lower()
    if missing_categorical_strategy not in {"keep_null", "fill_unknown", "drop"}:
        missing_categorical_strategy = "keep_null"
    missing_numeric_strategy = str(
        opts.get(
            "missing_numeric_strategy",
            "impute_median" if impute_nulls else ("drop_critical" if drop_missing_critical else "keep_null"),
        )
    ).lower()
    if missing_numeric_strategy not in {"drop_critical", "keep_null", "impute_median"}:
        missing_numeric_strategy = "drop_critical" if drop_missing_critical else "keep_null"

    warnings: list[str] = []
    audit_trail: list[dict[str, Any]] = []
    removed_rows_records: list[dict[str, Any]] = []
    row_removal_breakdown: dict[str, int] = {}
    original_shape = df.shape
    original_columns = list(df.columns)
    nulls_before = {str(k): int(v) for k, v in df.isnull().sum().to_dict().items()}
    nulls_before_total = int(sum(nulls_before.values()))
    duplicate_rows_before = int(df.duplicated().sum()) if len(df) > 1 else 0

    # --- Step 1: Attempt databroom cleaning --------------------------------
    databroom_success = False
    try:
        from databroom import Broom
        broom = Broom(df.copy())
        # Use clean_rows and standardize
        broom.clean_all()
        intermediate_df = broom.get_df()
        history = broom.get_history()
        for entry in history:
            shape_change = entry.get("shape_change", {})
            before = shape_change.get("before", ())
            after = shape_change.get("after", ())
            if before and after and before != after:
                warnings.append(f"{entry.get('function', 'databroom')}: shape {before} -> {after}")
        databroom_success = True
        audit_trail.append({
            "step": "databroom_clean",
            "action": "Standardized formatting via databroom",
            "rows_before": original_shape[0],
            "rows_after": len(intermediate_df),
            "columns_affected": original_shape[1],
            "detail": f"Shape {original_shape} -> {intermediate_df.shape}",
        })
        LOGGER.info("databroom cleaning succeeded for %s", source_name)
    except Exception as exc:
        LOGGER.debug("databroom unavailable/failed for %s (%s); using deterministic pandas cleaner", source_name, exc)
        intermediate_df = df.copy()

    # --- Step 2: Safety check on row dropping ------------------------------
    rows_dropped_so_far = len(df) - len(intermediate_df)
    if len(df) > 0 and (rows_dropped_so_far / len(df)) > MAX_ROW_DROP_FRACTION:
        LOGGER.warning(
            "Cleaning %s would drop %d/%d rows (%.0f%%); skipping row drop step",
            source_name, rows_dropped_so_far, len(df), 100 * rows_dropped_so_far / len(df),
        )
        warnings.append(
            f"Row cleaning skipped: would remove {rows_dropped_so_far}/{len(df)} rows "
            f"({100 * rows_dropped_so_far / len(df):.0f}%), exceeding the 20% safety limit."
        )
        # Restore rows from original df
        intermediate_df = df.copy()
        audit_trail.append({
            "step": "safety_row_drop_guard",
            "action": "Restored rows exceeding 20% drop threshold",
            "rows_before": original_shape[0],
            "rows_after": len(intermediate_df),
            "columns_affected": 0,
            "detail": f"Prevented dropping {rows_dropped_so_far}/{len(df)} rows",
        })

    # --- Step 3: Normalize and sanitize column names cleanly ---------------
    # Build clean snake_case column names from original df to maintain 1:1 mapping
    cleaned_col_names = []
    col_mapping: dict[str, str] = {}
    used_names: set[str] = set()

    for orig_col in original_columns:
        clean_name = _clean_column_identifier(str(orig_col))
        # Handle collision between sanitized column names
        base_name = clean_name
        counter = 2
        while clean_name in used_names:
            clean_name = f"{base_name}_{counter}"
            counter += 1
        used_names.add(clean_name)
        cleaned_col_names.append(clean_name)
        col_mapping[orig_col] = clean_name

    # Align columns from intermediate_df or original df
    if databroom_success and len(intermediate_df) == len(df) and not intermediate_df.index.equals(df.index):
        intermediate_df = intermediate_df.copy()
        intermediate_df.index = df.index
    cleaned_df = pd.DataFrame(index=intermediate_df.index)
    sparse_cols_dropped: list[str] = []
    removed_columns: list[dict[str, str]] = []
    for orig_col, clean_col in zip(original_columns, cleaned_col_names):
        # Check if databroom dropped this column
        is_dropped = False
        if databroom_success and orig_col not in intermediate_df.columns:
            # Check if an altered version exists in intermediate_df
            matched_col = None
            for cand in intermediate_df.columns:
                if _clean_column_identifier(cand) == clean_col:
                    matched_col = cand
                    break
            if matched_col is not None:
                cleaned_df[clean_col] = intermediate_df[matched_col]
            else:
                is_dropped = True
        else:
            if orig_col in intermediate_df.columns:
                cleaned_df[clean_col] = intermediate_df[orig_col]
            elif intermediate_df.index.isin(df.index).all():
                cleaned_df[clean_col] = df.loc[intermediate_df.index, orig_col]
            else:
                cleaned_df[clean_col] = df[orig_col].iloc[:len(intermediate_df)].to_numpy()

        # --- Step 4: Safety check on column dropping (>50% populated) ------
        if is_dropped:
            pop_rate = df[orig_col].notna().mean()
            if pop_rate >= MIN_COLUMN_POPULATED_FRACTION:
                # Safety guard: restore column aligned to intermediate_df rows
                if intermediate_df.index.isin(df.index).all():
                    cleaned_df[clean_col] = df.loc[intermediate_df.index, orig_col]
                else:
                    cleaned_df[clean_col] = df[orig_col].iloc[:len(intermediate_df)].to_numpy()
                warnings.append(
                    f"Column '{orig_col}' was restored (was {pop_rate:.0%} populated, "
                    f"above the 50% safety threshold)."
                )
                LOGGER.info("Restored column %s for %s (populated %.1f%%)", orig_col, source_name, pop_rate * 100)
            else:
                sparse_cols_dropped.append(str(orig_col))
                reason = (
                    "Completely empty (0% populated)"
                    if pop_rate == 0
                    else f"Sparse column ({pop_rate:.0%} populated, below {MIN_COLUMN_POPULATED_FRACTION:.0%} threshold)"
                )
                removed_columns.append({
                    "column": str(orig_col),
                    "reason": reason,
                })
                LOGGER.info("Dropped sparse column %s for %s (populated %.1f%%)", orig_col, source_name, pop_rate * 100)

    if sparse_cols_dropped:
        audit_trail.append({
            "step": "drop_sparse_columns",
            "action": f"Removed {len(sparse_cols_dropped)} sparse column(s)",
            "rows_before": len(cleaned_df),
            "rows_after": len(cleaned_df),
            "columns_affected": len(sparse_cols_dropped),
            "detail": ", ".join(sparse_cols_dropped),
        })

    # --- Step 5: Post-clean row & whitespace hygiene -----------------------
    # Strip whitespace from text columns; convert whitespace-only & placeholder strings to None
    _NULL_TOKENS = {
        "", "na", "n/a", "null", "none", "nan", "unknown", "error", "err",
        "missing", "nil", "undefined", "tbd", "?", "-", "--",
    }
    text_cols_stripped = list(cleaned_df.select_dtypes(include=["object", "string"]).columns)
    ws_cells_changed = 0
    placeholders_replaced = 0
    ws_cols_changed: list[str] = []
    for col in text_cols_stripped:
        col_changed = 0
        new_vals = []
        for x in cleaned_df[col]:
            if isinstance(x, str):
                stripped = re.sub(r"\s+", " ", x.strip())
                lower_tok = stripped.lower()
                if lower_tok in _NULL_TOKENS:
                    cleaned_val = None
                    if stripped != "":
                        placeholders_replaced += 1
                else:
                    cleaned_val = stripped
                if cleaned_val != x:
                    col_changed += 1
                new_vals.append(cleaned_val)
            else:
                new_vals.append(x)
        if col_changed > 0:
            cleaned_df[col] = new_vals
            ws_cells_changed += col_changed
            ws_cols_changed.append(col)
    if ws_cells_changed > 0:
        audit_trail.append({
            "step": "whitespace_trim",
            "action": f"Trimmed whitespace & normalized {placeholders_replaced} placeholder(s) in {ws_cells_changed} cell(s)",
            "rows_before": len(cleaned_df),
            "rows_after": len(cleaned_df),
            "columns_affected": len(ws_cols_changed),
            "cells_modified": ws_cells_changed,
            "placeholders_replaced": placeholders_replaced,
            "detail": ", ".join(ws_cols_changed[:10]),
        })

    # Normalize casing & equivalent labels for categorical dimensions (without destroying meaning)
    casing_cells_changed = 0
    casing_cols_changed: list[str] = []
    known_lower_categoricals = {"region", "payment_method", "status", "city", "category"}
    if normalize_casing:
        for col in list(cleaned_df.select_dtypes(include=["object", "string"]).columns):
            col_lower = str(col).lower()
            if _is_identifier_column_name(col_lower) or any(k in col_lower for k in ("date", "time", "timestamp", "created", "updated")):
                continue
            non_null = [v for v in cleaned_df[col] if isinstance(v, str) and v]
            if not non_null:
                continue
            is_known_lower = col_lower in known_lower_categoricals
            distinct_ratio = len(set(non_null)) / max(1, len(non_null))
            is_general_categorical = len(set(non_null)) <= 50 and distinct_ratio <= 0.25
            if not is_known_lower and not is_general_categorical:
                continue

            col_changed = 0
            new_vals = []
            if is_known_lower:
                for x in cleaned_df[col]:
                    if isinstance(x, str):
                        normalized = x.lower()
                        if normalized != x:
                            col_changed += 1
                        new_vals.append(normalized)
                    else:
                        new_vals.append(x)
            else:
                # Canonicalize equivalent labels (e.g. "coffee" / "COFFEE" / "Coffee", "in-store" / "In Store")
                canonical_map = _build_categorical_canonical_map(non_null)
                for x in cleaned_df[col]:
                    if isinstance(x, str):
                        normalized = canonical_map.get(x, x)
                        if normalized != x:
                            col_changed += 1
                        new_vals.append(normalized)
                    else:
                        new_vals.append(x)
            if col_changed > 0:
                cleaned_df[col] = new_vals
                casing_cells_changed += col_changed
                casing_cols_changed.append(col)
        if casing_cells_changed > 0:
            audit_trail.append({
                "step": "categorical_casing_normalization",
                "action": f"Standardized categorical labels & casing in {casing_cells_changed} cell(s)",
                "rows_before": len(cleaned_df),
                "rows_after": len(cleaned_df),
                "columns_affected": len(casing_cols_changed),
                "cells_modified": casing_cells_changed,
                "detail": ", ".join(casing_cols_changed[:10]),
            })

    def _record_removed(
        mask: pd.Series,
        reason: str | list[str],
        step_name: str,
        action_label: str,
    ) -> None:
        nonlocal cleaned_df
        if not mask.any():
            return
        pre_n = len(cleaned_df)
        dropped_slice = cleaned_df.loc[mask].copy()
        dropped_obj = dropped_slice.astype(object).where(pd.notna(dropped_slice), None)
        row_positions = [i for i, selected in enumerate(mask.to_numpy(dtype=bool)) if selected]
        for row_dict, position in zip(dropped_obj.to_dict(orient="records"), row_positions):
            row_reason = reason[position] if isinstance(reason, list) else reason
            if row_reason:
                row_removal_breakdown[row_reason] = row_removal_breakdown.get(row_reason, 0) + 1
            if len(removed_rows_records) >= 50:
                continue
            clean_row: dict[str, Any] = {}
            for rk, rv in row_dict.items():
                if hasattr(rv, "isoformat") and callable(getattr(rv, "isoformat")):
                    clean_row[str(rk)] = rv.isoformat()
                elif hasattr(rv, "item") and callable(getattr(rv, "item")):
                    try:
                        clean_row[str(rk)] = rv.item()
                    except Exception:
                        clean_row[str(rk)] = rv
                else:
                    clean_row[str(rk)] = rv
            clean_row["removal_reason"] = row_reason
            removed_rows_records.append(clean_row)

        cleaned_df = cleaned_df.loc[~mask].reset_index(drop=True)
        n_dropped = pre_n - len(cleaned_df)
        if n_dropped > 0:
            detail_reason = reason if isinstance(reason, str) else f"{step_name} ({n_dropped} rows)"
            audit_trail.append({
                "step": step_name,
                "action": action_label,
                "rows_before": pre_n,
                "rows_after": len(cleaned_df),
                "columns_affected": 0,
                "detail": f"Removed {n_dropped} row(s): {detail_reason}",
            })

    # Drop completely empty rows (all null or whitespace)
    empty_mask = cleaned_df.isna().all(axis=1)
    empty_rows_removed = int(empty_mask.sum())
    _record_removed(empty_mask, "Completely empty row", "drop_empty_rows", "Removed completely empty rows")

    # Defer duplicate removal until domain validation has discarded invalid rows.
    duplicates_removed = 0

    # Drop completely empty columns
    empty_cols_dropped = []
    for col in list(cleaned_df.columns):
        if cleaned_df[col].dropna().empty:
            cleaned_df.drop(columns=[col], inplace=True)
            empty_cols_dropped.append(col)
            removed_columns.append({
                "column": str(col),
                "reason": "Completely empty (100% missing values)",
            })
    if empty_cols_dropped:
        audit_trail.append({
            "step": "drop_empty_columns",
            "action": "Removed 100% empty columns",
            "rows_before": len(cleaned_df),
            "rows_after": len(cleaned_df),
            "columns_affected": len(empty_cols_dropped),
            "detail": ", ".join(empty_cols_dropped),
        })

    # --- Step 6: Post-clean type inference ---------------------------------
    cleaned_df, type_conversions = _infer_types_with_audit(cleaned_df)
    if type_conversions:
        audit_trail.append({
            "step": "type_inference",
            "action": "Inferred native boolean, datetime, and numeric types",
            "rows_before": len(cleaned_df),
            "rows_after": len(cleaned_df),
            "columns_affected": len(type_conversions),
            "detail": "; ".join(f"{tc['column']}: {tc['from_type']} -> {tc['to_type']}" for tc in type_conversions[:10]),
        })

    # --- Step 6a: Parse date-like fields and remove invalid/future rows ------
    date_col_keywords = ("date", "time", "timestamp", "created_at", "updated_at")
    date_columns = [
        col for col in cleaned_df.columns
        if pd.api.types.is_datetime64_any_dtype(cleaned_df[col])
        or any(k in str(col).lower() for k in date_col_keywords)
    ]
    date_columns_parsed: list[str] = []
    for col in date_columns:
        if not pd.api.types.is_datetime64_any_dtype(cleaned_df[col]):
            date_columns_parsed.append(str(col))
        parsed_dt = pd.to_datetime(cleaned_df[col], errors="coerce", format="mixed", utc=True)
        if drop_invalid_dates and len(cleaned_df) > 0:
            invalid_mask = parsed_dt.isna() | (parsed_dt > pd.Timestamp.now(tz="UTC"))
            if invalid_mask.any():
                _record_removed(
                    invalid_mask,
                    f"Future/invalid {col}",
                    "drop_invalid_dates",
                    f"Removed rows with invalid or future '{col}'",
                )
        cleaned_df[col] = pd.to_datetime(
            cleaned_df[col], errors="coerce", format="mixed", utc=True
        )
    if date_columns_parsed:
        audit_trail.append({
            "step": "date_parsing",
            "action": "Parsed date and timestamp columns",
            "rows_before": len(cleaned_df),
            "rows_after": len(cleaned_df),
            "columns_affected": len(date_columns_parsed),
            "detail": ", ".join(date_columns_parsed[:10]),
        })

    # --- Step 6b: Coerce business metrics and enforce non-negative values ---
    _NON_NEGATIVE_KEYWORDS = (
        "quantity", "qty", "unit_price", "price", "unit_cost", "cost",
        "revenue", "amount", "total", "stock", "discount",
    )
    metric_columns = [
        col for col in cleaned_df.columns
        if not _is_identifier_column_name(str(col).lower())
        and any(k in str(col).lower() for k in _NON_NEGATIVE_KEYWORDS)
    ]
    numeric_columns_coerced: list[str] = []
    for col in metric_columns:
        source_values = cleaned_df[col]
        if not pd.api.types.is_numeric_dtype(source_values):
            numeric_columns_coerced.append(str(col))
        if pd.api.types.is_object_dtype(source_values) or pd.api.types.is_string_dtype(source_values):
            source_values = (
                source_values.astype("string")
                .str.replace(r"[$€£₹¥,\s]", "", regex=True)
            )
        coerced = pd.to_numeric(source_values, errors="coerce")
        cleaned_df[col] = _cast_integer_if_whole(col, coerced)
    if numeric_columns_coerced:
        audit_trail.append({
            "step": "business_metric_coercion",
            "action": "Coerced business metric columns to numeric values",
            "rows_before": len(cleaned_df),
            "rows_after": len(cleaned_df),
            "columns_affected": len(numeric_columns_coerced),
            "detail": ", ".join(numeric_columns_coerced[:10]),
        })

    # --- Step 6b.5: Mathematical relationship recovery & validation --------
    math_validations: list[dict[str, Any]] = []
    if len(cleaned_df) > 0:
        math_validations, math_inconsistent_mask = _detect_and_validate_math_relationships(
            cleaned_df,
            recover_math=recover_math,
            fix_inconsistencies=fix_math_inconsistencies,
            audit_trail=audit_trail,
        )
        if drop_math_inconsistencies and math_inconsistent_mask is not None and math_inconsistent_mask.any():
            _record_removed(
                math_inconsistent_mask,
                "Mathematical inconsistency (total != quantity * unit_price)",
                "drop_math_inconsistencies",
                "Removed rows with mathematical inconsistencies",
            )

    if drop_negative_values and len(cleaned_df) > 0 and metric_columns:
        negative_columns_by_row: list[list[str]] = [[] for _ in range(len(cleaned_df))]
        for col in metric_columns:
            negative_mask = cleaned_df[col].notna() & (cleaned_df[col] < 0)
            for position in range(len(cleaned_df)):
                if bool(negative_mask.iloc[position]):
                    negative_columns_by_row[position].append(str(col))
        negative_mask = pd.Series(
            [bool(columns) for columns in negative_columns_by_row],
            index=cleaned_df.index,
        )
        if negative_mask.any():
            negative_reasons = [
                f"Negative {'/'.join(columns)}" if columns else ""
                for columns in negative_columns_by_row
            ]
            _record_removed(
                negative_mask,
                negative_reasons,
                "drop_negative_values",
                "Removed rows with negative business values",
            )

    # --- Step 6c: Missing critical values removal (never drops categoricals by default) ---
    id_columns = [
        c for c in cleaned_df.columns
        if _is_identifier_column_name(str(c).lower())
    ]
    if len(cleaned_df) > 0 and missing_numeric_strategy == "drop_critical" and drop_missing_critical:
        critical_cols = id_columns + metric_columns
        if critical_cols:
            missing_values = cleaned_df[critical_cols].isna()
            missing_mask = missing_values.any(axis=1)
            if missing_mask.any():
                missing_reasons: list[str] = []
                for row_position in range(len(cleaned_df)):
                    missing = [
                        str(col)
                        for col in critical_cols
                        if bool(missing_values.iloc[row_position][col])
                    ]
                    missing_ids = [col for col in missing if col in id_columns]
                    reason_columns = missing_ids or [col for col in missing if col in metric_columns]
                    missing_reasons.append(f"Missing {'/'.join(reason_columns)}" if reason_columns else "")
                _record_removed(
                    missing_mask,
                    missing_reasons,
                    "drop_missing_critical",
                    f"Removed rows with missing critical values ({', '.join(critical_cols[:5])})",
                )
    elif len(cleaned_df) > 0 and drop_missing_critical and id_columns:
        # Even when keeping missing numerics, drop rows missing primary IDs if drop_missing_critical is True
        id_missing_mask = cleaned_df[id_columns].isna().any(axis=1)
        if id_missing_mask.any():
            _record_removed(
                id_missing_mask,
                "Missing identifier",
                "drop_missing_critical",
                "Removed rows with missing identifier values",
            )

    # Configurable missing categorical strategy
    if len(cleaned_df) > 0:
        cat_cols = [
            c for c in cleaned_df.columns
            if c not in id_columns
            and c not in metric_columns
            and c not in date_columns
            and (pd.api.types.is_object_dtype(cleaned_df[c]) or pd.api.types.is_string_dtype(cleaned_df[c]))
        ]
        if missing_categorical_strategy == "fill_unknown" and cat_cols:
            filled_cat_cells = 0
            filled_cat_cols: list[str] = []
            for c in cat_cols:
                na_cnt = int(cleaned_df[c].isna().sum())
                if na_cnt > 0:
                    cleaned_df[c] = cleaned_df[c].fillna("Unknown")
                    filled_cat_cells += na_cnt
                    filled_cat_cols.append(str(c))
            if filled_cat_cells > 0:
                audit_trail.append({
                    "step": "fill_unknown_categoricals",
                    "action": f"Replaced {filled_cat_cells} missing categorical value(s) with 'Unknown'",
                    "rows_before": len(cleaned_df),
                    "rows_after": len(cleaned_df),
                    "columns_affected": len(filled_cat_cols),
                    "cells_modified": filled_cat_cells,
                    "detail": ", ".join(filled_cat_cols[:10]),
                })
        elif missing_categorical_strategy == "drop" and cat_cols:
            cat_missing_mask = cleaned_df[cat_cols].isna().any(axis=1)
            if cat_missing_mask.any():
                _record_removed(
                    cat_missing_mask,
                    "Missing categorical value",
                    "drop_missing_categoricals",
                    "Removed rows with missing categorical values",
                )

    # Remove duplicates after validation so the first remaining occurrence is valid.
    if drop_duplicates:
        id_columns = [
            col for col in cleaned_df.columns
            if str(col).lower() == "id" or str(col).lower().endswith("_id")
        ]
        entity_tokens = set()
        for token in _clean_column_identifier(source_name).split("_"):
            entity_tokens.add(token)
            if token.endswith("s") and len(token) > 3:
                entity_tokens.add(token[:-1])
        preferred_keys = [
            col for col in id_columns
            if str(col).lower() == "id"
            or str(col).lower().removesuffix("_id") in entity_tokens
        ]
        pk_col = preferred_keys[0] if preferred_keys else None
        if pk_col is None:
            eligible_keys = [
                (float(cleaned_df[col].dropna().nunique() / max(1, cleaned_df[col].notna().sum())), col)
                for col in id_columns
                if cleaned_df[col].notna().sum() > 0
                and cleaned_df[col].dropna().nunique() / cleaned_df[col].notna().sum() >= 0.5
            ]
            if eligible_keys:
                pk_col = max(eligible_keys, key=lambda item: item[0])[1]
        if pk_col is not None and len(cleaned_df) > 1:
            pk_dup_mask = cleaned_df[pk_col].notna() & cleaned_df.duplicated(subset=[pk_col], keep="first")
            duplicates_removed += int(pk_dup_mask.sum())
            _record_removed(
                pk_dup_mask,
                f"Duplicate {pk_col}",
                "deduplicate_primary_key",
                f"Deduplicated primary key '{pk_col}'",
            )

        exact_dup_mask = cleaned_df.duplicated(keep="first") if len(cleaned_df) > 1 else pd.Series(False, index=cleaned_df.index)
        if exact_dup_mask.any():
            duplicates_removed += int(exact_dup_mask.sum())
            _record_removed(
                exact_dup_mask,
                "Exact duplicate row",
                "drop_duplicates",
                "Removed exact duplicate rows",
            )
        elif databroom_success and duplicates_removed == 0 and df.duplicated().any():
            prior_dups = int(df.duplicated().sum())
            duplicates_removed += prior_dups
            audit_trail.append({
                "step": "drop_duplicates",
                "action": "Removed exact duplicate rows",
                "rows_before": len(cleaned_df) + prior_dups,
                "rows_after": len(cleaned_df),
                "columns_affected": len(cleaned_df.columns),
                "detail": f"Removed {prior_dups} exact duplicate row(s) during cleaning",
            })

    # --- Step 6d: Missing value imputation (when enabled) & negative flagging
    imputed_cells = 0
    imputed_cols: list[str] = []
    if (impute_nulls or missing_numeric_strategy == "impute_median") and len(cleaned_df) > 0:
        for col in cleaned_df.columns:
            if col in id_columns:
                continue
            if pd.api.types.is_numeric_dtype(cleaned_df[col]) and not pd.api.types.is_bool_dtype(cleaned_df[col]):
                null_cnt = int(cleaned_df[col].isna().sum())
                if 0 < null_cnt < len(cleaned_df):
                    med = cleaned_df[col].median()
                    if pd.notna(med):
                        if pd.api.types.is_integer_dtype(cleaned_df[col]):
                            cleaned_df[col] = cleaned_df[col].fillna(int(round(float(med))))
                        else:
                            cleaned_df[col] = cleaned_df[col].fillna(med)
                        imputed_cells += null_cnt
                        imputed_cols.append(col)
        if imputed_cells > 0:
            audit_trail.append({
                "step": "missing_value_imputation",
                "action": f"Imputed {imputed_cells} missing numeric value(s) with column median",
                "rows_before": len(cleaned_df),
                "rows_after": len(cleaned_df),
                "columns_affected": len(imputed_cols),
                "cells_modified": imputed_cells,
                "detail": ", ".join(imputed_cols[:10]),
            })

    if flag_negatives and len(cleaned_df) > 0:
        neg_summary: list[str] = []
        for col in cleaned_df.columns:
            if any(k in str(col).lower() for k in FINANCIAL_QTY_KEYWORDS):
                if pd.api.types.is_numeric_dtype(cleaned_df[col]) and not pd.api.types.is_bool_dtype(cleaned_df[col]):
                    neg_cnt = int((cleaned_df[col] < 0).sum())
                    if neg_cnt > 0:
                        neg_summary.append(f"{col} ({neg_cnt})")
        if neg_summary:
            warnings.append(f"Negative values detected in: {', '.join(neg_summary)}.")

    # --- Step 7: Metrics & Report ------------------------------------------
    nulls_after = {str(k): int(v) for k, v in cleaned_df.isnull().sum().to_dict().items()}
    nulls_after_total = int(sum(nulls_after.values()))
    raw_score, raw_issues = compute_quality_score_and_issues(df)
    clean_score, clean_issues = compute_quality_score_and_issues(cleaned_df)

    invalid_values_before = _count_invalid_values(df, placeholders_replaced=placeholders_replaced)
    invalid_values_after = _count_invalid_values(cleaned_df, placeholders_replaced=0)

    all_issues = raw_issues if raw_issues else clean_issues
    suggestions = list(dict.fromkeys(
        str(iss["suggestion"]) for iss in all_issues if iss.get("suggestion")
    ))

    renamed_cols = {k: v for k, v in col_mapping.items() if k != v}
    if renamed_cols:
        audit_trail.append({
            "step": "column_name_sanitization",
            "action": "Normalized column names to snake_case",
            "rows_before": original_shape[0],
            "rows_after": len(cleaned_df),
            "columns_affected": len(renamed_cols),
            "detail": f"Renamed {len(renamed_cols)} column(s)",
        })

    report: dict[str, Any] = {
        "source_name": source_name,
        "rows_before": original_shape[0],
        "rows_after": len(cleaned_df),
        "rows_removed": max(0, original_shape[0] - len(cleaned_df)),
        "row_removal_breakdown": row_removal_breakdown,
        "columns_before": original_shape[1],
        "columns_after": len(cleaned_df.columns),
        "duplicates_removed": duplicates_removed,
        "duplicate_rows_before": duplicate_rows_before,
        "empty_rows_removed": empty_rows_removed,
        "empty_columns_dropped": empty_cols_dropped,
        "removed_columns": removed_columns,
        "nulls_per_column_before": nulls_before,
        "nulls_per_column_after": nulls_after,
        "nulls_before_total": nulls_before_total,
        "nulls_after_total": nulls_after_total,
        "placeholders_replaced": placeholders_replaced,
        "invalid_values_before": invalid_values_before,
        "invalid_values_after": invalid_values_after,
        "math_validations": math_validations,
        "columns_renamed": renamed_cols,
        "type_conversions": type_conversions,
        "operations": _describe_operations(databroom_success, warnings),
        "audit_trail": audit_trail,
        "removed_rows": removed_rows_records,
        "raw_score": raw_score,
        "clean_score": clean_score,
        "score_delta": clean_score - raw_score,
        "quality_score": clean_score,  # backward compatibility
        "issues": all_issues,
        "clean_issues": clean_issues,
        "remaining_quality_issues": clean_issues,
        "suggestions": suggestions,
        "raw_vs_clean": {
            "rows_before": original_shape[0],
            "rows_after": len(cleaned_df),
            "rows_removed": max(0, original_shape[0] - len(cleaned_df)),
            "row_removal_breakdown": row_removal_breakdown,
            "columns_before": original_shape[1],
            "columns_after": len(cleaned_df.columns),
            "columns_dropped": max(0, original_shape[1] - len(cleaned_df.columns)),
            "duplicates_removed": duplicates_removed,
            "nulls_before": nulls_before_total,
            "nulls_after": nulls_after_total,
            "invalid_values_before": invalid_values_before,
            "invalid_values_after": invalid_values_after,
            "raw_score": raw_score,
            "clean_score": clean_score,
            "score_delta": clean_score - raw_score,
        },
    }

    return CleaningResult(
        cleaned_df=cleaned_df,
        column_mapping=col_mapping,
        report=report,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Fallback cleaner
# ---------------------------------------------------------------------------

def _pandas_fallback_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Minimal pandas cleaning when databroom is bypassed or fails."""
    result = df.copy()
    for col in result.select_dtypes(include=["object", "string"]).columns:
        result[col] = result[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    result.columns = [_clean_column_identifier(str(c)) for c in result.columns]
    result = result.dropna(how="all").reset_index(drop=True)
    result = result.dropna(axis=1, how="all")
    result = result.drop_duplicates().reset_index(drop=True)
    return result


# ---------------------------------------------------------------------------
# Type inference
# ---------------------------------------------------------------------------

_BOOL_MAP = {
    "true": True, "false": False, "yes": True, "no": False,
    "1": True, "0": False, "t": True, "f": False, "y": True, "n": False,
}

_CURRENCY_RE = re.compile(r"^-?[\$€£₹¥]?\s*[\d,]+\.?\d*$")


def _is_identifier_column_name(col_lower: str) -> bool:
    """Return True if column name indicates an identifier that must remain VARCHAR/string."""
    return (
        col_lower == "id"
        or col_lower.endswith(("_id", "_key", "_code"))
        or col_lower in {"orderid", "customerid", "productid", "userid", "recordid", "transactionid"}
    )


def _cast_integer_if_whole(col: Any, series: pd.Series) -> pd.Series:
    """Cast a numeric series to nullable Int64 when all finite values are whole integers and column is integer-like."""
    col_lower = str(col).lower()
    int_keywords = ("quantity", "qty", "units", "count", "age", "year")
    non_null = series.dropna()
    if non_null.empty:
        return series
    if any(k in col_lower for k in int_keywords) and (non_null % 1 == 0).all():
        try:
            return series.astype("Int64")
        except Exception:
            return series
    return series


def _build_categorical_canonical_map(values: list[str]) -> dict[str, str]:
    """Map case/whitespace/punctuation variants of categorical labels to a canonical label."""
    groups: dict[str, list[str]] = {}
    for val in values:
        key = re.sub(r"[\s_\-]+", " ", val.strip()).lower()
        groups.setdefault(key, []).append(val)

    mapping: dict[str, str] = {}
    for _key, variants in groups.items():
        counts: dict[str, int] = {}
        for v in variants:
            counts[v] = counts.get(v, 0) + 1

        def _rank(item: tuple[str, int]) -> tuple[int, int, str]:
            label, cnt = item
            is_mixed = 1 if (not label.isupper() and not label.islower()) else 0
            return (is_mixed, cnt, label)

        best = max(counts.items(), key=_rank)[0]
        if best.isupper() or best.islower():
            best = best.title()
        for v in set(variants):
            mapping[v] = best
    return mapping


def _detect_and_validate_math_relationships(
    df: pd.DataFrame,
    recover_math: bool = True,
    fix_inconsistencies: bool = False,
    audit_trail: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], pd.Series | None]:
    """Detect multiplicative relationships (total = quantity * unit_price), recover missing values, and validate."""
    numeric_cols = [
        c for c in df.columns
        if not _is_identifier_column_name(str(c).lower())
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]
    if len(numeric_cols) < 3:
        return [], None

    qty_candidates = [c for c in numeric_cols if any(k in str(c).lower() for k in ("quantity", "qty", "units"))]
    price_candidates = [
        c for c in numeric_cols
        if any(k in str(c).lower() for k in ("price_per_unit", "unit_price", "price", "unit_cost", "rate"))
        and "total" not in str(c).lower()
    ]
    total_candidates = [
        c for c in numeric_cols
        if any(k in str(c).lower() for k in ("total_spent", "total_amount", "total_price", "total_cost", "total", "revenue", "amount", "sales"))
        and c not in qty_candidates
        and c not in price_candidates
    ]

    if not (qty_candidates and price_candidates and total_candidates):
        return [], None

    validations: list[dict[str, Any]] = []
    combined_inconsistent: pd.Series | None = None

    for qty_col in qty_candidates[:1]:
        for price_col in price_candidates[:1]:
            for total_col in total_candidates[:1]:
                q = pd.to_numeric(df[qty_col], errors="coerce")
                p = pd.to_numeric(df[price_col], errors="coerce")
                t = pd.to_numeric(df[total_col], errors="coerce")

                both_valid = q.notna() & p.notna() & t.notna() & (q >= 0) & (p >= 0) & (t >= 0)
                if both_valid.sum() >= 3:
                    tol = (t[both_valid].abs() * 0.01).clip(lower=0.02)
                    match_rate = float(((t[both_valid] - (q[both_valid] * p[both_valid])).abs() <= tol).mean())
                    if match_rate < 0.5:
                        continue

                recovered_count = 0
                if recover_math:
                    m_total = t.isna() & q.notna() & p.notna() & (q >= 0) & (p >= 0)
                    if m_total.any():
                        t = t.copy()
                        t.loc[m_total] = (q.loc[m_total] * p.loc[m_total]).round(2)
                        df[total_col] = t
                        recovered_count += int(m_total.sum())

                    m_price = p.isna() & t.notna() & q.notna() & (t >= 0) & (q > 0)
                    if m_price.any():
                        p = p.copy()
                        p.loc[m_price] = (t.loc[m_price] / q.loc[m_price]).round(2)
                        df[price_col] = p
                        recovered_count += int(m_price.sum())

                    m_qty = q.isna() & t.notna() & p.notna() & (t >= 0) & (p > 0)
                    if m_qty.any():
                        cand = t.loc[m_qty] / p.loc[m_qty]
                        is_whole = (cand - cand.round()).abs() < 1e-3
                        q_float = q.astype("float64").copy()
                        is_int_col = pd.api.types.is_integer_dtype(df[qty_col])
                        valid_idx = cand[is_whole].index if is_int_col else cand.index
                        if len(valid_idx) > 0:
                            q_float.loc[valid_idx] = cand.loc[valid_idx].round(0 if is_int_col else 4)
                            df[qty_col] = _cast_integer_if_whole(qty_col, q_float)
                            q = pd.to_numeric(df[qty_col], errors="coerce")
                            recovered_count += int(len(valid_idx))

                all_three = q.notna() & p.notna() & t.notna()
                tol_all = (t.abs() * 0.01).clip(lower=0.02)
                inconsistent_mask = all_three & ((t - (q * p)).abs() > tol_all)
                inconsistent_before = int(inconsistent_mask.sum())

                if fix_inconsistencies and inconsistent_before > 0:
                    t_fixed = t.copy()
                    t_fixed.loc[inconsistent_mask] = (q.loc[inconsistent_mask] * p.loc[inconsistent_mask]).round(2)
                    df[total_col] = t_fixed
                    inconsistent_mask = pd.Series(False, index=df.index)

                inconsistent_after = int(inconsistent_mask.sum())
                validations.append({
                    "rule": f"{total_col} = {qty_col} * {price_col}",
                    "values_recovered": recovered_count,
                    "inconsistencies_before": inconsistent_before,
                    "inconsistencies_after": inconsistent_after,
                })
                if audit_trail is not None and (recovered_count > 0 or inconsistent_before > 0):
                    audit_trail.append({
                        "step": "math_relationship_validation",
                        "action": f"Validated {total_col} = {qty_col} * {price_col} (recovered {recovered_count}, inconsistent {inconsistent_before})",
                        "rows_before": len(df),
                        "rows_after": len(df),
                        "columns_affected": 3,
                        "cells_modified": recovered_count,
                        "detail": f"recovered={recovered_count}, inconsistencies_before={inconsistent_before}, inconsistencies_after={inconsistent_after}",
                    })
                if inconsistent_mask.any():
                    combined_inconsistent = (
                        inconsistent_mask if combined_inconsistent is None else (combined_inconsistent | inconsistent_mask)
                    )

    return validations, combined_inconsistent


def _count_invalid_values(df: pd.DataFrame, placeholders_replaced: int = 0) -> int:
    """Count invalid dates and negative values in financial/quantity columns, plus replaced placeholders."""
    count = int(placeholders_replaced)
    if df.empty:
        return count
    for col in df.columns:
        col_lower = str(col).lower()
        if any(k in col_lower for k in ("date", "time", "created", "updated", "joined", "timestamp")):
            s = df[col].dropna()
            if not s.empty and not pd.api.types.is_datetime64_any_dtype(s):
                parsed = pd.to_datetime(s.astype(str), errors="coerce", format="mixed")
                count += int(parsed.isna().sum())
        if any(k in col_lower for k in FINANCIAL_QTY_KEYWORDS) and not _is_identifier_column_name(col_lower):
            if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                count += int((df[col] < 0).sum())
    return count


def _infer_types(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date-like columns, numeric strings with currency/commas, and booleans."""
    converted, _ = _infer_types_with_audit(df)
    return converted


def _infer_types_with_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Parse date-like columns, numeric strings with currency/commas, and booleans, returning conversion audit."""
    result = df.copy()
    conversions: list[dict[str, str]] = []
    for col in result.columns:
        col_lower = str(col).lower()
        if _is_identifier_column_name(col_lower):
            if pd.api.types.is_object_dtype(result[col]) or pd.api.types.is_string_dtype(result[col]):
                continue
        if result[col].dtype == object or pd.api.types.is_string_dtype(result[col]):
            non_null = result[col].dropna()
            if non_null.empty:
                continue

            orig_dtype = str(result[col].dtype)

            # Boolean detection
            lowered = non_null.astype(str).str.strip().str.lower()
            if len(lowered) > 0 and lowered.isin(_BOOL_MAP.keys()).all():
                result[col] = result[col].astype(str).str.strip().str.lower().map(_BOOL_MAP)
                conversions.append({"column": str(col), "from_type": orig_dtype, "to_type": "bool"})
                continue

            # Date detection (try sample first)
            sample = non_null.head(20)
            try:
                parsed = pd.to_datetime(sample, format="mixed", errors="coerce")
                if parsed.notna().sum() >= len(sample) * 0.8:
                    result[col] = pd.to_datetime(result[col], format="mixed", errors="coerce")
                    conversions.append({"column": str(col), "from_type": orig_dtype, "to_type": "datetime64"})
                    continue
            except Exception:
                pass

            # Numeric strings with commas or currency symbols
            stripped = non_null.astype(str).str.strip()
            currency_match = stripped.apply(lambda x: bool(_CURRENCY_RE.match(x)))
            if currency_match.mean() > 0.8:
                cleaned_numeric = (
                    result[col].astype(str)
                    .str.replace(r"[\$€£₹¥,\s]", "", regex=True)
                )
                coerced = pd.to_numeric(cleaned_numeric, errors="coerce")
                result[col] = _cast_integer_if_whole(col, coerced)
                conversions.append({"column": str(col), "from_type": orig_dtype, "to_type": str(result[col].dtype)})
                continue
    return result, conversions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_column_identifier(name: str) -> str:
    """Normalize a column name into clean snake_case identifier."""
    s = str(name).strip()
    s = re.sub(r"[^\w\s]", "_", s)
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"_+", "_", s)
    s = s.strip("_").lower()
    if not s or s[0].isdigit():
        s = f"col_{s}" if s else "col"
    return s


def sanitize_table_name(filename: str, existing_tables: list[str] | None = None) -> str:
    """Derive a clean, collision-free DuckDB table name from a filename.

    Rules:
    - Lowercase snake_case, no spaces or special characters.
    - Must not start with a digit.
    - Handles collisions by appending _2, _3, etc.
    """
    stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    stem = re.sub(r"[^\w\s]", "_", stem)
    stem = re.sub(r"\s+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_").lower()
    if not stem or stem[0].isdigit():
        stem = f"tbl_{stem}" if stem else "uploaded_table"

    name = stem
    if existing_tables:
        base = name
        counter = 2
        while name in existing_tables or f"{name}__raw" in existing_tables:
            name = f"{base}_{counter}"
            counter += 1

    return name


FINANCIAL_QTY_KEYWORDS = ("amount", "price", "qty", "quantity", "cost", "total", "sales", "revenue", "units", "balance")


def compute_quality_score_and_issues(df: pd.DataFrame) -> tuple[int, list[dict[str, Any]]]:
    """Compute documented data quality score (0-100) and list of detected issues.

    Scoring weights (no free points for column naming):
    - Completeness (non-null cell ratio): 25 pts
    - Duplicate rate: 20 pts
    - Invalid dates (strings that failed date parsing): 15 pts
    - Numeric columns stored as text: 15 pts
    - Empty and constant columns: 15 pts
    - Negative values in amount/price/qty columns: 10 pts
    """
    if df.empty:
        return 0, [{
            "severity": "high",
            "column": None,
            "description": "Dataset is completely empty.",
            "suggestion": "Upload a non-empty CSV/JSON/Excel/Parquet file.",
        }]

    issues: list[dict[str, Any]] = []
    total_rows = len(df)
    total_cols = len(df.columns)

    # 1. Completeness (25 pts)
    non_null_ratio = float(df.notna().mean().mean()) if total_cols > 0 else 0.0
    completeness_score = non_null_ratio * 25.0

    for col in df.columns:
        col_null_pct = float(df[col].isnull().mean() * 100)
        if col_null_pct > 10.0 and col_null_pct < 100.0:
            severity = "high" if col_null_pct >= 50.0 else "medium"
            issues.append({
                "severity": severity,
                "column": str(col),
                "description": f"Column '{col}' has {col_null_pct:.1f}% missing values.",
                "suggestion": "Impute missing values or remove sparse rows.",
            })

    # 2. Duplicate Rate (20 pts)
    dupe_count = int(df.duplicated().sum())
    dupe_rate = (dupe_count / total_rows) if total_rows > 0 else 0.0
    duplicate_score = (1.0 - dupe_rate) * 20.0

    if dupe_count > 0:
        issues.append({
            "severity": "medium",
            "column": None,
            "description": f"Found {dupe_count} duplicate row(s) ({dupe_rate:.1%} of dataset).",
            "suggestion": "Deduplicate rows to prevent skewed aggregations.",
        })

    # 3. Invalid Dates (15 pts)
    invalid_date_count = 0
    total_date_candidates = 0
    date_cols_evaluated: set[str] = set()

    for col in df.columns:
        col_lower = str(col).lower()
        s = df[col].dropna()
        if s.empty:
            continue

        is_date_col = any(k in col_lower for k in ("date", "time", "created", "updated", "joined", "timestamp"))
        if not is_date_col and (s.dtype == object or pd.api.types.is_string_dtype(s)):
            sample = s.head(20).astype(str)
            try:
                parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
                if parsed_sample.notna().sum() >= max(1, len(sample) * 0.4):
                    is_date_col = True
            except Exception:
                pass

        if is_date_col and (s.dtype == object or pd.api.types.is_string_dtype(s)):
            date_cols_evaluated.add(str(col))
            str_vals = s.astype(str)
            parsed = pd.to_datetime(str_vals, errors="coerce", format="mixed")
            failed = int(parsed.isna().sum())
            invalid_date_count += failed
            total_date_candidates += len(str_vals)

            if failed > 0:
                issues.append({
                    "severity": "high",
                    "column": str(col),
                    "description": f"Column '{col}' contains {failed} date value(s) that failed date parsing.",
                    "suggestion": "Standardize date strings into ISO format (YYYY-MM-DD).",
                })

    invalid_date_frac = (invalid_date_count / total_date_candidates) if total_date_candidates > 0 else 0.0
    invalid_date_score = (1.0 - invalid_date_frac) * 15.0

    # 4. Numeric Columns Stored as Text (15 pts)
    text_numeric_cols = 0
    for col in df.columns:
        if str(col) in date_cols_evaluated:
            continue
        s = df[col].dropna()
        if s.empty:
            continue
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            str_vals = s.astype(str).str.strip().str.replace(r"[\$€£₹¥,\s]", "", regex=True)
            num_parsed = pd.to_numeric(str_vals, errors="coerce")
            if num_parsed.notna().sum() >= max(1, len(s) * 0.8):
                text_numeric_cols += 1
                issues.append({
                    "severity": "medium",
                    "column": str(col),
                    "description": f"Column '{col}' contains numeric values stored as text/string.",
                    "suggestion": "Cast column to numeric (int/float) data type.",
                })

    text_num_frac = (text_numeric_cols / total_cols) if total_cols > 0 else 0.0
    numeric_text_score = (1.0 - text_num_frac) * 15.0

    # 5. Empty and Constant Columns (15 pts)
    empty_cols = 0
    constant_cols = 0
    for col in df.columns:
        s = df[col].dropna()
        if s.empty:
            empty_cols += 1
            issues.append({
                "severity": "high",
                "column": str(col),
                "description": f"Column '{col}' is completely empty (100% missing values).",
                "suggestion": "Drop empty column from dataset.",
            })
        elif s.nunique() <= 1:
            constant_cols += 1
            issues.append({
                "severity": "low",
                "column": str(col),
                "description": f"Column '{col}' contains a single constant value.",
                "suggestion": "Check if constant column can be dropped.",
            })

    empty_const_frac = ((empty_cols + constant_cols) / total_cols) if total_cols > 0 else 0.0
    empty_constant_score = (1.0 - empty_const_frac) * 15.0

    # 6. Negative Values in Financial/Quantity Columns (10 pts)
    neg_cols = 0
    for col in df.columns:
        col_lower = str(col).lower()
        if any(k in col_lower for k in FINANCIAL_QTY_KEYWORDS):
            s = df[col].dropna()
            if not s.empty:
                if pd.api.types.is_numeric_dtype(s):
                    num_s = s
                else:
                    str_vals = s.astype(str).str.strip().str.replace(r"[\$€£₹¥,\s]", "", regex=True)
                    num_s = pd.to_numeric(str_vals, errors="coerce").dropna()

                neg_count = int((num_s < 0).sum())
                if neg_count > 0:
                    neg_cols += 1
                    issues.append({
                        "severity": "high",
                        "column": str(col),
                        "description": f"Column '{col}' contains {neg_count} negative value(s).",
                        "suggestion": "Verify whether negative values represent invalid records or returns.",
                    })

    neg_frac = (neg_cols / total_cols) if total_cols > 0 else 0.0
    negative_score = (1.0 - neg_frac) * 10.0

    final_score = int(round(
        completeness_score + duplicate_score + invalid_date_score +
        numeric_text_score + empty_constant_score + negative_score
    ))
    final_score = min(100, max(0, final_score))

    return final_score, issues


def _quality_score(df: pd.DataFrame) -> int:
    """Legacy wrapper for quality score."""
    score, _ = compute_quality_score_and_issues(df)
    return score


def _describe_operations(databroom_used: bool, warnings: list[str]) -> list[str]:
    """List operations applied."""
    prefix = "databroom_" if databroom_used else "pandas_"
    ops = [
        f"{prefix}clean",
        "clean_column_names",
        "drop_empty_rows",
        "drop_duplicates",
        "type_inference",
    ]
    return ops


class DataCleaner:
    """Class interface wrapper for dataset cleaning."""

    @staticmethod
    def clean(df: pd.DataFrame, source_name: str = "upload") -> pd.DataFrame:
        """Clean raw DataFrame and return cleaned DataFrame."""
        result = clean_dataset(df, source_name)
        return result.cleaned_df


def preview_clean_dataset(
    df: pd.DataFrame,
    source_name: str,
    preview_rows: int = 5,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run dataset cleaning in dry-run/preview mode without mutating the source table.

    Returns proposed transformation steps, summary counts, and before/after row previews.
    """
    merged_opts = {
        "drop_duplicates": True,
        "normalize_casing": True,
        "drop_negative_values": True,
        "drop_invalid_dates": True,
        "drop_missing_critical": True,
        "impute_nulls": False,
        "flag_negatives": True,
        **(options or {}),
    }
    result = clean_dataset(df.copy(), source_name, options=merged_opts)
    before_df = df.head(preview_rows).astype(object).where(pd.notna(df.head(preview_rows)), None)
    after_df = result.cleaned_df.head(preview_rows).astype(object).where(pd.notna(result.cleaned_df.head(preview_rows)), None)

    def _serialize_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
        rows = frame.to_dict(orient="records")
        for row in rows:
            for k, v in row.items():
                if hasattr(v, "isoformat") and callable(getattr(v, "isoformat")):
                    row[k] = v.isoformat()
                elif hasattr(v, "item") and callable(getattr(v, "item")):
                    try:
                        row[k] = v.item()
                    except Exception:
                        pass
        return rows

    before_serialized = _serialize_rows(before_df)
    after_serialized = _serialize_rows(after_df)
    cells_changed = sum(
        int(step.get("cells_modified", 0))
        for step in result.report.get("audit_trail", [])
    )
    has_changes = (
        len(df) != len(result.cleaned_df)
        or list(df.columns) != list(result.cleaned_df.columns)
        or cells_changed > 0
        or before_serialized != after_serialized
        or len(result.report.get("audit_trail", [])) > 0
    )

    return {
        "dry_run": True,
        "table_name": source_name,
        "drop_duplicates": bool(merged_opts["drop_duplicates"]),
        "drop_negative_values": bool(merged_opts["drop_negative_values"]),
        "drop_invalid_dates": bool(merged_opts["drop_invalid_dates"]),
        "drop_missing_critical": bool(merged_opts["drop_missing_critical"]),
        "rows_before": int(len(df)),
        "rows_after": int(len(result.cleaned_df)),
        "columns_before": [str(c) for c in df.columns],
        "columns_after": [str(c) for c in result.cleaned_df.columns],
        "removed_columns": result.report.get("removed_columns", []),
        "column_mapping": result.column_mapping,
        "transformations": result.report.get("audit_trail", []),
        "removed_rows": result.report.get("removed_rows", []),
        "cells_changed": cells_changed,
        "has_changes": has_changes,
        "report": result.report,
        "warnings": result.warnings,
        "before_preview": before_serialized,
        "after_preview": after_serialized,
    }

