"""Unified, validated tabular file ingestion for CSV, Excel, JSON, and Parquet.

Provides:
- Encoding and delimiter detection for CSV files
- Multi-sheet inspection and selection for Excel workbooks
- Structural validation for JSON and Parquet files
- Configurable file size, row count, and column count limits
- Explicit IngestionError with HTTP status codes for clean API error handling
"""

from __future__ import annotations

import csv
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pyarrow.parquet as pq

LOGGER = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".json", ".xlsx", ".parquet"}

DEFAULT_MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
DEFAULT_MAX_ROWS = 1_000_000
DEFAULT_MAX_COLUMNS = 500


def get_upload_limits() -> tuple[int, int, int]:
    """Return (max_bytes, max_rows, max_columns) from environment variables."""
    max_mb = float(os.getenv("MAX_UPLOAD_SIZE_MB", "100"))
    max_bytes = int(max_mb * 1024 * 1024)
    max_rows = int(os.getenv("MAX_UPLOAD_ROWS", str(DEFAULT_MAX_ROWS)))
    max_cols = int(os.getenv("MAX_UPLOAD_COLUMNS", str(DEFAULT_MAX_COLUMNS)))
    return max_bytes, max_rows, max_cols


class IngestionError(ValueError):
    """Structured ingestion error carrying an HTTP status code."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class IngestionResult:
    """Result of loading and validating a tabular file."""

    df: pd.DataFrame
    filename: str
    file_format: str
    file_size_bytes: int
    encoding: str | None = None
    delimiter: str | None = None
    available_sheets: list[str] = field(default_factory=list)
    selected_sheet: str | None = None


def validate_file_extension(filename: str) -> str:
    """Validate that the filename has a supported extension and return the lowercase suffix."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            status_code=415,
        )
    return suffix


def validate_file_size(size_bytes: int, max_bytes: int | None = None) -> None:
    """Reject empty files or files exceeding the configured size limit."""
    if max_bytes is None:
        max_bytes, _, _ = get_upload_limits()
    if size_bytes <= 0:
        raise IngestionError("Uploaded file is empty (0 bytes).", status_code=422)
    if size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        actual_mb = size_bytes / (1024 * 1024)
        raise IngestionError(
            f"File size ({actual_mb:.1f} MB) exceeds maximum allowed limit ({max_mb:.1f} MB).",
            status_code=413,
        )


def detect_csv_encoding(file_path: Path) -> str:
    """Detect CSV text encoding using BOM and deterministic multi-encoding decode probes."""
    with open(file_path, "rb") as f:
        sample = f.read(65536)

    if not sample:
        raise IngestionError("CSV file is empty.", status_code=422)

    if sample.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if sample.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"

    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            sample.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue

    return "latin-1"


def detect_csv_delimiter(file_path: Path, encoding: str) -> str:
    """Detect CSV delimiter using csv.Sniffer with safe fallback to comma."""
    with open(file_path, "r", encoding=encoding, errors="replace") as f:
        sample_lines = []
        for _ in range(20):
            line = f.readline()
            if not line:
                break
            if line.strip():
                sample_lines.append(line)
    sample_text = "".join(sample_lines)
    if not sample_text.strip():
        return ","

    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        # Heuristic fallback: count candidate delimiters on the header line
        header = sample_lines[0] if sample_lines else ""
        candidates = {",": header.count(","), ";": header.count(";"), "\t": header.count("\t"), "|": header.count("|")}
        best = max(candidates.items(), key=lambda item: item[1])
        return best[0] if best[1] > 0 else ","


def list_excel_sheets(file_path: Path) -> list[str]:
    """Return sheet names for an Excel workbook."""
    try:
        with pd.ExcelFile(file_path, engine="openpyxl") as xl:
            return list(xl.sheet_names)
    except Exception as exc:
        raise IngestionError(f"Invalid or corrupt Excel file: {exc}", status_code=400) from exc


def load_tabular_file(
    file_path: str | Path,
    filename: str | None = None,
    sheet_name: str | None = None,
    enforce_limits: bool = True,
) -> IngestionResult:
    """Load and validate a CSV, Excel, JSON, or Parquet file into a DataFrame."""
    path = Path(file_path)
    display_name = filename or path.name
    suffix = validate_file_extension(display_name)

    if not path.exists():
        raise IngestionError(f"File not found: {display_name}", status_code=400)

    size_bytes = path.stat().st_size
    max_bytes, max_rows, max_cols = get_upload_limits()
    if enforce_limits:
        validate_file_size(size_bytes, max_bytes=max_bytes)

    encoding: str | None = None
    delimiter: str | None = None
    available_sheets: list[str] = []
    selected_sheet: str | None = None

    try:
        if suffix == ".csv":
            encoding = detect_csv_encoding(path)
            delimiter = detect_csv_delimiter(path, encoding)
            try:
                df = pd.read_csv(path, encoding=encoding, sep=delimiter)
            except UnicodeDecodeError:
                for fallback_enc in ("cp1252", "latin-1"):
                    if fallback_enc == encoding:
                        continue
                    try:
                        df = pd.read_csv(path, encoding=fallback_enc, sep=delimiter)
                        encoding = fallback_enc
                        break
                    except UnicodeDecodeError:
                        continue
                else:
                    raise
        elif suffix == ".xlsx":
            available_sheets = list_excel_sheets(path)
            if not available_sheets:
                raise IngestionError("Excel workbook contains no sheets.", status_code=422)
            if sheet_name is not None:
                if sheet_name not in available_sheets:
                    raise IngestionError(
                        f"Requested sheet '{sheet_name}' not found. Available sheets: {', '.join(available_sheets)}",
                        status_code=422,
                    )
                selected_sheet = sheet_name
                df = pd.read_excel(path, sheet_name=selected_sheet, engine="openpyxl")
            else:
                # Pick the first non-empty sheet, or fall back to the first sheet
                df = pd.DataFrame()
                selected_sheet = available_sheets[0]
                for candidate in available_sheets:
                    candidate_df = pd.read_excel(path, sheet_name=candidate, engine="openpyxl")
                    if not candidate_df.empty and len(candidate_df.columns) > 0:
                        df = candidate_df
                        selected_sheet = candidate
                        break
        elif suffix == ".parquet":
            try:
                pq.read_schema(path)
            except Exception as exc:
                raise IngestionError(f"Invalid or corrupt Parquet file: {exc}", status_code=422) from exc
            df = pd.read_parquet(path, engine="pyarrow")
        elif suffix == ".json":
            raw_text = path.read_text(encoding="utf-8-sig").strip()
            if not raw_text:
                raise IngestionError("JSON file is empty.", status_code=422)
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, list):
                    if not parsed:
                        raise IngestionError("JSON array is empty.", status_code=422)
                    df = pd.DataFrame(parsed)
                elif isinstance(parsed, dict):
                    if not parsed:
                        raise IngestionError("JSON object is empty.", status_code=422)
                    df = pd.read_json(path, encoding="utf-8-sig")
                else:
                    raise IngestionError("JSON root must be an array of records or a column object.", status_code=422)
            except IngestionError:
                raise
            except json.JSONDecodeError:
                # Support newline-delimited JSON (NDJSON)
                try:
                    df = pd.read_json(path, lines=True, encoding="utf-8-sig")
                except Exception as exc:
                    raise IngestionError(f"Malformed JSON file: {exc}", status_code=422) from exc
        else:
            raise IngestionError(f"Unsupported file type '{suffix}'.", status_code=415)
    except IngestionError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise IngestionError("Uploaded file contains no data.", status_code=422) from exc
    except Exception as exc:
        raise IngestionError(f"Failed to parse {suffix} file '{display_name}': {exc}", status_code=422) from exc

    if df.empty or len(df.columns) == 0:
        raise IngestionError(
            f"Dataset '{display_name}' is empty ({len(df)} rows, {len(df.columns)} columns).",
            status_code=422,
        )

    if enforce_limits:
        if len(df) > max_rows:
            raise IngestionError(
                f"Dataset row count ({len(df):,}) exceeds maximum allowed limit ({max_rows:,}).",
                status_code=422,
            )
        if len(df.columns) > max_cols:
            raise IngestionError(
                f"Dataset column count ({len(df.columns):,}) exceeds maximum allowed limit ({max_cols:,}).",
                status_code=422,
            )

    return IngestionResult(
        df=df,
        filename=display_name,
        file_format=suffix.lstrip("."),
        file_size_bytes=size_bytes,
        encoding=encoding,
        delimiter=delimiter,
        available_sheets=available_sheets,
        selected_sheet=selected_sheet,
    )
