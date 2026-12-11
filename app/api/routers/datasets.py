"""Dataset upload, preview, report, versioning, deletion, reset, and record append endpoints."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from app.api.auth import require_admin_auth, require_api_auth
from app.services.agent_security import redact_sensitive_error
from app.services.rate_limiter import enforce_rate_limit

router = APIRouter()


class AppendRecordsRequest(BaseModel):
    """Payload to append new records to an existing DuckDB table."""

    records: list[dict[str, Any]]


@router.post("/upload/preview")
async def upload_preview(
    request: Request,
    file: UploadFile = File(...),
    sheet_name: str | None = Form(None),
) -> JSONResponse:
    """Validate, parse, and run cleaning preview without committing to DuckDB."""
    import app.api.main as main_mod
    from app.mcp.duckdb_tool import frame_to_serializable_records
    from app.services import upload_store
    from app.services.cleaning import clean_dataset, sanitize_table_name
    from app.services.ingestion import IngestionError, get_upload_limits, load_tabular_file, validate_file_extension

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    try:
        validate_file_extension(file.filename)
    except IngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    max_bytes, _, _ = get_upload_limits()
    preview_id = uuid.uuid4().hex
    preview_dir = main_mod.UPLOAD_PREVIEW_DIR / preview_id
    preview_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(file.filename).name
    destination = preview_dir / filename

    try:
        await main_mod._save_upload_with_limit(file, destination, max_bytes)
        ingestion_res = load_tabular_file(destination, filename=filename, sheet_name=sheet_name, enforce_limits=True)
    except HTTPException:
        destination.unlink(missing_ok=True)
        preview_dir.rmdir()
        raise
    except IngestionError as exc:
        destination.unlink(missing_ok=True)
        preview_dir.rmdir()
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        destination.unlink(missing_ok=True)
        preview_dir.rmdir()
        main_mod.LOGGER.warning("Upload preview parse failed: %s", exc)
        raise HTTPException(status_code=400, detail=f"Could not parse uploaded file: {redact_sensitive_error(str(exc))}") from exc

    tool = request.app.state.datapilot.duckdb_tool
    table_name = sanitize_table_name(Path(filename).stem, tool.list_tables())
    cleaning_res = clean_dataset(ingestion_res.df, table_name)

    main_mod._prune_upload_previews()
    created_at = time.time()
    ttl_seconds = float(os.getenv("UPLOAD_PREVIEW_TTL_SECONDS", "3600"))
    with main_mod.UPLOAD_PREVIEWS_LOCK:
        main_mod.UPLOAD_PREVIEWS[preview_id] = {
            "preview_id": preview_id,
            "file_path": str(destination),
            "filename": filename,
            "sheet_name": ingestion_res.selected_sheet,
            "table_name": table_name,
            "ingestion_res": ingestion_res,
            "cleaning_res": cleaning_res,
            "created_at": created_at,
        }

    upload_store.create_preview(
        main_mod._db_path(),
        {
            "preview_id": preview_id,
            "file_path": str(destination),
            "filename": filename,
            "sheet_name": ingestion_res.selected_sheet,
            "table_name": table_name,
            "status": "pending",
            "created_at": created_at,
        },
        ttl_seconds=ttl_seconds,
    )

    payload = {
        "preview_id": preview_id,
        "table_name": table_name,
        "ingestion": {
            "filename": filename,
            "format": ingestion_res.file_format,
            "file_size_bytes": ingestion_res.file_size_bytes,
            "encoding": ingestion_res.encoding,
            "delimiter": ingestion_res.delimiter,
            "available_sheets": ingestion_res.available_sheets,
            "selected_sheet": ingestion_res.selected_sheet,
        },
        "raw_shape": [int(ingestion_res.df.shape[0]), int(ingestion_res.df.shape[1])],
        "clean_shape": [int(cleaning_res.cleaned_df.shape[0]), int(cleaning_res.cleaned_df.shape[1])],
        "raw_columns": [str(c) for c in ingestion_res.df.columns],
        "clean_columns": [str(c) for c in cleaning_res.cleaned_df.columns],
        "removed_columns": cleaning_res.report.get("removed_columns", []),
        "raw_sample": frame_to_serializable_records(ingestion_res.df.head(5)),
        "clean_sample": frame_to_serializable_records(cleaning_res.cleaned_df.head(5)),
        "cleaning": cleaning_res.report,
        "warnings": cleaning_res.warnings,
    }
    return JSONResponse(
        status_code=200,
        content=jsonable_encoder(payload, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()}),
    )


@router.post("/upload/approve/{preview_id}")
def approve_upload_preview(preview_id: str, background_tasks: BackgroundTasks) -> JSONResponse:
    """Approve a cleaning preview and commit the dataset into DuckDB and AutoAnalysisPipeline."""
    import app.api.main as main_mod
    from app.services import upload_store

    outcome, preview = upload_store.claim_preview(main_mod._db_path(), preview_id, "approved")
    with main_mod.UPLOAD_PREVIEWS_LOCK:
        mem_preview = main_mod.UPLOAD_PREVIEWS.pop(preview_id, None)

    if outcome == "not_found" or preview is None:
        raise HTTPException(status_code=404, detail=f"Upload preview '{preview_id}' was not found.")
    if outcome == "expired":
        raise HTTPException(status_code=410, detail=f"Upload preview '{preview_id}' has expired.")
    if outcome == "already_processed":
        raise HTTPException(
            status_code=409,
            detail=f"Upload preview '{preview_id}' has already been {preview.get('status', 'processed')}.",
        )

    job_id = uuid.uuid4().hex
    saved_files = [(preview["file_path"], preview["filename"])]
    main_mod._prune_upload_jobs()
    main_mod._create_upload_job(
        {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "total_files": 1,
            "completed_files": 0,
            "created_at": time.time(),
        }
    )
    precomputed = (
        [(mem_preview.get("cleaning_res"), mem_preview.get("ingestion_res"))]
        if mem_preview is not None
        else None
    )
    background_tasks.add_task(
        main_mod._run_upload_job,
        job_id,
        saved_files,
        preview.get("sheet_name"),
        precomputed,
    )
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "queued",
            "total_files": 1,
            "status_url": f"/jobs/{job_id}",
            "result_url": f"/jobs/{job_id}/result",
        },
    )


@router.post("/upload/reject/{preview_id}")
def reject_upload_preview(preview_id: str) -> dict[str, str]:
    """Discard a cleaning preview and remove its temporary file."""
    import app.api.main as main_mod
    from app.services import upload_store

    outcome, preview = upload_store.claim_preview(main_mod._db_path(), preview_id, "rejected")
    with main_mod.UPLOAD_PREVIEWS_LOCK:
        main_mod.UPLOAD_PREVIEWS.pop(preview_id, None)

    if outcome == "not_found" or preview is None:
        raise HTTPException(status_code=404, detail=f"Upload preview '{preview_id}' was not found.")
    if outcome == "expired":
        raise HTTPException(status_code=410, detail=f"Upload preview '{preview_id}' has expired.")
    if outcome == "already_processed":
        raise HTTPException(
            status_code=409,
            detail=f"Upload preview '{preview_id}' has already been {preview.get('status', 'processed')}.",
        )

    file_path = Path(preview["file_path"])
    file_path.unlink(missing_ok=True)
    try:
        file_path.parent.rmdir()
    except OSError:
        pass
    return {"message": f"Upload preview '{preview_id}' discarded."}


@router.post("/upload", dependencies=[Depends(require_api_auth), Depends(enforce_rate_limit)])
async def upload(
    background_tasks: BackgroundTasks,
    file: UploadFile | None = File(None),
    files: list[UploadFile] | None = File(None),
    sheet_name: str | None = Form(None),
    table_name: str | None = Form(None),
) -> JSONResponse:
    """Accept uploads and return a job ID while analysis runs in the background."""
    import app.api.main as main_mod
    from app.services.ingestion import IngestionError, get_upload_limits, validate_file_extension

    upload_items: list[UploadFile] = []
    if file is not None and file.filename:
        upload_items.append(file)
    if files:
        for f in files:
            if f is not None and f.filename and f not in upload_items:
                upload_items.append(f)

    if not upload_items:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    for item in upload_items:
        try:
            validate_file_extension(item.filename or "")
        except IngestionError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    max_bytes, _, _ = get_upload_limits()
    job_id = uuid.uuid4().hex
    job_dir = main_mod.UPLOAD_JOB_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[tuple[str, str]] = []
    try:
        for index, item in enumerate(upload_items):
            filename = Path(item.filename or f"upload_{index}.csv").name
            destination = job_dir / f"{index}_{filename}"
            await main_mod._save_upload_with_limit(item, destination, max_bytes)
            saved_files.append((str(destination), filename))
    except HTTPException:
        for path, _ in saved_files:
            Path(path).unlink(missing_ok=True)
        try:
            job_dir.rmdir()
        except OSError:
            pass
        raise
    except Exception as exc:
        for path, _ in saved_files:
            Path(path).unlink(missing_ok=True)
        try:
            job_dir.rmdir()
        except OSError:
            pass
        main_mod.LOGGER.warning("Could not store uploaded files: %s", exc)
        raise HTTPException(status_code=400, detail=f"Could not store uploaded files: {redact_sensitive_error(str(exc))}") from exc

    main_mod._prune_upload_jobs()
    main_mod._create_upload_job(
        {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "total_files": len(saved_files),
            "completed_files": 0,
            "created_at": time.time(),
        }
    )
    background_tasks.add_task(main_mod._run_upload_job, job_id, saved_files, sheet_name, None, table_name)
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "queued",
            "total_files": len(saved_files),
            "status_url": f"/jobs/{job_id}",
            "result_url": f"/jobs/{job_id}/result",
        },
    )


@router.get("/jobs/{job_id}")
def get_upload_job(job_id: str) -> JSONResponse:
    """Return upload job progress and failure details."""
    import app.api.main as main_mod
    from app.services import upload_store

    with main_mod.UPLOAD_JOBS_LOCK:
        job = main_mod.UPLOAD_JOBS.get(job_id)
        if job is not None:
            return JSONResponse(content={key: value for key, value in job.items() if key != "result"})

    job = upload_store.get_job(main_mod._db_path(), job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Upload job '{job_id}' was not found.")
    return JSONResponse(content={key: value for key, value in job.items() if key != "result"})


@router.get("/jobs/{job_id}/result")
def get_upload_job_result(job_id: str) -> JSONResponse:
    """Return completed upload analysis results."""
    import app.api.main as main_mod
    from app.services import upload_store

    with main_mod.UPLOAD_JOBS_LOCK:
        job = main_mod.UPLOAD_JOBS.get(job_id)
    if job is None:
        job = upload_store.get_job(main_mod._db_path(), job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Upload job '{job_id}' was not found.")
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail=f"Upload job is {job['status']}.")
    return JSONResponse(content=job["result"])


@router.get("/datasets")
def list_datasets(request: Request) -> JSONResponse:
    """Return all loaded user datasets with report summaries."""
    summaries = request.app.state.datapilot.duckdb_tool.get_all_dataset_summaries()
    return JSONResponse(
        content=jsonable_encoder(
            summaries,
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
    )


@router.get("/datasets/{name}/report")
def get_dataset_report(name: str, request: Request, version: int | None = None) -> JSONResponse:
    """Return JSON dataset report for a table."""
    import app.api.main as main_mod

    with main_mod.REPORT_GEN_LATENCY.time():
        report = request.app.state.datapilot.duckdb_tool.get_dataset_report(name, version=version)
        if not report:
            raise HTTPException(status_code=404, detail=f"No report found for dataset '{name}'.")
        return JSONResponse(
            content=jsonable_encoder(
                report,
                custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
            )
        )


@router.get("/datasets/{name}/report.html", response_class=HTMLResponse)
def get_dataset_report_html(name: str, request: Request, version: int | None = None) -> HTMLResponse:
    """Return self-contained HTML report with inline CSS."""
    import app.api.main as main_mod
    from app.services.report_renderer import render_report_html

    with main_mod.REPORT_GEN_LATENCY.time():
        report = request.app.state.datapilot.duckdb_tool.get_dataset_report(name, version=version)
        if not report:
            raise HTTPException(status_code=404, detail=f"No report found for dataset '{name}'.")
        html_content = render_report_html(report)
        return HTMLResponse(content=html_content)


@router.delete("/datasets/{name}", dependencies=[Depends(require_admin_auth)])
def delete_dataset(name: str, request: Request) -> JSONResponse:
    """Delete a dataset, its version/raw tables, metadata, and Knowledge Graph nodes."""
    import app.api.main as main_mod
    from app.services.events import ActivityEvent

    dp = request.app.state.datapilot
    try:
        result = dp.duckdb_tool.delete_dataset(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        main_mod.LOGGER.exception("Failed to delete dataset '%s': %s", name, exc)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete dataset: {redact_sensitive_error(str(exc))}",
        ) from exc

    try:
        dp.neo4j_tool.delete_table_graph(name)
    except Exception as exc:
        main_mod.LOGGER.warning("Neo4j delete_table_graph failed for '%s': %s", name, exc)

    try:
        dp.event_bus.publish(
            ActivityEvent(
                event_type="dataset_deleted",
                title="Dataset deleted",
                message=f"Deleted dataset '{name}' and associated metadata.",
                table_name=name,
                severity="info",
                metadata={"dropped_tables": result.get("dropped_tables", [])},
            )
        )
    except Exception as ev_exc:
        main_mod.LOGGER.debug("Event emission failed on DELETE /datasets/%s: %s", name, ev_exc)

    return JSONResponse(content=result)


@router.post("/reset", dependencies=[Depends(require_admin_auth)])
def reset(request: Request) -> dict[str, str]:
    """Clear all user tables from DuckDB and reset database and knowledge graph state."""
    dp = request.app.state.datapilot
    dp.duckdb_tool.reset_database()
    dp.neo4j_tool.reset_knowledge_graph()
    return {"message": "Database and active tables successfully reset."}


@router.get("/datasets/{name}/versions")
def list_dataset_versions_endpoint(name: str, request: Request) -> JSONResponse:
    """List all persisted versions for a dataset."""
    from app.services.versioning import list_dataset_versions

    versions = list_dataset_versions(request.app.state.datapilot.duckdb_tool, name)
    if not versions:
        raise HTTPException(status_code=404, detail=f"No versions found for dataset '{name}'.")
    return JSONResponse(content=jsonable_encoder(versions))


@router.get("/datasets/{name}/compare")
def compare_dataset_versions_endpoint(
    name: str,
    request: Request,
    from_version: int | None = None,
    to_version: int | None = None,
) -> JSONResponse:
    """Compare two versions of a dataset (schema, types, key-based records, KPIs, quality)."""
    from app.services.versioning import compare_dataset_versions

    try:
        report = compare_dataset_versions(
            request.app.state.datapilot.duckdb_tool,
            name,
            from_version=from_version,
            to_version=to_version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return JSONResponse(content=jsonable_encoder(report))


@router.get("/datasets/{name}/comparisons")
def list_dataset_comparisons_endpoint(name: str, request: Request, limit: int = 20) -> JSONResponse:
    """List historical version comparison reports for a dataset."""
    from app.services.versioning import list_version_comparisons

    items = list_version_comparisons(request.app.state.datapilot.duckdb_tool, name, limit=limit)
    return JSONResponse(content=jsonable_encoder(items))


@router.post("/datasets/{name}/records")
def append_dataset_records(name: str, body: AppendRecordsRequest, request: Request) -> JSONResponse:
    """Append records to an existing user table and trigger change-monitor events."""
    import app.api.main as main_mod

    dp = request.app.state.datapilot
    tool = dp.duckdb_tool
    if name not in tool.list_user_tables(force_refresh=True):
        raise HTTPException(status_code=404, detail=f"Table '{name}' not found.")
    if not body.records:
        raise HTTPException(status_code=422, detail="records must not be empty.")

    table_cols = tool.get_table_columns_map(force_refresh=True).get(name, [])
    if not table_cols:
        raise HTTPException(status_code=404, detail=f"Schema for table '{name}' not found.")

    new_df = pd.DataFrame(body.records)
    incoming_cols = set(new_df.columns)
    expected_cols = set(table_cols)
    unknown_cols = sorted(incoming_cols - expected_cols)
    missing_cols = sorted(expected_cols - incoming_cols)
    if unknown_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown column(s) for table '{name}': {', '.join(unknown_cols)}.",
        )
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required column(s) for table '{name}': {', '.join(missing_cols)}.",
        )

    new_df = new_df[table_cols]
    try:
        with tool._lock:
            with tool._connect() as conn:
                conn.register("_append_df", new_df)
                conn.execute(f'INSERT INTO "{name}" SELECT * FROM _append_df')
    except Exception as exc:
        main_mod.LOGGER.warning("Failed to append records to '%s': %s", name, exc)
        raise HTTPException(status_code=422, detail=f"Failed to append records to '{name}': {redact_sensitive_error(str(exc))}") from exc

    tool._invalidate_caches()
    emitted = dp.change_monitor.check_for_changes(tool, dp.event_bus)
    return JSONResponse(
        content=jsonable_encoder(
            {
                "table_name": name,
                "appended_rows": len(new_df),
                "events_emitted": [e.model_dump() for e in emitted],
            }
        )
    )


class CleanOptionsRequest(BaseModel):
    """Optional cleaning rules for preview and apply endpoints."""

    drop_duplicates: bool = True
    drop_negative_values: bool = True
    drop_invalid_dates: bool = True
    drop_missing_critical: bool = True
    normalize_casing: bool = True
    impute_nulls: bool = False
    flag_negatives: bool = True
    recover_math: bool = True
    fix_math_inconsistencies: bool = False
    drop_math_inconsistencies: bool = False
    missing_categorical_strategy: str = "keep_null"
    missing_numeric_strategy: str | None = None


@router.get("/datasets/{name}/download", dependencies=[Depends(require_api_auth)])
def download_dataset_endpoint(
    name: str,
    request: Request,
    format: str = "csv",
) -> Response:
    """Download the current (cleaned) dataset table as CSV or JSON."""
    tool = request.app.state.datapilot.duckdb_tool
    if name not in tool.list_user_tables(force_refresh=True):
        raise HTTPException(status_code=404, detail=f"Table '{name}' not found.")

    fmt = (format or "csv").strip().lower()
    if fmt not in {"csv", "json"}:
        raise HTTPException(status_code=400, detail="Unsupported download format. Use 'csv' or 'json'.")

    with tool._lock:
        with tool._connect_read_only() as conn:
            df = conn.execute(f'SELECT * FROM "{name}"').fetchdf()

    if fmt == "json":
        content = df.to_json(orient="records", date_format="iso")
        return Response(
            content=content,
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{name}_cleaned.json"'},
        )

    csv_content = df.to_csv(index=False)
    return Response(
        content=csv_content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}_cleaned.csv"'},
    )


@router.post("/datasets/{name}/clean/preview", dependencies=[Depends(require_api_auth)])
def preview_clean_dataset_endpoint(
    name: str,
    request: Request,
    options: CleanOptionsRequest | None = Body(default=None),
) -> JSONResponse:
    """Run dataset cleaning in dry-run preview mode without mutating DuckDB."""
    from app.services.cleaning import preview_clean_dataset

    tool = request.app.state.datapilot.duckdb_tool
    if name not in tool.list_user_tables(force_refresh=True):
        raise HTTPException(status_code=404, detail=f"Table '{name}' not found.")

    with tool._lock:
        with tool._connect_read_only() as conn:
            df = conn.execute(f'SELECT * FROM "{name}"').fetchdf()

    opts_dict = (options.model_dump() if hasattr(options, "model_dump") else options.dict()) if options else None
    preview = preview_clean_dataset(df, name, preview_rows=8, options=opts_dict)
    return JSONResponse(
        content=jsonable_encoder(preview, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    )


@router.post("/datasets/{name}/clean", dependencies=[Depends(require_api_auth)])
def apply_clean_dataset_endpoint(
    name: str,
    request: Request,
    options: CleanOptionsRequest | None = Body(default=None),
) -> JSONResponse:
    """Apply dataset cleaning, persist a new dataset version snapshot, and refresh profile/report."""
    import app.api.main as main_mod
    from app.services.cleaning import clean_dataset
    from app.services.events import ActivityEvent
    from app.services.schema_profile import build_schema_profile
    from app.services.versioning import save_version_snapshot

    dp = request.app.state.datapilot
    tool = dp.duckdb_tool
    if name not in tool.list_user_tables(force_refresh=True):
        raise HTTPException(status_code=404, detail=f"Table '{name}' not found.")

    with tool._lock:
        with tool._connect_read_only() as conn:
            df_raw = conn.execute(f'SELECT * FROM "{name}"').fetchdf()

    opts_dict = {
        "drop_duplicates": True,
        "drop_negative_values": True,
        "drop_invalid_dates": True,
        "drop_missing_critical": True,
        "normalize_casing": True,
        "impute_nulls": False,
        "flag_negatives": True,
        **((options.model_dump() if hasattr(options, "model_dump") else options.dict()) if options else {}),
    }
    cleaning_res = clean_dataset(df_raw.copy(), name, options=opts_dict)
    cleaned_df = cleaning_res.cleaned_df

    with tool._lock:
        with tool._connect() as conn:
            conn.register("_cleaned_df", cleaned_df)
            conn.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM _cleaned_df')
        tool._invalidate_caches()

    schema_prof = build_schema_profile(tool.database_path, name)
    existing_report = tool.get_dataset_report(name) or {}
    clean_score = float(cleaning_res.report.get("clean_score", 100))
    raw_score = float(cleaning_res.report.get("raw_score", 100))

    updated_report = {
        **existing_report,
        "table_name": name,
        "rows_raw": int(len(df_raw)),
        "rows_clean": int(len(cleaned_df)),
        "columns_count": int(len(cleaned_df.columns)),
        "profile": schema_prof,
        "quality": {
            **(existing_report.get("quality") or {}),
            "raw_score": int(round(raw_score)),
            "clean_score": int(round(clean_score)),
            "issues": list(cleaning_res.report.get("issues", [])),
            "suggestions": list(cleaning_res.report.get("suggestions", [])),
        },
        "cleaning_summary": {
            "rows_before": int(len(df_raw)),
            "rows_after": int(len(cleaned_df)),
            "duplicates_removed": int(cleaning_res.report.get("duplicates_removed", 0)),
            "raw_vs_clean": cleaning_res.report.get("raw_vs_clean", {}),
            "audit_trail": cleaning_res.report.get("audit_trail", []),
            "columns_renamed": cleaning_res.report.get("columns_renamed", {}),
            "type_conversions": cleaning_res.report.get("type_conversions", []),
            "suggestions": list(cleaning_res.report.get("suggestions", [])),
        },
    }

    version = tool.save_dataset_report(name, updated_report)
    updated_report["version"] = version
    try:
        save_version_snapshot(tool.database_path, name, version, cleaned_df)
    except Exception as snap_exc:
        main_mod.LOGGER.debug("Could not save version snapshot for %s v%s: %s", name, version, snap_exc)

    tool.last_dataset_report = updated_report
    tool.last_cleaning_report = cleaning_res.report
    tool._invalidate_caches()

    try:
        dp.event_bus.publish(
            ActivityEvent(
                event_type="dataset_cleaned",
                title=f"Dataset '{name}' cleaned (v{version})",
                message=f"Cleaned '{name}': {len(df_raw):,} -> {len(cleaned_df):,} rows (Quality {clean_score:.0f}/100).",
                table_name=name,
                severity="info",
                metadata={"version": version, "rows_after": len(cleaned_df), "clean_score": clean_score},
            )
        )
    except Exception as ev_exc:
        main_mod.LOGGER.debug("Event emission failed on POST /datasets/%s/clean: %s", name, ev_exc)

    payload = {
        "table_name": name,
        "version": version,
        "rows_before": int(len(df_raw)),
        "rows_after": int(len(cleaned_df)),
        "columns_before": [str(c) for c in df_raw.columns],
        "columns_after": [str(c) for c in cleaned_df.columns],
        "removed_columns": cleaning_res.report.get("removed_columns", []),
        "raw_score": raw_score,
        "clean_score": clean_score,
        "transformations": cleaning_res.report.get("audit_trail", []),
        "removed_rows": cleaning_res.report.get("removed_rows", []),
        "warnings": cleaning_res.warnings,
        "report": updated_report,
    }
    return JSONResponse(
        content=jsonable_encoder(payload, custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()})
    )


class DomainOverrideRequest(BaseModel):
    domain: str = Field(..., min_length=1, max_length=100)
    subdomain: str | None = Field(default=None, max_length=120)
    analytical_context: str | None = Field(default=None, max_length=150)
    reason: str | None = Field(default=None, max_length=500)


@router.get("/datasets/{name}/classification")
def get_dataset_classification(name: str, request: Request) -> JSONResponse:
    """Return persisted or computed domain classification for a dataset."""
    tool = request.app.state.datapilot.duckdb_tool
    if name not in tool.list_user_tables(force_refresh=True):
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found.")
    cls = tool.get_or_compute_domain_classification(name)
    return JSONResponse(content=jsonable_encoder(cls))


@router.put("/datasets/{name}/classification", dependencies=[Depends(require_api_auth)])
def override_dataset_classification(
    name: str,
    body: DomainOverrideRequest,
    request: Request,
) -> JSONResponse:
    """Manually override and persist a dataset's domain classification."""
    from app.analysis.pipeline import MEMORY_CACHE

    tool = request.app.state.datapilot.duckdb_tool
    try:
        saved = tool.override_domain_classification(
            table_name=name,
            domain=body.domain,
            subdomain=body.subdomain,
            analytical_context=body.analytical_context,
            reason=body.reason,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    existing_mem = MEMORY_CACHE.get(f"dataset_classification:{name}")
    if isinstance(existing_mem, dict):
        MEMORY_CACHE[f"dataset_classification:{name}"] = {**existing_mem, **saved}
    return JSONResponse(content=jsonable_encoder(saved))


@router.post("/datasets/{name}/classification/recalculate", dependencies=[Depends(require_api_auth)])
def recalculate_dataset_classification(
    name: str,
    request: Request,
    clear_override: bool = False,
) -> JSONResponse:
    """Explicitly recalculate domain classification for a dataset."""
    tool = request.app.state.datapilot.duckdb_tool
    if name not in tool.list_user_tables(force_refresh=True):
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found.")
    cls = tool.get_or_compute_domain_classification(
        name,
        force_recalculate=True,
        clear_override=clear_override,
    )
    return JSONResponse(content=jsonable_encoder(cls))
