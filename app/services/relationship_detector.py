"""Multi-table relationship detector for DuckDB tables.

Detects foreign-key and join relationships between tables using:
1. Column name similarity (e.g. customer_id vs CustomerID, cust_id, or table.id)
2. Type compatibility
3. Value overlap (foreign-key candidates require >=90% of child values present in the parent)
4. Cardinality analysis (many-to-one, one-to-one, many-to-many)

Stores and manages relationships in the DuckDB `_table_relationships` metadata table.
"""

import logging
import json
import os
import re
import time
from datetime import datetime
from typing import Any

import duckdb
from rapidfuzz import fuzz

LOGGER = logging.getLogger(__name__)
_PROFILE_CACHE: dict[str, tuple[tuple[Any, ...], dict[str, dict[str, dict[str, Any]]]]] = {}

# Numeric, text, date type buckets for compatibility checks
_TYPE_BUCKETS = {
    "INT": {"TINYINT", "SMALLINT", "INTEGER", "INT", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT"},
    "FLOAT": {"DECIMAL", "NUMERIC", "FLOAT", "DOUBLE", "REAL"},
    "TEXT": {"VARCHAR", "CHAR", "TEXT", "STRING", "BLOB"},
    "DATE": {"DATE", "TIMESTAMP", "TIMESTAMPTZ", "TIME"},
}


def _normalize_name(name: str) -> str:
    """Normalize identifier to snake_case."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name).strip())
    s = re.sub(r"[^\w\s]", "_", s)
    s = re.sub(r"\s+", "_", s)
    return re.sub(r"_+", "_", s).strip("_").lower()


def are_types_compatible(type_a: str, type_b: str) -> bool:
    """Check if two DuckDB column types are compatible for joins."""
    t_a = type_a.upper().split("(")[0].strip()
    t_b = type_b.upper().split("(")[0].strip()

    if t_a == t_b:
        return True

    # Check bucket containment
    for bucket_name, bucket in _TYPE_BUCKETS.items():
        if t_a in bucket and t_b in bucket:
            return True
        # Allow joining int with float/decimal
        if (t_a in _TYPE_BUCKETS["INT"] and t_b in _TYPE_BUCKETS["FLOAT"]) or (
            t_b in _TYPE_BUCKETS["INT"] and t_a in _TYPE_BUCKETS["FLOAT"]
        ):
            return True

    return False


def calculate_name_similarity(col_a: str, col_b: str, table_a: str, table_b: str) -> float:
    """Calculate name similarity between two columns in table_a and table_b."""
    norm_a = _normalize_name(col_a)
    norm_b = _normalize_name(col_b)

    # 1. Exact match
    if norm_a == norm_b:
        return 1.0

    # 2. Match column with singular table name prefix + _id (e.g., customers.id and orders.customer_id)
    norm_tbl_b = _normalize_name(table_b).rstrip("s")
    norm_tbl_a = _normalize_name(table_a).rstrip("s")

    if (norm_b == "id" and norm_a == f"{norm_tbl_b}_id") or (norm_a == "id" and norm_b == f"{norm_tbl_a}_id"):
        return 0.95

    if (norm_b == f"{norm_tbl_b}_id" and norm_a == "id") or (norm_a == f"{norm_tbl_a}_id" and norm_b == "id"):
        return 0.95

    # 3. Fuzzy similarity
    ratio = fuzz.ratio(norm_a, norm_b) / 100.0
    token_ratio = fuzz.token_sort_ratio(norm_a, norm_b) / 100.0
    return max(ratio, token_ratio)


def ensure_relationships_table(conn: duckdb.DuckDBPyConnection) -> None:
    """Ensure the _table_relationships metadata table exists."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS _table_relationships (
            id VARCHAR PRIMARY KEY,
            from_table VARCHAR,
            from_column VARCHAR,
            to_table VARCHAR,
            to_column VARCHAR,
            confidence DOUBLE,
            overlap_ratio DOUBLE,
            cardinality VARCHAR,
            status VARCHAR,
            evidence VARCHAR,
            created_at TIMESTAMP DEFAULT current_timestamp
        )
        """
    )
    try:
        conn.execute("ALTER TABLE _table_relationships ADD COLUMN evidence VARCHAR")
    except Exception:
        pass


def _quote_identifier(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


def _table_signature(
    conn: duckdb.DuckDBPyConnection,
    tables: list[str],
    database_path: str,
) -> tuple[Any, ...]:
    """Return a cheap signature used to invalidate in-process profile caches."""
    counts = []
    for table in tables:
        count = conn.execute(f"SELECT COUNT(*) FROM {_quote_identifier(table)}").fetchone()[0]
        counts.append((table, count))
    try:
        database_mtime = os.stat(database_path).st_mtime_ns
    except OSError:
        database_mtime = None
    return (database_mtime, *counts)


def _profile_tables(
    conn: duckdb.DuckDBPyConnection,
    tables: list[str],
    signature: tuple[Any, ...],
    database_path: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    cached = _PROFILE_CACHE.get(database_path)
    if cached and cached[0] == signature:
        LOGGER.info("relationship stage=profile_cache_hit tables=%d", len(tables))
        return cached[1]

    started = time.perf_counter()
    profiles: dict[str, dict[str, dict[str, Any]]] = {}
    for table in tables:
        row_count = dict(signature[1:])[table]
        table_profiles: dict[str, dict[str, Any]] = {}
        for column, col_type, *_ in conn.execute(
            f"DESCRIBE {_quote_identifier(table)}"
        ).fetchall():
            quoted_column = _quote_identifier(column)
            stats = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS row_count,
                    COUNT({quoted_column}) AS non_null_count,
                    COUNT(DISTINCT {quoted_column}) AS distinct_count
                FROM {_quote_identifier(table)}
                """
            ).fetchone()
            non_null_count = int(stats[1] or 0)
            distinct_count = int(stats[2] or 0)
            table_profiles[column] = {
                "type": col_type,
                "row_count": row_count,
                "non_null_count": non_null_count,
                "distinct_count": distinct_count,
                "null_ratio": (row_count - non_null_count) / row_count if row_count else 1.0,
                "is_candidate_key": bool(
                    non_null_count > 0
                    and distinct_count == non_null_count
                    and non_null_count / row_count >= 0.95
                ),
            }
        profiles[table] = table_profiles

    _PROFILE_CACHE[database_path] = (signature, profiles)
    LOGGER.info(
        "relationship stage=column_profile tables=%d columns=%d elapsed=%.3fs",
        len(tables),
        sum(len(columns) for columns in profiles.values()),
        time.perf_counter() - started,
    )
    return profiles


def detect_relationships(database_path: str, auto_persist: bool = True) -> list[dict[str, Any]]:
    """Scan all user tables in the DuckDB database to detect foreign-key relationships.

    Matches columns by:
    - Name similarity (e.g. customer_id vs CustomerID, table.id vs col_id)
    - Compatible types
    - Value overlap: >= 90% of child values must exist in parent

    Uses a read-only connection for all scanning to avoid competing with upload write connections.
    A brief write connection is opened only for the final persist step.
    """
    started = time.perf_counter()
    # --- Read-only scan phase ---
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
        # Get existing user tables (excluding metadata and raw backups)
        all_tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
        user_tables = [t for t in all_tables if not t.startswith("_") and not t.endswith("__raw") and "__v" not in t]

        if len(user_tables) < 2:
            return []
        signature = _table_signature(conn, user_tables, database_path)
        profiles = _profile_tables(conn, user_tables, signature, database_path)

        # Get existing manual/confirmed overrides so we don't overwrite user decisions
        existing_status_map: dict[str, str] = {}
        try:
            saved_rows = conn.execute("SELECT id, status FROM _table_relationships").fetchall()
            for r in saved_rows:
                existing_status_map[r[0]] = r[1]
        except Exception:
            pass

        detected: list[dict[str, Any]] = []
        candidate_count = 0
        overlap_count = 0

        # Generate candidates before touching values. Parent candidates are usually
        # keys; this avoids scanning unrelated measure and descriptive columns.
        for tbl_child in user_tables:
            for tbl_parent in user_tables:
                if tbl_child == tbl_parent:
                    continue
                child_profiles = profiles[tbl_child]
                parent_profiles = profiles[tbl_parent]
                if not child_profiles or not parent_profiles:
                    continue
                for col_child, child in child_profiles.items():
                    if child["non_null_count"] == 0:
                        continue
                    for col_parent, parent in parent_profiles.items():
                        if not parent["is_candidate_key"]:
                            continue
                        if not are_types_compatible(child["type"], parent["type"]):
                            continue
                        name_sim = calculate_name_similarity(
                            col_child, col_parent, tbl_child, tbl_parent
                        )
                        if name_sim < 0.65:
                            continue
                        candidate_count += 1
                        overlap_started = time.perf_counter()
                        try:
                            child_q = _quote_identifier(col_child)
                            parent_q = _quote_identifier(col_parent)
                            overlap = conn.execute(
                                f"""
                                SELECT
                                    COUNT(DISTINCT c.{child_q}),
                                    COUNT(DISTINCT CASE
                                        WHEN p.{parent_q} IS NOT NULL THEN c.{child_q}
                                    END)
                                FROM {_quote_identifier(tbl_child)} c
                                LEFT JOIN {_quote_identifier(tbl_parent)} p
                                  ON c.{child_q} = p.{parent_q}
                                WHERE c.{child_q} IS NOT NULL
                                """
                            ).fetchone()
                            child_distinct = int(overlap[0] or 0)
                            overlap_distinct = int(overlap[1] or 0)
                            if child_distinct == 0:
                                continue
                            overlap_ratio = overlap_distinct / child_distinct
                            overlap_count += 1
                            if overlap_ratio < 0.90:
                                continue

                            is_child_unique = (
                                child["distinct_count"] == child["non_null_count"]
                                and child["non_null_count"] / child["row_count"] >= 0.95
                            )
                            cardinality = (
                                "one-to-one"
                                if is_child_unique
                                else "many-to-one"
                            )
                            evidence = {
                                "name_similarity": round(name_sim, 3),
                                "child_distinct_values": child_distinct,
                                "overlapping_distinct_values": overlap_distinct,
                                "child_null_ratio": round(child["null_ratio"], 3),
                                "parent_unique": True,
                            }
                            confidence = round(
                                min(
                                    1.0,
                                    0.40 * name_sim
                                    + 0.40 * overlap_ratio
                                    + 0.20,
                                ),
                                3,
                            )
                            rel_id = f"{tbl_child}.{col_child}->{tbl_parent}.{col_parent}"
                            existing_status = existing_status_map.get(rel_id)
                            status = existing_status or (
                                "confirmed" if confidence >= 0.80 else "likely"
                            )
                            detected.append(
                                {
                                    "id": rel_id,
                                    "from_table": tbl_child,
                                    "from_column": col_child,
                                    "to_table": tbl_parent,
                                    "to_column": col_parent,
                                    "confidence": confidence,
                                    "overlap_ratio": round(overlap_ratio, 3),
                                    "referential_integrity": round(overlap_ratio * 100, 2),
                                    "cardinality": cardinality,
                                    "status": status,
                                    "classification": "confirmed"
                                    if status == "confirmed"
                                    else "likely",
                                    "evidence": evidence,
                                }
                            )
                        except Exception as exc:
                            LOGGER.debug(
                                "Error checking overlap for %s.%s vs %s.%s: %s",
                                tbl_child,
                                col_child,
                                tbl_parent,
                                col_parent,
                                exc,
                            )
                        finally:
                            LOGGER.debug(
                                "relationship stage=overlap child=%s.%s parent=%s.%s elapsed=%.3fs",
                                tbl_child,
                                col_child,
                                tbl_parent,
                                col_parent,
                                time.perf_counter() - overlap_started,
                            )

        LOGGER.info(
            "relationship stage=candidate_scan candidates=%d overlaps=%d detected=%d elapsed=%.3fs",
            candidate_count,
            overlap_count,
            len(detected),
            time.perf_counter() - started,
        )
        junction_tables: dict[str, set[str]] = {}
        for relation in detected:
            junction_tables.setdefault(relation["from_table"], set()).add(relation["to_table"])
        for relation in detected:
            if len(junction_tables.get(relation["from_table"], set())) >= 2:
                relation["evidence"]["junction_table_candidate"] = True
                relation["evidence"]["many_to_many_candidate"] = True

    # --- Write-only persist phase (separate connection to avoid write lock conflicts) ---
    if auto_persist and detected:
        from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
            ensure_relationships_table(conn)
            for rel in detected:
                conn.execute(
                    """
                    INSERT INTO _table_relationships (id, from_table, from_column, to_table, to_column, confidence, overlap_ratio, cardinality, status, evidence, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, current_timestamp)
                    ON CONFLICT (id) DO UPDATE SET
                        confidence = EXCLUDED.confidence,
                        overlap_ratio = EXCLUDED.overlap_ratio,
                        cardinality = EXCLUDED.cardinality,
                        evidence = EXCLUDED.evidence,
                        status = CASE WHEN _table_relationships.status IN ('confirmed', 'rejected') THEN _table_relationships.status ELSE EXCLUDED.status END
                    """,
                    [
                        rel["id"],
                        rel["from_table"],
                        rel["from_column"],
                        rel["to_table"],
                        rel["to_column"],
                        rel["confidence"],
                        rel["overlap_ratio"],
                        rel["cardinality"],
                        rel["status"],
                        json.dumps(rel.get("evidence", {})),
                    ],
                )
            LOGGER.info(
                "relationship stage=persistence relationships=%d elapsed=%.3fs",
                len(detected),
                time.perf_counter() - started,
            )

    return detected


def get_relationships(database_path: str, status: str | None = None) -> list[dict[str, Any]]:
    """Retrieve relationships from _table_relationships metadata table."""
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
        try:
            query = """
                SELECT id, from_table, from_column, to_table, to_column,
                       confidence, overlap_ratio, cardinality, status, evidence, created_at
                FROM _table_relationships
            """
            params: list[Any] = []
            if status:
                query += " WHERE status = ?"
                params.append(status)
            query += " ORDER BY confidence DESC"
            try:
                rows = conn.execute(query, params).fetchall()
                cols = ["id", "from_table", "from_column", "to_table", "to_column", "confidence", "overlap_ratio", "cardinality", "status", "evidence", "created_at"]
            except Exception:
                legacy_query = query.replace(", evidence", "")
                rows = conn.execute(legacy_query, params).fetchall()
                cols = ["id", "from_table", "from_column", "to_table", "to_column", "confidence", "overlap_ratio", "cardinality", "status", "created_at"]
            results = []
            for r in rows:
                rec = dict(zip(cols, r))
                try:
                    rec["evidence"] = json.loads(rec.get("evidence") or "{}")
                except (TypeError, json.JSONDecodeError):
                    rec["evidence"] = {}
                if isinstance(rec["created_at"], datetime):
                    rec["created_at"] = rec["created_at"].isoformat()
                results.append(rec)
            return results
        except Exception:
            return []


def update_relationship_status(database_path: str, rel_id: str, status: str) -> bool:
    """Update status of a relationship ('confirmed', 'suggested', 'rejected')."""
    if status not in ("confirmed", "suggested", "rejected"):
        raise ValueError(f"Invalid relationship status: {status}")
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
        ensure_relationships_table(conn)
        conn.execute(
            "UPDATE _table_relationships SET status = ? WHERE id = ?",
            [status, rel_id],
        )
        return True


def save_relationship(database_path: str, rel: dict[str, Any]) -> None:
    """Save or update a relationship manually."""
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
        ensure_relationships_table(conn)
        rel_id = rel.get("id") or f"{rel['from_table']}.{rel['from_column']}->{rel['to_table']}.{rel['to_column']}"
        conn.execute(
            """
            INSERT INTO _table_relationships (id, from_table, from_column, to_table, to_column, confidence, overlap_ratio, cardinality, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, current_timestamp)
            ON CONFLICT (id) DO UPDATE SET
                from_table = EXCLUDED.from_table,
                from_column = EXCLUDED.from_column,
                to_table = EXCLUDED.to_table,
                to_column = EXCLUDED.to_column,
                confidence = EXCLUDED.confidence,
                overlap_ratio = EXCLUDED.overlap_ratio,
                cardinality = EXCLUDED.cardinality,
                status = EXCLUDED.status
            """,
            [
                rel_id,
                rel["from_table"],
                rel["from_column"],
                rel["to_table"],
                rel["to_column"],
                rel.get("confidence", 1.0),
                rel.get("overlap_ratio", 1.0),
                rel.get("cardinality", "many-to-one"),
                rel.get("status", "confirmed"),
            ],
        )


def delete_relationship(database_path: str, rel_id: str) -> bool:
    """Delete a relationship by ID."""
    from app.mcp.duckdb_tool import duckdb_connection

    with duckdb_connection(database_path) as conn:
        ensure_relationships_table(conn)
        conn.execute("DELETE FROM _table_relationships WHERE id = ?", [rel_id])
        return True
