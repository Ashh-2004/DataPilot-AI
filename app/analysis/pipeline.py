"""Auto-analysis pipeline orchestrating data cleaning, profiling, classification, dynamic planning, execution, report assembly, DuckDB loading, and Redis caching."""

from contextlib import nullcontext
import json
import logging
import os
import threading
import time
from typing import Any

import duckdb
import pandas as pd
import redis

from app.analysis.analysis_planner import AnalysisPlanner
from app.analysis.analysis_runner import AnalysisRunner
from app.analysis.dataclasses import Report
from app.analysis.dataset_classifier import DatasetClassifier
from app.analysis.dataset_profiler import DatasetProfiler
from app.analysis.report_builder import ReportBuilder
from app.services.cleaning import CleaningResult, clean_dataset

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("datapilot.pipeline")

# In-memory cache fallback for Redis-less environments
MEMORY_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()
_REDIS_AVAILABLE: bool | None = None
_REDIS_LAST_CHECK = 0.0
_REDIS_RECHECK_INTERVAL = 60.0
_REDIS_WARNING_LOGGED = False


def _timed_call(stage: str, callback):
    """Run a pipeline stage and log its elapsed time."""
    started = time.perf_counter()
    try:
        return callback()
    finally:
        logger.info("pipeline stage=%s elapsed=%.3fs", stage, time.perf_counter() - started)


class AutoAnalysisPipeline:
    """Orchestrates end-to-end dataset auto-analysis report generation and database seeding."""

    def __init__(
        self,
        duckdb_path: str | None = None,
        redis_host: str | None = None,
        redis_port: int | None = None,
        neo4j_tool: Any = None,
        duckdb_tool: Any = None,
    ) -> None:
        self.duckdb_path = duckdb_path or os.getenv("DUCKDB_PATH", "./data/datapilot.duckdb")
        self.redis_host = redis_host or os.getenv("REDIS_HOST", "localhost")
        self.redis_port = redis_port or int(os.getenv("REDIS_PORT", 6379))
        self.neo4j_tool = neo4j_tool
        self.duckdb_tool = duckdb_tool

    def _get_redis_client(self):
        """Return a healthy Redis client, probing an unavailable server at most once per minute."""
        global _REDIS_AVAILABLE, _REDIS_LAST_CHECK, _REDIS_WARNING_LOGGED
        now = time.monotonic()
        if _REDIS_AVAILABLE is False and now - _REDIS_LAST_CHECK < _REDIS_RECHECK_INTERVAL:
            return None
        try:
            redis_url = os.getenv("REDIS_URL")
            client = (
                redis.Redis.from_url(
                    redis_url,
                    socket_connect_timeout=1,
                    socket_timeout=1,
                    retry_on_timeout=False,
                )
                if redis_url
                else redis.Redis(
                    host=self.redis_host,
                    port=self.redis_port,
                    db=0,
                    socket_connect_timeout=1,
                    socket_timeout=1,
                    retry_on_timeout=False,
                )
            )
            client.ping()
            _REDIS_AVAILABLE = True
            _REDIS_WARNING_LOGGED = False
            return client
        except Exception as exc:
            _REDIS_AVAILABLE = False
            _REDIS_LAST_CHECK = now
            if not _REDIS_WARNING_LOGGED:
                logger.info("Redis unavailable; using in-memory cache: %s", exc)
                _REDIS_WARNING_LOGGED = True
            return None

    def run(
        self,
        df: pd.DataFrame,
        table_name: str = "user_data",
        use_llm: bool | None = None,
        neo4j_tool: Any = None,
        cleaning_result: CleaningResult | None = None,
    ) -> Report:
        """Run complete auto-analysis pipeline with detailed step logging and Redis state persistence."""
        if use_llm is None:
            use_llm = os.getenv("DATAPILOT_UPLOAD_USE_LLM", "false").strip().lower() in {"1", "true", "yes"}

        if cleaning_result is None:
            cleaning_result = _timed_call("cleaning", lambda: clean_dataset(df, source_name=table_name))
        df_clean = cleaning_result.cleaned_df
        self.last_cleaning_result = cleaning_result
        profile = _timed_call("profiling", lambda: DatasetProfiler.profile(df_clean))

        try:
            classifier = DatasetClassifier()
            classification = _timed_call(
                "classification",
                lambda: classifier.classify(df_clean, profile, use_llm=use_llm),
            )
        except Exception as exc:
            logger.warning("Classification failed (%s); using generic fallback", exc)
            classification = {
                "dataset_type": "generic",
                "key_entity": "record",
                "id_column": None,
                "date_columns": [],
                "value_columns": [],
                "status_column": None,
                "group_columns": [],
                "confidence": 0.0,
                "reasoning": "Classification failed, using generic analyzer",
            }

        from app.mcp.duckdb_tool import frame_to_serializable_records
        sample_dict = _timed_call("sample_serialization", lambda: frame_to_serializable_records(df_clean.head(5)))
        sample_json = json.dumps(sample_dict)

        # Update in-memory fallback (table-scoped + latest) under lock
        with _CACHE_LOCK:
            MEMORY_CACHE[f"dataset_profile:{table_name}"] = profile
            MEMORY_CACHE[f"dataset_classification:{table_name}"] = classification
            MEMORY_CACHE[f"data_sample:{table_name}"] = sample_dict
            MEMORY_CACHE["dataset_profile"] = profile
            MEMORY_CACHE["dataset_classification"] = classification
            MEMORY_CACHE["data_sample"] = sample_dict

        r = self._get_redis_client()
        if r is not None:
            try:
                r.set(f"dataset_profile:{table_name}", json.dumps(profile))
                r.set(f"dataset_classification:{table_name}", json.dumps(classification))
                r.set(f"data_sample:{table_name}", sample_json)
                r.set("dataset_profile", json.dumps(profile))
                r.set("dataset_classification", json.dumps(classification))
                r.set("data_sample", sample_json)
                logger.info("Successfully persisted dataset metadata to Redis")
            except Exception as exc:
                logger.info("Redis persistence failed; relying on in-memory cache: %s", exc)

        tasks = _timed_call("analysis_planning", lambda: AnalysisPlanner.plan(profile, classification))

        results = _timed_call(
            "analysis_execution",
            lambda: AnalysisRunner.run_all(df_clean, tasks, profile, classification),
        )

        builder = ReportBuilder()
        report = _timed_call(
            "report_building",
            lambda: builder.build(results, classification, profile, use_llm=use_llm),
        )
        report.quality_health = profile.get("quality_health") or DatasetProfiler().quality_score(df)

        try:
            _timed_call("duckdb_load", lambda: self._load_into_duckdb(df, df_clean, table_name, cleaning_result))
        except Exception as exc:
            logger.error("Fatal: Failed to load clean dataset into DuckDB: %s", exc)
            raise RuntimeError(f"DuckDB database load failed: {exc}") from exc

        created_local_neo4j = False
        if neo4j_tool is None:
            neo4j_tool = self.neo4j_tool
        if neo4j_tool is None:
            try:
                from app.mcp.neo4j_tool import Neo4jTool

                neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
                neo4j_user = os.getenv("NEO4J_USER", "neo4j")
                neo4j_pass = os.getenv("NEO4J_PASSWORD", "datapilot")
                neo4j_tool = Neo4jTool(neo4j_uri, neo4j_user, neo4j_pass)
                created_local_neo4j = True
            except Exception as exc:
                logger.warning("Could not initialize Neo4jTool: %s", exc)
                neo4j_tool = None

        kg_result = {}
        if neo4j_tool is not None:
            try:
                kg_result = _timed_call(
                    "knowledge_graph",
                    lambda: neo4j_tool.build_knowledge_graph(
                        df,
                        table_name,
                        profile=profile,
                        classification=classification,
                    ),
                )
            except Exception as exc:
                logger.warning("Failed to build knowledge graph: %s", exc)
                kg_result = {"nodes_created": 0, "relationships_created": 0, "entities": []}
            finally:
                if created_local_neo4j:
                    try:
                        neo4j_tool.close()
                    except Exception:
                        pass

        report.knowledge_graph = kg_result

        with _CACHE_LOCK:
            MEMORY_CACHE[f"knowledge_graph:{table_name}"] = kg_result
            MEMORY_CACHE["knowledge_graph"] = kg_result
        if r is not None:
            try:
                r.set(f"knowledge_graph:{table_name}", json.dumps(kg_result))
                r.set("knowledge_graph", json.dumps(kg_result))
            except Exception:
                pass

        logger.debug("Step 9: Caching Report to Redis key 'latest_report:%s'...", table_name)
        self._cache_report(report, table_name=table_name)

        logger.info("AutoAnalysisPipeline completed successfully. Report title: '%s'", report.title)
        return report

    def _load_into_duckdb(
        self,
        df_raw: pd.DataFrame,
        df_clean: pd.DataFrame,
        table_name: str,
        cleaning_result: CleaningResult | None = None,
    ) -> None:
        """Load untouched raw table (<table_name>__raw), clean table, and cleaning metadata into DuckDB."""
        db_dir = os.path.dirname(self.duckdb_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        raw_table = f"{table_name}__raw"
        lock_ctx = self.duckdb_tool._lock if (self.duckdb_tool is not None and hasattr(self.duckdb_tool, "_lock")) else nullcontext()
        with lock_ctx:
            from app.mcp.duckdb_tool import duckdb_connection

            with duckdb_connection(self.duckdb_path) as conn:
                conn.begin()
                try:
                    conn.register("df_raw_temp", df_raw)
                    conn.execute(f'CREATE OR REPLACE TABLE "{raw_table}" AS SELECT * FROM df_raw_temp')
                    conn.register("df_temp", df_clean)
                    conn.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM df_temp')
                    if cleaning_result is not None:
                        conn.execute("""
                            CREATE TABLE IF NOT EXISTS _cleaning_reports (
                                table_name VARCHAR PRIMARY KEY,
                                report JSON,
                                created_at TIMESTAMP DEFAULT current_timestamp
                            )
                        """)
                        conn.execute("""
                            CREATE TABLE IF NOT EXISTS _column_mappings (
                                table_name VARCHAR PRIMARY KEY,
                                mapping JSON,
                                created_at TIMESTAMP DEFAULT current_timestamp
                            )
                        """)
                        conn.execute(
                            """INSERT OR REPLACE INTO _cleaning_reports (table_name, report, created_at)
                               VALUES (?, ?::JSON, current_timestamp)""",
                            [table_name, json.dumps(cleaning_result.report, default=str)],
                        )
                        conn.execute(
                            """INSERT OR REPLACE INTO _column_mappings (table_name, mapping, created_at)
                               VALUES (?, ?::JSON, current_timestamp)""",
                            [table_name, json.dumps(cleaning_result.column_mapping, default=str)],
                        )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
            if self.duckdb_tool is not None and hasattr(self.duckdb_tool, "_invalidate_caches"):
                self.duckdb_tool._invalidate_caches()

    def _cache_report(self, report: Report, table_name: str | None = None) -> None:
        """Store Report dictionary in Redis with fallback to in-memory dictionary."""
        report_dict = report.to_dict()
        with _CACHE_LOCK:
            if table_name:
                MEMORY_CACHE[f"latest_report:{table_name}"] = report_dict
            MEMORY_CACHE["latest_report"] = report_dict
        r = self._get_redis_client()
        if r is not None:
            try:
                serialized = json.dumps(report_dict)
                if table_name:
                    r.set(f"latest_report:{table_name}", serialized)
                r.set("latest_report", serialized)
                logger.info("Successfully cached report in Redis")
            except Exception as exc:
                logger.info("Redis cache write failed; stored in-memory cache: %s", exc)
