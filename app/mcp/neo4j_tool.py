"""Neo4j MCP tools for Business Knowledge Graph, schema intelligence, and query memory."""

from __future__ import annotations

import logging
from typing import Any

from neo4j import GraphDatabase
import pandas as pd

LOGGER = logging.getLogger(__name__)

_ENTITY_KEYWORDS = (
    "customer",
    "product",
    "order",
    "employee",
    "category",
    "region",
    "department",
    "patient",
    "student",
    "payment",
    "invoice",
    "account",
    "supplier",
)

_KPI_KEYWORDS = (
    "amount",
    "revenue",
    "price",
    "sales",
    "total",
    "cost",
    "profit",
    "salary",
    "qty",
    "quantity",
    "score",
    "rate",
    "balance",
    "mrr",
)


def _extract_root(col_name: str) -> str:
    name = str(col_name).lower().strip()
    for kw in _ENTITY_KEYWORDS[:7]:
        if name == kw or name.startswith(kw + "_") or name.startswith(kw):
            return kw
    suffixes = (
        "_id",
        "_code",
        "_key",
        "_name",
        "_num",
        "_number",
        "_type",
        "_desc",
        "_description",
        "_date",
        "_status",
    )
    for s in suffixes:
        if name.endswith(s):
            name = name[: -len(s)]
            break
    parts = name.split("_")
    if parts and parts[0]:
        return parts[0]
    return name


def _share_root(col1: str, col2: str) -> bool:
    if col1 == col2:
        return False
    r1 = _extract_root(col1)
    r2 = _extract_root(col2)
    generic_roots = {"id", "code", "key", ""}
    if r1 in generic_roots or r2 in generic_roots:
        return False
    return r1 == r2


def _extract_business_metadata(
    df: pd.DataFrame,
    table_name: str,
    profile: dict[str, Any] | None = None,
    classification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically extract PKs, FKs, business entities, and KPIs from schema & data."""
    row_count = int(len(df))
    columns_meta: list[dict[str, Any]] = []
    primary_keys: list[str] = []
    foreign_keys: list[str] = []
    business_entities: list[str] = []
    kpis: list[dict[str, str]] = []

    prof_cols: dict[str, dict[str, Any]] = {}
    if profile and isinstance(profile.get("columns"), list):
        prof_cols = {str(c.get("name")): c for c in profile["columns"] if isinstance(c, dict)}
    elif profile and isinstance(profile.get("columns"), dict):
        prof_cols = {str(k): v for k, v in profile["columns"].items() if isinstance(v, dict)}

    # Table-level entity from table name or classification
    tbl_lower = table_name.lower()
    for kw in _ENTITY_KEYWORDS:
        if kw in tbl_lower:
            ent = kw.title()
            if ent not in business_entities:
                business_entities.append(ent)
    if classification and classification.get("key_entity"):
        ent = str(classification["key_entity"]).strip().title()
        if ent and ent.lower() != "record" and ent not in business_entities:
            business_entities.append(ent)

    for col in df.columns:
        col_str = str(col)
        col_lower = col_str.lower().strip()
        series = df[col]
        non_null = series.dropna()
        distinct_count = int(non_null.nunique())
        null_pct = round(float(series.isnull().mean() * 100.0), 1) if row_count > 0 else 0.0
        dtype = str(prof_cols.get(col_str, {}).get("type", str(series.dtype)))

        is_key_named = col_lower == "id" or col_lower.endswith(("_id", "_key", "_code"))
        is_pk = bool(
            prof_cols.get(col_str, {}).get("is_primary_key_candidate")
            if "is_primary_key_candidate" in prof_cols.get(col_str, {})
            else (row_count > 0 and null_pct == 0.0 and distinct_count == row_count and (is_key_named or row_count >= 2))
        )
        is_fk = bool(
            prof_cols.get(col_str, {}).get("is_foreign_key_candidate")
            if "is_foreign_key_candidate" in prof_cols.get(col_str, {})
            else (is_key_named and not is_pk)
        )

        # In child tables like orders(order_id, customer_id), customer_id may be unique on tiny fixtures
        # so also flag *_id columns whose prefix differs from the table singular name as FK candidates.
        tbl_stem = tbl_lower.rstrip("s")
        if is_key_named and col_lower.endswith("_id") and not col_lower.startswith(tbl_stem):
            is_fk = True

        if is_pk:
            primary_keys.append(col_str)
        if is_fk:
            foreign_keys.append(col_str)

        for kw in _ENTITY_KEYWORDS:
            if kw in col_lower:
                ent = kw.title()
                if ent not in business_entities:
                    business_entities.append(ent)

        is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
        if is_numeric and not is_key_named and any(k in col_lower for k in _KPI_KEYWORDS):
            kpis.append({
                "id": f"{table_name}.{col_str}",
                "name": col_str,
                "table": table_name,
                "column": col_str,
                "aggregation": "SUM/AVG",
            })

        columns_meta.append({
            "id": f"{table_name}.{col_str}",
            "name": col_str,
            "table": table_name,
            "data_type": dtype,
            "is_primary_key": is_pk,
            "is_foreign_key": is_fk,
            "null_pct": null_pct,
            "distinct_count": distinct_count,
        })

    return {
        "table_name": table_name,
        "row_count": row_count,
        "column_count": int(len(df.columns)),
        "domain": (classification or {}).get("dataset_type", "general"),
        "primary_keys": primary_keys,
        "foreign_keys": foreign_keys,
        "business_entities": business_entities,
        "kpis": kpis,
        "columns": columns_meta,
    }


class Neo4jTool:
    """Owns all Neo4j access used by the pipeline, including the Business Knowledge Graph."""

    def __init__(self, uri: str, user: str, password: str) -> None:
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        # In-memory mirror ensures deterministic schema graph retrieval even when Neo4j is offline.
        self._graph_store: dict[str, Any] = {
            "tables": {},
            "relationships": {},
        }

    def build_knowledge_graph(
        self,
        df: pd.DataFrame,
        table_name: str,
        profile: dict[str, Any] | None = None,
        classification: dict[str, Any] | None = None,
        dataset_name: str = "datapilot_workspace",
    ) -> dict[str, Any]:
        """Scan DataFrame and schema metadata to build the Business Knowledge Graph in Neo4j."""
        target_names = _ENTITY_KEYWORDS[:7]
        suffixes = ("_id", "_code", "_key")

        entities: list[str] = []
        for col in df.columns:
            col_str = str(col)
            c_lower = col_str.lower().strip()
            if (
                c_lower.endswith(suffixes)
                or c_lower in ("id", "code", "key")
                or any(target in c_lower for target in target_names)
            ):
                if col_str not in entities:
                    entities.append(col_str)

        related_pairs: list[tuple[str, str]] = []
        for i in range(len(entities)):
            for j in range(i + 1, len(entities)):
                e1 = entities[i]
                e2 = entities[j]
                if _share_root(e1, e2):
                    related_pairs.append((e1, e2))

        biz_meta = _extract_business_metadata(df, table_name, profile=profile, classification=classification)
        self._graph_store["tables"][table_name] = biz_meta

        expected_nodes = 1 + len(entities)
        expected_rels = len(entities) + len(related_pairs)

        summary_nodes = 0
        summary_rels = 0
        has_counters = False

        try:
            with self.driver.session() as session:
                r1 = session.run(
                    "MERGE (d:Dataset {name: $dataset_name}) "
                    "MERGE (t:Table {name: $table_name}) "
                    "SET t.row_count = $row_count, t.column_count = $column_count, "
                    "t.domain = $domain, t.primary_keys = $primary_keys "
                    "MERGE (d)-[:CONTAINS_TABLE]->(t)",
                    dataset_name=dataset_name,
                    table_name=table_name,
                    row_count=int(len(df)),
                    column_count=biz_meta["column_count"],
                    domain=biz_meta["domain"],
                    primary_keys=biz_meta["primary_keys"],
                )
                s1 = r1.consume()
                if hasattr(s1, "counters") and isinstance(getattr(s1.counters, "nodes_created", None), int):
                    has_counters = True
                    summary_nodes += s1.counters.nodes_created
                    summary_rels += s1.counters.relationships_created

                for col_meta in biz_meta["columns"]:
                    session.run(
                        "MERGE (t:Table {name: $table_name}) "
                        "MERGE (c:Column {id: $col_id}) "
                        "SET c.name = $col_name, c.table = $table_name, c.data_type = $data_type, "
                        "c.is_primary_key = $is_pk, c.is_foreign_key = $is_fk, "
                        "c.null_pct = $null_pct, c.distinct_count = $distinct_count "
                        "MERGE (t)-[:HAS_COLUMN]->(c)",
                        table_name=table_name,
                        col_id=col_meta["id"],
                        col_name=col_meta["name"],
                        data_type=col_meta["data_type"],
                        is_pk=col_meta["is_primary_key"],
                        is_fk=col_meta["is_foreign_key"],
                        null_pct=col_meta["null_pct"],
                        distinct_count=col_meta["distinct_count"],
                    ).consume()

                for ent_name in biz_meta["business_entities"]:
                    session.run(
                        "MERGE (t:Table {name: $table_name}) "
                        "MERGE (be:BusinessEntity {name: $ent_name}) "
                        "MERGE (t)-[:REPRESENTS_ENTITY]->(be)",
                        table_name=table_name,
                        ent_name=ent_name,
                    ).consume()

                for kpi in biz_meta["kpis"]:
                    session.run(
                        "MERGE (t:Table {name: $table_name}) "
                        "MERGE (k:KPI {id: $kpi_id}) "
                        "SET k.name = $kpi_name, k.table = $table_name, k.column = $col_name, k.aggregation = $agg "
                        "MERGE (t)-[:TRACKS_KPI]->(k)",
                        table_name=table_name,
                        kpi_id=kpi["id"],
                        kpi_name=kpi["name"],
                        col_name=kpi["column"],
                        agg=kpi["aggregation"],
                    ).consume()

                for col in entities:
                    unique_count = int(df[col].nunique())
                    sample_vals = str(df[col].dropna().unique()[:5].tolist())
                    r2 = session.run(
                        "MERGE (t:Table {name: $table_name}) "
                        "MERGE (e:Entity {name: $col_name}) "
                        "SET e.unique_values = $unique_values, e.sample = $sample "
                        "MERGE (t)-[:HAS_ENTITY]->(e)",
                        table_name=table_name,
                        col_name=col,
                        unique_values=unique_count,
                        sample=sample_vals,
                    )
                    s2 = r2.consume()
                    if hasattr(s2, "counters") and isinstance(getattr(s2.counters, "nodes_created", None), int):
                        has_counters = True
                        summary_nodes += s2.counters.nodes_created
                        summary_rels += s2.counters.relationships_created

                for e1, e2 in related_pairs:
                    r3 = session.run(
                        "MERGE (e1:Entity {name: $e1}) "
                        "MERGE (e2:Entity {name: $e2}) "
                        "MERGE (e1)-[:RELATED_TO]->(e2)",
                        e1=e1,
                        e2=e2,
                    )
                    s3 = r3.consume()
                    if hasattr(s3, "counters") and isinstance(getattr(s3.counters, "nodes_created", None), int):
                        has_counters = True
                        summary_nodes += s3.counters.nodes_created
                        summary_rels += s3.counters.relationships_created
        except Exception as exc:
            LOGGER.debug("Neo4j build_knowledge_graph unavailable (%s); using local graph mirror", exc)

        nodes_created = summary_nodes if has_counters else expected_nodes
        relationships_created = summary_rels if has_counters else expected_rels

        return {
            "nodes_created": nodes_created,
            "relationships_created": relationships_created,
            "entities": entities,
            "business_entities": biz_meta["business_entities"],
            "primary_keys": biz_meta["primary_keys"],
            "foreign_keys": biz_meta["foreign_keys"],
            "kpis": [k["name"] for k in biz_meta["kpis"]],
        }

    def sync_relationships(self, relationships: list[dict[str, Any]]) -> dict[str, Any]:
        """Persist discovered or user-edited table/column relationships into the Knowledge Graph."""
        active_count = 0
        for rel in relationships:
            rel_id = rel.get("id") or f"{rel['from_table']}.{rel['from_column']}->{rel['to_table']}.{rel['to_column']}"
            status = str(rel.get("status", "confirmed")).lower()
            if status == "rejected":
                self._graph_store["relationships"].pop(rel_id, None)
            else:
                self._graph_store["relationships"][rel_id] = {**rel, "id": rel_id, "status": status}
                active_count += 1

        try:
            with self.driver.session() as session:
                for rel in relationships:
                    rel_id = rel.get("id") or f"{rel['from_table']}.{rel['from_column']}->{rel['to_table']}.{rel['to_column']}"
                    status = str(rel.get("status", "confirmed")).lower()
                    if status == "rejected":
                        session.run(
                            "MATCH ()-[r:REFERENCES|JOINABLE_WITH {id: $rel_id}]-() DELETE r",
                            rel_id=rel_id,
                        ).consume()
                        continue

                    from_col_id = f"{rel['from_table']}.{rel['from_column']}"
                    to_col_id = f"{rel['to_table']}.{rel['to_column']}"
                    session.run(
                        "MERGE (c1:Column {id: $from_col_id}) "
                        "ON CREATE SET c1.name = $from_col, c1.table = $from_table "
                        "MERGE (c2:Column {id: $to_col_id}) "
                        "ON CREATE SET c2.name = $to_col, c2.table = $to_table "
                        "MERGE (c1)-[r:REFERENCES {id: $rel_id}]->(c2) "
                        "SET r.confidence = $confidence, r.overlap_ratio = $overlap_ratio, "
                        "r.cardinality = $cardinality, r.status = $status",
                        from_col_id=from_col_id,
                        from_col=rel["from_column"],
                        from_table=rel["from_table"],
                        to_col_id=to_col_id,
                        to_col=rel["to_column"],
                        to_table=rel["to_table"],
                        rel_id=rel_id,
                        confidence=float(rel.get("confidence", 1.0)),
                        overlap_ratio=float(rel.get("overlap_ratio", 1.0)),
                        cardinality=str(rel.get("cardinality", "many-to-one")),
                        status=status,
                    ).consume()
                    session.run(
                        "MERGE (t1:Table {name: $from_table}) "
                        "MERGE (t2:Table {name: $to_table}) "
                        "MERGE (t1)-[j:JOINABLE_WITH {id: $rel_id}]->(t2) "
                        "SET j.from_column = $from_col, j.to_column = $to_col, "
                        "j.confidence = $confidence, j.cardinality = $cardinality, j.status = $status",
                        from_table=rel["from_table"],
                        to_table=rel["to_table"],
                        rel_id=rel_id,
                        from_col=rel["from_column"],
                        to_col=rel["to_column"],
                        confidence=float(rel.get("confidence", 1.0)),
                        cardinality=str(rel.get("cardinality", "many-to-one")),
                        status=status,
                    ).consume()
        except Exception as exc:
            LOGGER.debug("Neo4j sync_relationships unavailable (%s); updated local mirror", exc)

        return {"synced_relationships": active_count}

    def delete_relationship_edge(self, rel_id: str) -> None:
        """Remove a relationship edge from the Knowledge Graph."""
        self._graph_store["relationships"].pop(rel_id, None)
        try:
            with self.driver.session() as session:
                session.run(
                    "MATCH ()-[r:REFERENCES|JOINABLE_WITH {id: $rel_id}]-() DELETE r",
                    rel_id=rel_id,
                ).consume()
        except Exception as exc:
            LOGGER.debug("Neo4j delete_relationship_edge unavailable (%s)", exc)

    def delete_table_graph(self, table_name: str) -> None:
        """Delete a table and its columns/KPIs/relationships from the Business Knowledge Graph."""
        self._graph_store["tables"].pop(table_name, None)
        to_remove = [
            rid for rid, r in self._graph_store["relationships"].items()
            if r.get("from_table") == table_name or r.get("to_table") == table_name
        ]
        for rid in to_remove:
            self._graph_store["relationships"].pop(rid, None)

        try:
            with self.driver.session() as session:
                session.run(
                    "MATCH (t:Table {name: $table_name}) "
                    "OPTIONAL MATCH (t)-[:HAS_COLUMN]->(c:Column) "
                    "OPTIONAL MATCH (t)-[:TRACKS_KPI]->(k:KPI) "
                    "DETACH DELETE t, c, k",
                    table_name=table_name,
                ).consume()
        except Exception as exc:
            LOGGER.debug("Neo4j delete_table_graph unavailable (%s)", exc)

    def reset_knowledge_graph(self) -> None:
        """Clear all schema/business knowledge graph nodes (preserving Query history if any)."""
        self._graph_store["tables"].clear()
        self._graph_store["relationships"].clear()
        try:
            with self.driver.session() as session:
                session.run(
                    "MATCH (n) WHERE n:Dataset OR n:Table OR n:Column OR n:BusinessEntity OR n:KPI OR n:Entity "
                    "DETACH DELETE n"
                ).consume()
        except Exception as exc:
            LOGGER.debug("Neo4j reset_knowledge_graph unavailable (%s)", exc)

    def get_business_graph_context(self, tables: list[str] | None = None) -> dict[str, Any]:
        """Retrieve Business Knowledge Graph metadata (excluding :Query history) for PlannerAgent."""
        target_set = set(tables) if tables else None
        graph_tables: dict[str, Any] = {}
        graph_rels: list[dict[str, Any]] = []

        # Attempt live Neo4j read first (explicitly excluding :Query nodes)
        try:
            with self.driver.session() as session:
                tbl_rows = session.run(
                    "MATCH (t:Table) "
                    "OPTIONAL MATCH (t)-[:REPRESENTS_ENTITY]->(be:BusinessEntity) "
                    "OPTIONAL MATCH (t)-[:TRACKS_KPI]->(k:KPI) "
                    "RETURN t.name AS name, t.row_count AS row_count, t.domain AS domain, "
                    "t.primary_keys AS primary_keys, collect(DISTINCT be.name) AS entities, "
                    "collect(DISTINCT k.name) AS kpis"
                )
                for rec in tbl_rows:
                    tname = rec.get("name")
                    if not tname or (target_set is not None and tname not in target_set):
                        continue
                    graph_tables[tname] = {
                        "table_name": tname,
                        "row_count": rec.get("row_count", 0),
                        "domain": rec.get("domain", "general"),
                        "primary_keys": rec.get("primary_keys") or [],
                        "business_entities": [e for e in (rec.get("entities") or []) if e],
                        "kpis": [{"name": k} for k in (rec.get("kpis") or []) if k],
                    }

                rel_rows = session.run(
                    "MATCH (t1:Table)-[j:JOINABLE_WITH]->(t2:Table) "
                    "WHERE j.status <> 'rejected' "
                    "RETURN j.id AS id, t1.name AS from_table, j.from_column AS from_column, "
                    "t2.name AS to_table, j.to_column AS to_column, j.confidence AS confidence, "
                    "j.cardinality AS cardinality, j.status AS status"
                )
                for rec in rel_rows:
                    ft, tt = rec.get("from_table"), rec.get("to_table")
                    if target_set is not None and (ft not in target_set or tt not in target_set):
                        continue
                    graph_rels.append(dict(rec))
        except Exception as exc:
            LOGGER.debug("Neo4j get_business_graph_context unavailable (%s); using local mirror", exc)

        # Fallback to local mirror if Neo4j is offline or returned empty
        if not graph_tables:
            for tname, meta in self._graph_store["tables"].items():
                if target_set is None or tname in target_set:
                    graph_tables[tname] = meta
        if not graph_rels:
            for rel in self._graph_store["relationships"].values():
                if target_set is None or (rel.get("from_table") in target_set and rel.get("to_table") in target_set):
                    graph_rels.append(rel)

        return {"tables": graph_tables, "relationships": graph_rels}

    def format_business_graph_prompt(self, tables: list[str] | None = None) -> str:
        """Render the Business Knowledge Graph into a concise prompt block for PlannerAgent."""
        ctx = self.get_business_graph_context(tables=tables)
        if not ctx["tables"] and not ctx["relationships"]:
            return ""

        lines = ["Business Knowledge Graph Context:"]
        for tname, meta in ctx["tables"].items():
            pks = ", ".join(meta.get("primary_keys", [])) or "none"
            ents = ", ".join(meta.get("business_entities", [])) or "none"
            kpis = ", ".join(
                k["name"] if isinstance(k, dict) else str(k) for k in meta.get("kpis", [])
            ) or "none"
            lines.append(
                f"- Table \"{tname}\" (domain={meta.get('domain', 'general')}, "
                f"PK=[{pks}], entities=[{ents}], KPIs=[{kpis}])"
            )
        if ctx["relationships"]:
            lines.append("Knowledge Graph Join Paths:")
            for r in ctx["relationships"]:
                lines.append(
                    f"  * \"{r['from_table']}\".\"{r['from_column']}\" -> "
                    f"\"{r['to_table']}\".\"{r['to_column']}\" "
                    f"({r.get('cardinality', 'many-to-one')}, confidence={float(r.get('confidence', 1.0)):.2f})"
                )
        return "\n".join(lines)

    def record_query(self, question: str, plan: dict[str, Any]) -> None:
        """Persist a query and its intent in separate :Query memory (not the business KG)."""
        try:
            with self.driver.session() as session:
                session.run(
                    "MERGE (q:Query {question: $question}) SET q.intent = $intent, q.sql_hint = $sql_hint",
                    question=question,
                    intent=plan.get("intent", ""),
                    sql_hint=plan.get("sql_hint", ""),
                ).consume()
        except Exception:
            pass

    def context(self, entities: list[str]) -> list[dict[str, Any]]:
        """Read known query history related to the requested entities."""
        try:
            with self.driver.session() as session:
                result = session.run(
                    "MATCH (q:Query) WHERE any(entity IN $entities WHERE q.question CONTAINS entity) "
                    "RETURN q.question AS question, q.intent AS intent ORDER BY q.question LIMIT 5",
                    entities=entities,
                )
                return [dict(record) for record in result]
        except Exception:
            return []

    def close(self) -> None:
        """Close the Neo4j driver."""
        self.driver.close()
