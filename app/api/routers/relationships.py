"""Cross-table relationship detection and Neo4j knowledge graph sync endpoints."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.api.auth import require_admin_auth

router = APIRouter()


class RelationshipModel(BaseModel):
    """Payload for creating or updating cross-table relationships."""

    id: str | None = None
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    confidence: float = 1.0
    overlap_ratio: float = 1.0
    cardinality: str = "many-to-one"
    status: str = "confirmed"


@router.get("/relationships")
def list_relationships(request: Request, status: str | None = None) -> JSONResponse:
    """Retrieve detected or confirmed cross-table relationships."""
    rels = request.app.state.datapilot.duckdb_tool.get_relationships(status=status)
    return JSONResponse(
        content=jsonable_encoder(
            rels,
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
    )


@router.post("/relationships/detect")
def trigger_relationship_detection(request: Request) -> JSONResponse:
    """Trigger cross-table foreign key relationship detection on all user tables."""
    dp = request.app.state.datapilot
    detected = dp.duckdb_tool.detect_relationships(auto_persist=True)
    dp.neo4j_tool.sync_relationships(dp.duckdb_tool.get_relationships())
    return JSONResponse(
        content=jsonable_encoder(
            detected,
            custom_encoder={pd.Timestamp: lambda ts: ts.isoformat()},
        )
    )


@router.post("/relationships")
def create_or_update_relationship(rel: RelationshipModel, request: Request) -> dict[str, str]:
    """Create or update a cross-table relationship."""
    dp = request.app.state.datapilot
    rel_dict = rel.model_dump() if hasattr(rel, "model_dump") else rel.dict()
    dp.duckdb_tool.save_relationship(rel_dict)
    dp.neo4j_tool.sync_relationships(dp.duckdb_tool.get_relationships())
    return {
        "message": "Relationship saved successfully.",
        "id": rel.id or f"{rel.from_table}.{rel.from_column}->{rel.to_table}.{rel.to_column}",
    }


@router.post("/relationships/{rel_id:path}/confirm")
def confirm_relationship(rel_id: str, request: Request) -> dict[str, str]:
    """Confirm a detected cross-table relationship."""
    dp = request.app.state.datapilot
    dp.duckdb_tool.update_relationship_status(rel_id, "confirmed")
    dp.neo4j_tool.sync_relationships(dp.duckdb_tool.get_relationships())
    return {"message": f"Relationship '{rel_id}' confirmed."}


@router.post("/relationships/{rel_id:path}/reject")
def reject_relationship(rel_id: str, request: Request) -> dict[str, str]:
    """Reject a detected cross-table relationship."""
    dp = request.app.state.datapilot
    dp.duckdb_tool.update_relationship_status(rel_id, "rejected")
    dp.neo4j_tool.sync_relationships(
        [{"id": rel_id, "from_table": "", "from_column": "", "to_table": "", "to_column": "", "status": "rejected"}]
    )
    return {"message": f"Relationship '{rel_id}' rejected."}


@router.delete("/relationships/{rel_id:path}", dependencies=[Depends(require_admin_auth)])
def delete_relationship_endpoint(rel_id: str, request: Request) -> dict[str, str]:
    """Delete a cross-table relationship."""
    dp = request.app.state.datapilot
    dp.duckdb_tool.delete_relationship(rel_id)
    dp.neo4j_tool.delete_relationship_edge(rel_id)
    return {"message": f"Relationship '{rel_id}' deleted."}
