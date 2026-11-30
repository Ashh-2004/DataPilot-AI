"""Phase 6 Batch 4A tests for n8n workflow webhook security and response handling."""

from __future__ import annotations

import json
from pathlib import Path

WORKFLOWS_DIR = Path(__file__).resolve().parents[1] / "infra" / "n8n" / "workflows"


def _load_workflow(filename: str) -> dict:
    path = WORKFLOWS_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def _nodes_by_name(workflow: dict) -> dict[str, dict]:
    return {node["name"]: node for node in workflow["nodes"]}


def _assert_secret_validation_and_401_path(workflow: dict, webhook_name: str, next_node: str) -> None:
    nodes = _nodes_by_name(workflow)
    connections = workflow["connections"]

    webhook = nodes[webhook_name]
    assert webhook["parameters"]["httpMethod"] == "POST"
    assert webhook["parameters"]["responseMode"] == "responseNode"

    # Webhook routes directly to secret validator before any downstream action.
    assert connections[webhook_name]["main"][0] == [
        {"node": "Validate Webhook Secret", "type": "main", "index": 0}
    ]

    validator = nodes["Validate Webhook Secret"]
    assert validator["type"] == "n8n-nodes-base.if"
    assert validator["typeVersion"] == 2
    cond_block = validator["parameters"]["conditions"]
    assert cond_block["combinator"] == "and"
    conds = cond_block["conditions"]
    assert any(
        c["leftValue"] == "={{ $env.N8N_WEBHOOK_SECRET }}"
        and c["operator"] == {"type": "string", "operation": "notEmpty"}
        for c in conds
    )
    assert any(
        c["leftValue"] == "={{ $json.headers['x-datapilot-webhook-secret'] }}"
        and c["rightValue"] == "={{ $env.N8N_WEBHOOK_SECRET }}"
        and c["operator"] == {"type": "string", "operation": "equals"}
        for c in conds
    )

    # True branch (index 0) proceeds; false branch (index 1) returns HTTP 401.
    assert connections["Validate Webhook Secret"]["main"][0] == [
        {"node": next_node, "type": "main", "index": 0}
    ]
    assert connections["Validate Webhook Secret"]["main"][1] == [
        {"node": "Respond Unauthorized", "type": "main", "index": 0}
    ]

    unauth = nodes["Respond Unauthorized"]
    assert unauth["type"] == "n8n-nodes-base.respondToWebhook"
    assert unauth["parameters"]["options"]["responseCode"] == 401


def _assert_delivery_200_and_5xx_paths(workflow: dict, delivery_node_names: list[str]) -> None:
    nodes = _nodes_by_name(workflow)
    connections = workflow["connections"]

    ok_node = nodes["Respond Delivered"]
    err_node = nodes["Respond Delivery Error"]
    assert ok_node["type"] == "n8n-nodes-base.respondToWebhook"
    assert ok_node["parameters"]["options"]["responseCode"] == 200
    assert err_node["type"] == "n8n-nodes-base.respondToWebhook"
    assert 500 <= int(err_node["parameters"]["options"]["responseCode"]) < 600

    for node_name in delivery_node_names:
        node = nodes[node_name]
        assert node.get("onError") == "continueErrorOutput"
        outputs = connections[node_name]["main"]
        assert outputs[0] == [{"node": "Respond Delivered", "type": "main", "index": 0}]
        assert outputs[1] == [{"node": "Respond Delivery Error", "type": "main", "index": 0}]


def test_alerts_workflow_validates_secret_and_handles_delivery_responses() -> None:
    wf = _load_workflow("datapilot_alerts.json")
    nodes = _nodes_by_name(wf)

    assert nodes["DataPilot Webhook"]["parameters"]["path"] == "datapilot-anomaly"
    _assert_secret_validation_and_401_path(wf, "DataPilot Webhook", "Route Notification Type")

    # Preserve existing notification routing branches; Critical KPI uses synchronized fan-out.
    route_outputs = wf["connections"]["Route Notification Type"]["main"]
    assert route_outputs[0] == [
        {"node": "Critical KPI Slack Alert", "type": "main", "index": 0},
        {"node": "Critical KPI Email Alert", "type": "main", "index": 0},
    ]
    assert route_outputs[1] == [{"node": "Email Alert", "type": "main", "index": 0}]
    assert route_outputs[2] == [{"node": "Slack Alert", "type": "main", "index": 0}]

    _assert_delivery_200_and_5xx_paths(wf, ["Slack Alert", "Email Alert"])


def test_critical_kpi_fanout_synchronizes_and_requires_both_deliveries() -> None:
    wf = _load_workflow("datapilot_alerts.json")
    nodes = _nodes_by_name(wf)
    connections = wf["connections"]

    # Both Critical KPI delivery nodes must use continueErrorOutput and feed distinct Merge inputs.
    for delivery_node, ok_node, fail_node, merge_input in [
        ("Critical KPI Slack Alert", "Critical KPI Slack OK", "Critical KPI Slack Failed", 0),
        ("Critical KPI Email Alert", "Critical KPI Email OK", "Critical KPI Email Failed", 1),
    ]:
        assert nodes[delivery_node].get("onError") == "continueErrorOutput"
        assert connections[delivery_node]["main"][0] == [{"node": ok_node, "type": "main", "index": 0}]
        assert connections[delivery_node]["main"][1] == [{"node": fail_node, "type": "main", "index": 0}]
        assert "delivery_ok: true" in nodes[ok_node]["parameters"]["jsCode"]
        assert "delivery_ok: false" in nodes[fail_node]["parameters"]["jsCode"]
        assert connections[ok_node]["main"][0] == [{"node": "Merge Critical KPI", "type": "main", "index": merge_input}]
        assert connections[fail_node]["main"][0] == [{"node": "Merge Critical KPI", "type": "main", "index": merge_input}]

    # Merge must use append mode (barrier for both inputs) and never be fed by single-branch routes.
    merge_node = nodes["Merge Critical KPI"]
    assert merge_node["type"] == "n8n-nodes-base.merge"
    assert merge_node["parameters"]["mode"] == "append"
    assert connections["Merge Critical KPI"]["main"][0] == [
        {"node": "Check Critical KPI Delivery", "type": "main", "index": 0}
    ]

    check_code = nodes["Check Critical KPI Delivery"]["parameters"]["jsCode"]
    assert "items.length === 2" in check_code
    assert "delivery_ok === true" in check_code

    assert connections["Check Critical KPI Delivery"]["main"][0] == [
        {"node": "All Critical KPI Deliveries Succeeded", "type": "main", "index": 0}
    ]
    if_node = nodes["All Critical KPI Deliveries Succeeded"]
    assert if_node["type"] == "n8n-nodes-base.if"
    assert if_node["parameters"]["conditions"]["conditions"][0]["leftValue"] == "={{ $json.all_ok }}"
    assert connections["All Critical KPI Deliveries Succeeded"]["main"][0] == [
        {"node": "Respond Delivered", "type": "main", "index": 0}
    ]
    assert connections["All Critical KPI Deliveries Succeeded"]["main"][1] == [
        {"node": "Respond Delivery Error", "type": "main", "index": 0}
    ]


def test_scheduled_reports_workflow_validates_secret_and_handles_delivery_responses() -> None:
    wf = _load_workflow("datapilot_scheduled_reports.json")
    nodes = _nodes_by_name(wf)

    assert nodes["Scheduled Report Webhook"]["parameters"]["path"] == "datapilot-reports"
    _assert_secret_validation_and_401_path(
        wf, "Scheduled Report Webhook", "Deliver Executive Summary Email"
    )
    _assert_delivery_200_and_5xx_paths(wf, ["Deliver Executive Summary Email"])


def test_workflows_do_not_contain_hardcoded_secrets_or_credentials() -> None:
    for filename in ("datapilot_alerts.json", "datapilot_scheduled_reports.json"):
        raw = (WORKFLOWS_DIR / filename).read_text(encoding="utf-8")
        wf = json.loads(raw)
        for node in wf["nodes"]:
            assert "credentials" not in node
        assert "$env.N8N_WEBHOOK_SECRET" in raw
