#!/bin/sh
set -eu

WORKFLOW_DIR="${N8N_WORKFLOW_DIR:-/workflows}"

provision_workflow() {
  wf_file="$1"
  wf_name="$2"
  wf_id="${3:-}"

  if [ ! -f "$wf_file" ]; then
    return 0
  fi

  # Check existing workflows in n8n_data so we never duplicate or overwrite user-managed workflows.
  # Do not suppress list:workflow failures; a broken DB/CLI or unparseable output must abort startup.
  existing_workflows="$(n8n list:workflow)"
  if printf '%s\n' "$existing_workflows" | awk -v target_name="$wf_name" -v target_id="$wf_id" '
    /^[[:space:]]*$/ { next }
    /^Permissions 0644 for n8n settings file / { next }
    /^User settings loaded from:/ { next }
    {
      idx = index($0, "|")
      if (idx == 0) {
        bad = 1
        exit 2
      }
      id = substr($0, 1, idx - 1)
      name = substr($0, idx + 1)
      if (id == "" || name == "") {
        bad = 1
        exit 2
      }
      if ((target_id != "" && id == target_id) || name == target_name) {
        found = 1
        exit 0
      }
    }
    END {
      if (bad) { exit 2 }
      exit (found ? 0 : 1)
    }
  '; then
    echo "n8n provisioning: '$wf_name' already exists; skipping import."
    return 0
  else
    rc=$?
    if [ "$rc" -ne 1 ]; then
      echo "n8n provisioning: unable to parse 'n8n list:workflow' output safely." >&2
      return "$rc"
    fi
  fi

  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' EXIT INT TERM
  cp "$wf_file" "$tmp_dir/"

  echo "n8n provisioning: importing '$wf_name' (inactive by default)..."
  n8n import:workflow --separate --input="$tmp_dir"

  rm -rf "$tmp_dir"
  trap - EXIT INT TERM
}

provision_workflow "$WORKFLOW_DIR/datapilot_alerts.json" "DataPilot AI — Anomaly, KPI & Failure Alerts" ""
provision_workflow "$WORKFLOW_DIR/datapilot_scheduled_reports.json" "DataPilot AI — Scheduled Report Delivery" ""

if [ -x /docker-entrypoint.sh ]; then
  exec /docker-entrypoint.sh "$@"
fi
exec n8n "$@"
