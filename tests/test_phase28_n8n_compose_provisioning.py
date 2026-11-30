"""Phase 6 Batch 4B/4C tests for n8n Compose integration and idempotent provisioning."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROVISION_SCRIPT = ROOT / "infra" / "n8n" / "provision.sh"
ALERTS_NAME = "DataPilot AI — Anomaly, KPI & Failure Alerts"
REPORTS_NAME = "DataPilot AI — Scheduled Report Delivery"


def _load_compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def _find_posix_sh() -> str:
    for candidate in (
        shutil.which("sh"),
        r"C:\Program Files\Git\bin\sh.exe",
        r"C:\Program Files (x86)\Git\bin\sh.exe",
    ):
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("POSIX sh executable not found for behavioral provisioning tests")


def _to_posix_path(path: Path) -> str:
    resolved = path.resolve()
    if os.name == "nt" and resolved.drive:
        drive_letter = resolved.drive[0].lower()
        rest = resolved.as_posix().split(":", 1)[1]
        return f"/{drive_letter}{rest}"
    return resolved.as_posix()


def _setup_mock_env(
    tmp_path: Path,
    initial_workflows: list[str] | None = None,
    *,
    fail_list: bool = False,
    fail_import_substring: str = "",
    malformed_list_output: bool = False,
) -> tuple[Path, Path, Path, dict[str, str]]:
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("datapilot_alerts.json", "datapilot_scheduled_reports.json"):
        (wf_dir / fname).write_text((ROOT / "infra" / "n8n" / "workflows" / fname).read_text(encoding="utf-8"), encoding="utf-8")

    state_file = tmp_path / "n8n_workflows.db.txt"
    state_file.write_text(
        "\n".join(initial_workflows or []) + ("\n" if initial_workflows else ""),
        encoding="utf-8",
    )
    import_log = tmp_path / "imports.log"
    import_log.write_text("", encoding="utf-8")

    tmp_root = tmp_path / "tmp_work"
    tmp_root.mkdir(parents=True, exist_ok=True)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    mock_n8n = bin_dir / "n8n"
    mock_n8n.write_bytes(
        (
            "#!/bin/sh\n"
            "set -eu\n"
            "cmd=\"${1:-}\"\n"
            "case \"$cmd\" in\n"
            "  list:workflow)\n"
            "    if [ \"${MOCK_FAIL_LIST:-0}\" = \"1\" ]; then\n"
            "      echo 'database error' >&2\n"
            "      exit 1\n"
            "    fi\n"
            "    if [ \"${MOCK_MALFORMED_LIST:-0}\" = \"1\" ]; then\n"
            "      echo 'unexpected unparseable line without delimiter'\n"
            "      exit 0\n"
            "    fi\n"
            "    cat \"$MOCK_STATE_FILE\"\n"
            "    ;;\n"
            "  import:workflow)\n"
            "    shift\n"
            "    args=\"$*\"\n"
            "    sep_flag=\"${1:-}\"\n"
            "    input_arg=\"${2:-}\"\n"
            "    if [ \"$sep_flag\" != \"--separate\" ]; then\n"
            "      echo \"expected --separate, got: $args\" >&2\n"
            "      exit 1\n"
            "    fi\n"
            "    input_dir=\"${input_arg#--input=}\"\n"
            "    if [ ! -d \"$input_dir\" ]; then\n"
            "      echo \"expected directory for --separate --input=, got: $input_dir\" >&2\n"
            "      exit 1\n"
            "    fi\n"
            "    files=\"$(ls -1 \"$input_dir\")\"\n"
            "    printf '%s|%s\\n' \"$args\" \"$files\" >> \"$MOCK_IMPORT_LOG\"\n"
            "    for f in \"$input_dir\"/*.json; do\n"
            "      [ -f \"$f\" ] || continue\n"
            "      # Verify each staged file is an individual JSON object, not an array.\n"
            "      first_char=\"$(tr -d ' \\t\\r\\n' < \"$f\" | cut -c1)\"\n"
            "      if [ \"$first_char\" != \"{\" ]; then\n"
            "        echo \"expected individual JSON object in $f\" >&2\n"
            "        exit 1\n"
            "      fi\n"
            "      if [ -n \"${MOCK_FAIL_IMPORT_SUBSTR:-}\" ] && printf '%s' \"$f\" | grep -Fq \"$MOCK_FAIL_IMPORT_SUBSTR\"; then\n"
            "        echo 'import failed' >&2\n"
            "        exit 1\n"
            "      fi\n"
            "      case \"$f\" in\n"
            "        *datapilot_alerts.json) printf 'wf1|%s\\n' '" + ALERTS_NAME + "' >> \"$MOCK_STATE_FILE\" ;;\n"
            "        *datapilot_scheduled_reports.json) printf 'wf2|%s\\n' '" + REPORTS_NAME + "' >> \"$MOCK_STATE_FILE\" ;;\n"
            "      esac\n"
            "    done\n"
            "    ;;\n"
            "  *)\n"
            "    exit 0\n"
            "    ;;\n"
            "esac\n"
        ).encode("utf-8")
    )
    mock_n8n.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{_to_posix_path(bin_dir)}:{env.get('PATH', '')}" if os.name != "nt" else f"{bin_dir};{env.get('PATH', '')}"
    env["TMPDIR"] = _to_posix_path(tmp_root)
    env["N8N_WORKFLOW_DIR"] = _to_posix_path(wf_dir)
    env["MOCK_STATE_FILE"] = _to_posix_path(state_file)
    env["MOCK_IMPORT_LOG"] = _to_posix_path(import_log)
    env["MOCK_FAIL_LIST"] = "1" if fail_list else "0"
    env["MOCK_MALFORMED_LIST"] = "1" if malformed_list_output else "0"
    env["MOCK_FAIL_IMPORT_SUBSTR"] = fail_import_substring
    return import_log, state_file, tmp_root, env


def _run_provision(env: dict[str, str], script_path: Path = PROVISION_SCRIPT) -> subprocess.CompletedProcess[str]:
    sh_bin = _find_posix_sh()
    return subprocess.run(
        [sh_bin, _to_posix_path(script_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_compose_n8n_secret_cookie_localhost_and_volumes() -> None:
    compose = _load_compose()
    api_env = compose["services"]["api"]["environment"]
    n8n = compose["services"]["n8n"]
    n8n_env = n8n["environment"]

    assert api_env["N8N_WEBHOOK_SECRET"] == "${N8N_WEBHOOK_SECRET:-}"
    assert n8n_env["N8N_WEBHOOK_SECRET"] == "${N8N_WEBHOOK_SECRET:-}"
    assert n8n_env["N8N_SECURE_COOKIE"] == "${N8N_SECURE_COOKIE:-false}"
    assert n8n["ports"] == ["127.0.0.1:5678:5678"]

    volumes = n8n["volumes"]
    assert "n8n_data:/home/node/.n8n" in volumes
    assert "./infra/n8n/workflows:/workflows:ro" in volumes
    assert "./infra/n8n/provision.sh:/provision/provision.sh:ro" in volumes
    assert n8n["entrypoint"] == ["tini", "--", "/bin/sh", "/provision/provision.sh"]


def test_env_example_and_readme_cover_n8n_reports_and_setup() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "N8N_WEBHOOK_URL=" in env_example
    assert "N8N_REPORTS_WEBHOOK_URL=" in env_example
    assert "N8N_WEBHOOK_SECRET=" in env_example

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "infra/n8n/provision.sh" in readme
    assert "N8N_WEBHOOK_SECRET" in readme
    assert "http://localhost:5678" in readme


def test_provision_script_is_lf_idempotent_and_never_activates_or_leaks_secrets() -> None:
    raw_bytes = PROVISION_SCRIPT.read_bytes()
    assert b"\r\n" not in raw_bytes, "provision.sh must use LF line endings for Linux /bin/sh"
    script = raw_bytes.decode("utf-8")

    assert "n8n list:workflow)" in script
    assert "|| true" not in script
    assert "n8n import:workflow --separate --input=" in script
    assert "update:workflow" not in script
    assert "--active" not in script
    assert "N8N_WEBHOOK_SECRET" not in script

    alerts_wf = json.loads((ROOT / "infra" / "n8n" / "workflows" / "datapilot_alerts.json").read_text(encoding="utf-8"))
    reports_wf = json.loads((ROOT / "infra" / "n8n" / "workflows" / "datapilot_scheduled_reports.json").read_text(encoding="utf-8"))
    assert alerts_wf["name"] in script
    assert reports_wf["name"] in script
    assert alerts_wf["active"] is False
    assert reports_wf["active"] is False


def test_provision_behavior_imports_both_missing_with_separate_and_cleans_tmp(tmp_path: Path) -> None:
    import_log, state_file, tmp_root, env = _setup_mock_env(tmp_path, [])
    res = _run_provision(env)
    assert res.returncode == 0, res.stderr

    imports = [line for line in import_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(imports) == 2
    assert imports[0].startswith("--separate --input=") and imports[0].endswith("|datapilot_alerts.json")
    assert imports[1].startswith("--separate --input=") and imports[1].endswith("|datapilot_scheduled_reports.json")
    assert list(tmp_root.iterdir()) == []

    # Repeated execution does not create duplicates.
    import_log.write_text("", encoding="utf-8")
    res2 = _run_provision(env)
    assert res2.returncode == 0, res2.stderr
    assert import_log.read_text(encoding="utf-8").strip() == ""
    assert len([l for l in state_file.read_text(encoding="utf-8").splitlines() if l]) == 2


def test_provision_behavior_one_existing_skipped_other_imported(tmp_path: Path) -> None:
    import_log, _, tmp_root, env = _setup_mock_env(tmp_path, [f"existing1|{ALERTS_NAME}"])
    res = _run_provision(env)
    assert res.returncode == 0, res.stderr
    imports = [line for line in import_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(imports) == 1
    assert imports[0].startswith("--separate --input=") and imports[0].endswith("|datapilot_scheduled_reports.json")
    assert list(tmp_root.iterdir()) == []


def test_provision_behavior_same_id_with_renamed_workflow_skips(tmp_path: Path) -> None:
    # Exercise ID-collision protection when a template specifies an ID and the user renamed it.
    custom_script = tmp_path / "provision_with_id.sh"
    script_text = PROVISION_SCRIPT.read_text(encoding="utf-8").replace(
        'provision_workflow "$WORKFLOW_DIR/datapilot_alerts.json" "DataPilot AI — Anomaly, KPI & Failure Alerts" ""',
        'provision_workflow "$WORKFLOW_DIR/datapilot_alerts.json" "DataPilot AI — Anomaly, KPI & Failure Alerts" "tpl_alerts_id"',
    )
    custom_script.write_bytes(script_text.encode("utf-8"))

    import_log, _, tmp_root, env = _setup_mock_env(
        tmp_path,
        ["tpl_alerts_id|User Renamed Alerts Workflow"],
    )
    res = _run_provision(env, script_path=custom_script)
    assert res.returncode == 0, res.stderr
    imports = [line for line in import_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(imports) == 1
    assert imports[0].endswith("|datapilot_scheduled_reports.json")
    assert list(tmp_root.iterdir()) == []


def test_provision_behavior_partial_or_suffixed_name_different_id_still_imports(tmp_path: Path) -> None:
    import_log, _, tmp_root, env = _setup_mock_env(
        tmp_path,
        [
            f"u1|{ALERTS_NAME} (Copy)",
            f"u2|Custom {REPORTS_NAME}",
        ],
    )
    res = _run_provision(env)
    assert res.returncode == 0, res.stderr
    imports = [line for line in import_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(imports) == 2
    assert imports[0].endswith("|datapilot_alerts.json")
    assert imports[1].endswith("|datapilot_scheduled_reports.json")
    assert list(tmp_root.iterdir()) == []


def test_provision_behavior_second_import_failure_exits_nonzero_and_cleans_tmp(tmp_path: Path) -> None:
    import_log, _, tmp_root, env = _setup_mock_env(
        tmp_path,
        [],
        fail_import_substring="datapilot_scheduled_reports.json",
    )
    res = _run_provision(env)
    assert res.returncode != 0
    imports = [line for line in import_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(imports) == 2
    assert list(tmp_root.iterdir()) == []


def test_provision_behavior_list_workflow_failure_or_malformed_output_exits_nonzero(tmp_path: Path) -> None:
    import_log, _, tmp_root, env = _setup_mock_env(tmp_path, [], fail_list=True)
    res = _run_provision(env)
    assert res.returncode != 0
    assert import_log.read_text(encoding="utf-8").strip() == ""
    assert list(tmp_root.iterdir()) == []

    import_log2, _, tmp_root2, env2 = _setup_mock_env(tmp_path / "malformed", [], malformed_list_output=True)
    res2 = _run_provision(env2)
    assert res2.returncode != 0
    assert import_log2.read_text(encoding="utf-8").strip() == ""
    assert list(tmp_root2.iterdir()) == []
