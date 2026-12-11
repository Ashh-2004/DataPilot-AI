"""Centralized Master Test Runner for DataPilot AI.

Discovers all pytest suites under `tests/`, groups them into non-overlapping
presentation categories, executes each suite once via pytest with JUnit XML
reporting, and prints a consolidated, truthful presentation-ready report.

Usage (from repository root):
    python tests/run_master_tests.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

SUITE_DEFINITIONS: list[tuple[str, list[str]]] = [
    (
        "Unit Tests",
        [
            "test_cleaning.py",
            "test_quality_score.py",
            "test_file_loaders.py",
            "test_guardrails.py",
            "test_env_isolation.py",
            "test_relationship_detector.py",
            "test_data_quality_and_sql_intelligence.py",
        ],
    ),
    (
        "Database Tests",
        [
            "test_dataset_deletion.py",
            "test_dataset_report.py",
            "test_neo4j_kg.py",
            "test_phase12_persistence_and_versioning.py",
        ],
    ),
    (
        "API & Security Tests",
        [
            "test_multi_table_api.py",
            "test_upload_jobs.py",
            "test_phase10_security_auth.py",
            "test_phase18_security_hardening.py",
            "test_phase20_frontend_contracts.py",
        ],
    ),
    (
        "ML & Analytics Tests",
        [
            "test_auto_analysis.py",
            "test_ml_intelligence_and_duckdb_concurrency.py",
            "test_domain_classification_accuracy.py",
            "test_forecasting_and_risk_outlook.py",
        ],
    ),
    (
        "AI Pipeline Tests",
        [
            "test_nl_sql_grounding_and_ux.py",
            "test_overview_robustness.py",
            "test_analytical_accuracy_cafe_sales.py",
            "test_presentation_readiness_audit.py",
        ],
    ),
    (
        "Integration Tests",
        [
            "test_phase7_events.py",
            "test_phase8_automation.py",
            "test_phase11_reliability_observability.py",
            "test_phase26_infra_and_metrics.py",
        ],
    ),
]


@dataclass
class FailureDetail:
    suite: str
    test_name: str
    kind: str
    message: str


@dataclass
class SuiteResult:
    name: str
    files: list[str]
    total: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    errors: int = 0
    duration_s: float = 0.0
    exit_code: int = 0
    failures: list[FailureDetail] = field(default_factory=list)

    @property
    def status_tag(self) -> str:
        if self.errors > 0 or (self.exit_code != 0 and self.failed == 0 and self.total == 0):
            return "[ERROR]"
        if self.failed > 0:
            return "[FAIL]"
        if self.total > 0 and self.skipped == self.total:
            return "[SKIP]"
        return "[PASS]"


def discover_suites(tests_dir: Path) -> list[tuple[str, list[Path]]]:
    """Discover all test_*.py files under tests/ and map each to exactly one suite."""
    all_files = {p.name: p for p in sorted(tests_dir.glob("test_*.py"))}
    assigned: set[str] = set()
    suites: list[tuple[str, list[Path]]] = []

    for suite_name, expected_names in SUITE_DEFINITIONS:
        matched: list[Path] = []
        for fname in expected_names:
            if fname in all_files and fname not in assigned:
                matched.append(all_files[fname])
                assigned.add(fname)
        if matched:
            suites.append((suite_name, matched))

    remaining = [p for name, p in all_files.items() if name not in assigned]
    if remaining:
        suites.append(("Additional Discovered Tests", remaining))

    return suites


def parse_junit_xml(xml_path: Path, suite_name: str) -> SuiteResult:
    """Parse pytest JUnit XML output into exact counts and failure details."""
    res = SuiteResult(name=suite_name, files=[])
    if not xml_path.exists():
        res.errors = 1
        res.failures.append(
            FailureDetail(suite=suite_name, test_name="pytest", kind="ERROR", message="JUnit XML report was not generated.")
        )
        return res

    tree = ET.parse(xml_path)
    root = tree.getroot()
    testsuites = root.findall("testsuite") if root.tag == "testsuites" else [root]

    for ts in testsuites:
        res.total += int(ts.attrib.get("tests", 0))
        res.failed += int(ts.attrib.get("failures", 0))
        res.errors += int(ts.attrib.get("errors", 0))
        res.skipped += int(ts.attrib.get("skipped", 0))
        res.duration_s += float(ts.attrib.get("time", 0.0))

        for tc in ts.findall("testcase"):
            classname = tc.attrib.get("classname", "")
            name = tc.attrib.get("name", "unknown")
            full_name = f"{classname}::{name}" if classname else name

            for tag, kind in (("failure", "FAILURE"), ("error", "ERROR")):
                node = tc.find(tag)
                if node is not None:
                    msg = (node.attrib.get("message") or "").strip()
                    body = (node.text or "").strip()
                    snippet = msg or (body.splitlines()[-1] if body else "Test failed.")
                    res.failures.append(
                        FailureDetail(suite=suite_name, test_name=full_name, kind=kind, message=snippet)
                    )

    res.passed = max(0, res.total - res.failed - res.errors - res.skipped)
    return res


def detect_pytest_version(repo_root: Path) -> str:
    """Return actual installed pytest version string."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--version"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=15,
        )
        line = (proc.stdout or proc.stderr or "").strip().splitlines()[0]
        return line if line else "pytest"
    except Exception:
        return "pytest"


def run_suite(
    suite_name: str,
    files: list[Path],
    repo_root: Path,
    tmp_dir: Path,
    verbose: bool = False,
) -> SuiteResult:
    """Execute a single suite via pytest subprocess and return parsed results."""
    safe_slug = "".join(ch if ch.isalnum() else "_" for ch in suite_name.lower())
    xml_path = tmp_dir / f"{safe_slug}.xml"
    rel_files = [str(f.relative_to(repo_root)) for f in files]

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        *rel_files,
        f"--junitxml={xml_path}",
        "--tb=short",
        "-q",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=not verbose,
        text=True,
        env=os.environ.copy(),
    )
    elapsed = time.perf_counter() - t0

    parsed = parse_junit_xml(xml_path, suite_name)
    parsed.files = rel_files
    parsed.exit_code = proc.returncode
    if parsed.duration_s == 0.0:
        parsed.duration_s = elapsed

    if proc.returncode != 0 and parsed.failed == 0 and parsed.errors == 0:
        stderr_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = stderr_tail[-1] if stderr_tail else f"pytest exited with code {proc.returncode}"
        parsed.errors += 1
        parsed.failures.append(
            FailureDetail(suite=suite_name, test_name="pytest_runner", kind="ERROR", message=msg)
        )

    return parsed


def print_report(
    framework: str,
    started_at: str,
    results: list[SuiteResult],
    wall_duration_s: float,
) -> int:
    """Print presentation-ready consolidated report and return process exit code."""
    total = sum(r.total for r in results)
    passed = sum(r.passed for r in results)
    failed = sum(r.failed for r in results)
    skipped = sum(r.skipped for r in results)
    errors = sum(r.errors for r in results)

    if failed > 0 or errors > 0:
        overall = "FAILED"
        exit_code = 1
    elif skipped > 0 and passed > 0:
        overall = "PARTIAL"
        exit_code = 0
    elif total == 0:
        overall = "FAILED"
        exit_code = 1
    else:
        overall = "PASSED"
        exit_code = 0

    print()
    print("=" * 58)
    print("             DATAPILOT AI - MASTER TEST REPORT")
    print("=" * 58)
    print()
    print("Project: DataPilot AI")
    print(f"Test Framework: {framework}")
    print(f"Execution Started: {started_at}")
    print()
    print("TEST SUITE RESULTS")
    print()
    for r in results:
        detail = f"({r.passed}/{r.total} passed"
        if r.failed:
            detail += f", {r.failed} failed"
        if r.errors:
            detail += f", {r.errors} errors"
        if r.skipped:
            detail += f", {r.skipped} skipped"
        detail += f", {r.duration_s:.2f}s)"
        print(f"{r.status_tag:<8} {r.name:<24} {detail}")

    all_failures = [f for r in results for f in r.failures]
    if all_failures:
        print()
        print("-" * 58)
        print("FAILURE / ERROR DETAILS")
        print("-" * 58)
        for idx, f in enumerate(all_failures, start=1):
            print(f"{idx}. [{f.kind}] ({f.suite}) {f.test_name}")
            print(f"   {f.message}")

    print()
    print("-" * 58)
    print("SUMMARY")
    print()
    print(f"Total Tests     : {total}")
    print(f"Passed          : {passed}")
    print(f"Failed          : {failed}")
    print(f"Skipped         : {skipped}")
    print(f"Errors          : {errors}")
    print()
    print(f"Execution Time  : {wall_duration_s:.2f}s")
    print()
    print(f"OVERALL STATUS  : {overall}")
    print("=" * 58)
    print()
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all DataPilot AI test suites and print a consolidated report.")
    parser.add_argument("--suite", help="Optional case-insensitive substring to filter suite names.")
    parser.add_argument("--verbose", action="store_true", help="Stream raw pytest output while executing.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    tests_dir = repo_root / "tests"
    if not tests_dir.is_dir():
        print(f"ERROR: Tests directory not found at {tests_dir}", file=sys.stderr)
        return 1

    suites = discover_suites(tests_dir)
    if args.suite:
        needle = args.suite.strip().lower()
        suites = [(name, files) for name, files in suites if needle in name.lower()]
        if not suites:
            print(f"ERROR: No test suite matched filter '{args.suite}'.", file=sys.stderr)
            return 1

    framework = detect_pytest_version(repo_root)
    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    wall_start = time.perf_counter()
    results: list[SuiteResult] = []

    print(f"Discovering and running {len(suites)} DataPilot AI test suite(s)...")
    with tempfile.TemporaryDirectory(prefix="datapilot_master_test_") as tmp:
        tmp_dir = Path(tmp)
        for suite_name, files in suites:
            print(f"  -> Running {suite_name} ({len(files)} file(s))...", flush=True)
            res = run_suite(suite_name, files, repo_root, tmp_dir, verbose=args.verbose)
            results.append(res)

    wall_duration = time.perf_counter() - wall_start
    return print_report(framework, started_at, results, wall_duration)


if __name__ == "__main__":
    raise SystemExit(main())
