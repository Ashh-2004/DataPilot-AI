# DataPilot AI — Testing Guide

## 1. Testing Architecture

DataPilot AI uses **`pytest`** as its test framework across all unit, database, API, ML, AI pipeline, integration, and regression suites located under [`tests/`](tests/).

### Environment & Data Isolation
Every test run is automatically isolated by [`tests/conftest.py`](tests/conftest.py):
- **Database isolation**: `DUCKDB_PATH` is redirected to a per-test temporary directory (`tmp_path`), preventing lock contention or modification of production/user data in `./data/datapilot.duckdb`.
- **Credential isolation**: `.env` loading (`dotenv.load_dotenv`) is disabled during tests and replaced with safe development defaults (`DATAPILOT_ENV=development`, empty API/admin keys, disabled rate limiting).
- **Artifact isolation**: Upload job and preview directories are redirected to `tmp_path`.

---

## 2. Test Categories

The master runner ([`tests/run_master_tests.py`](tests/run_master_tests.py)) discovers all `tests/test_*.py` files (28 focused test files) and organizes them into **6 non-overlapping suites** (plus an automatic fallback bucket if new test files are added):

1. **Unit Tests** — Data cleaning, quality scoring, file loaders, SQL AST guardrails, environment isolation, relationship detection, and data-quality/SQL intelligence.
2. **Database Tests** — Dataset deletion, executive report persistence, Neo4j Knowledge Graph (with in-memory fallback), and DuckDB persistence/versioning.
3. **API & Security Tests** — Multi-table REST endpoints, upload jobs, authentication/authorization, security hardening, and frontend API contracts.
4. **ML & Analytics Tests** — Auto-analysis pipeline, ML intelligence (`IsolationForest`, `Ridge`, `KMeans`, `LogisticRegression`), DuckDB concurrency, domain classification accuracy, and time-series forecasting/risk outlook.
5. **AI Pipeline Tests** — NL-to-SQL grounding, dataset overview scoping, analytical accuracy, and the 12-question presentation readiness audit.
6. **Integration Tests** — Event bus, automation/scheduling, reliability/observability, and infrastructure/Prometheus metrics.

*(Note: `tests/eval/run_eval.py` is a standalone evaluation harness and is not part of `test_*.py` unit/integration execution.)*

---

## 3. Purpose of the Master Runner

[`tests/run_master_tests.py`](tests/run_master_tests.py) provides a single command to:
- Discover and execute every `test_*.py` suite **exactly once** (no duplicate execution).
- Capture exact per-suite counts (`passed`, `failed`, `skipped`, `errors`) and execution times using `pytest --junitxml`.
- Display detailed failure/error diagnostics if any test fails.
- Return exit code `0` when all executed tests pass (or `PARTIAL` if tests are only skipped), and non-zero (`1`) if any test fails or errors.

---

## 4. How to Execute

Run from the repository root (`d:\Projects\DataPilot`):

```powershell
.\.venv\Scripts\python.exe tests/run_master_tests.py
```

On Linux/macOS (with virtual environment activated):

```bash
python tests/run_master_tests.py
```

Optional flags:
- Filter to a specific suite:
  ```powershell
  .\.venv\Scripts\python.exe tests/run_master_tests.py --suite "AI Pipeline"
  ```
- Stream live `pytest` output:
  ```powershell
  .\.venv\Scripts\python.exe tests/run_master_tests.py --verbose
  ```

---

## 5. Interpreting the Report

- **`[PASS]`**: All tests in the suite passed (`0` failures, `0` errors).
- **`[FAIL]`**: One or more assertions failed; details are printed under `FAILURE / ERROR DETAILS`.
- **`[ERROR]`**: A fixture, import, or collection error occurred.
- **`[SKIP]`**: All tests in the suite were skipped.
- **`OVERALL STATUS`**:
  - `PASSED` — all discovered tests passed (exit code `0`).
  - `PARTIAL` — no failures/errors, but one or more tests were skipped (exit code `0`).
  - `FAILED` — at least one failure or error occurred (exit code `1`).

---

## 6. Environment & Service Requirements

- **Python**: `3.11+` with project dependencies installed in `.venv`.
- **External Services**:
  - **DuckDB**: Embedded in-process; no external server required.
  - **Neo4j / Redis / n8n**: Not required for tests; tests use in-memory fallbacks or mocks.
  - **Ollama**: Optional; tests mock LLM responses or exercise deterministic fallbacks when Ollama is unavailable.

---

## 7. Known Limitations

- Full execution of all 50+ test files takes roughly 2–4 minutes depending on CPU speed and whether local Ollama responds or times out to fallback.
- Standalone evaluation scripts in `tests/eval/` are intentionally excluded from `run_master_tests.py` since they evaluate live LLM quality rather than deterministic pass/fail assertions.
