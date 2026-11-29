import os
import sys
import time
import json
import argparse
import requests
import yaml
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

def upload_and_wait(
    api_post,
    api_get,
    csv_path: Path,
    tbl: str,
    poll_timeout_s: float = 180.0,
    poll_interval_s: float = 1.0,
) -> str:
    """Upload a CSV file and wait for async 202 job completion (or handle legacy 200)."""
    with open(csv_path, "rb") as f:
        upload_res = api_post("/upload", files={"file": (csv_path.name, f, "text/csv")})

    if upload_res.status_code == 200:
        try:
            payload = upload_res.json()
        except Exception as exc:
            raise RuntimeError(f"Malformed JSON in HTTP 200 upload response: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Unexpected non-dict JSON in HTTP 200 upload response.")
        return str(payload.get("table") or tbl)

    if upload_res.status_code != 202:
        raise RuntimeError(f"Upload failed: HTTP {upload_res.status_code} - {upload_res.text}")

    try:
        job_info = upload_res.json()
    except Exception as exc:
        raise RuntimeError(f"Malformed JSON in HTTP 202 upload response: {exc}") from exc
    if not isinstance(job_info, dict):
        raise RuntimeError("Unexpected non-dict JSON in HTTP 202 upload response.")

    job_id = str(job_info.get("job_id") or "").strip()
    if not job_id:
        raise RuntimeError("HTTP 202 upload response missing required 'job_id'.")

    status_url = str(job_info.get("status_url") or f"/jobs/{job_id}").strip()
    result_url = str(job_info.get("result_url") or f"/jobs/{job_id}/result").strip()

    deadline = time.monotonic() + poll_timeout_s
    final_status = None
    while time.monotonic() < deadline:
        st_res = api_get(status_url)
        if st_res.status_code != 200:
            raise RuntimeError(f"Job status polling failed: HTTP {st_res.status_code} - {st_res.text}")
        try:
            st_json = st_res.json()
        except Exception as exc:
            raise RuntimeError(f"Malformed JSON in job status response: {exc}") from exc
        if not isinstance(st_json, dict):
            raise RuntimeError("Unexpected non-dict JSON in job status response.")

        status_val = st_json.get("status")
        if status_val == "completed":
            final_status = st_json
            break
        if status_val == "failed":
            raise RuntimeError(f"Upload job '{job_id}' failed: {st_json.get('error') or 'unknown error'}")
        time.sleep(poll_interval_s)

    if final_status is None:
        raise TimeoutError(f"Upload job '{job_id}' timed out after {poll_timeout_s:.0f}s.")

    res_payload = api_get(result_url)
    if res_payload.status_code != 200:
        raise RuntimeError(f"Job result fetch failed: HTTP {res_payload.status_code} - {res_payload.text}")
    try:
        res_json = res_payload.json()
    except Exception as exc:
        raise RuntimeError(f"Malformed JSON in job result response: {exc}") from exc
    if not isinstance(res_json, dict):
        raise RuntimeError("Unexpected non-dict JSON in job result response.")
    return str(res_json.get("table") or tbl)


def evaluate():
    parser = argparse.ArgumentParser(description="Run evaluation suite for DataPilot AI.")
    parser.add_argument("--dataset", type=str, help="Run only one specific dataset")
    parser.add_argument("--api-url", type=str, default=os.getenv("API_URL", "http://localhost:8000"), help="DataPilot API base URL")
    parser.add_argument("--direct", action="store_true", help="Run directly via in-process FastAPI TestClient")
    args = parser.parse_args()

    api_url = args.api_url.rstrip("/")
    use_direct = args.direct

    # Check if external server is reachable; if not, fallback to in-process TestClient
    client = None
    if not use_direct:
        try:
            r = requests.get(f"{api_url}/health", timeout=2)
            if r.status_code != 200:
                use_direct = True
        except Exception:
            use_direct = True

    if use_direct:
        from fastapi.testclient import TestClient
        from app.api.main import app
        client = TestClient(app)
        client.__enter__()
        print("Using in-process FastAPI TestClient for evaluation.")
    else:
        print(f"Connecting to live API server at {api_url}.")

    def api_post(endpoint, **kwargs):
        if use_direct:
            return client.post(endpoint, **kwargs)
        return requests.post(f"{api_url}{endpoint}", **kwargs)

    def api_get(endpoint, **kwargs):
        if use_direct:
            return client.get(endpoint, **kwargs)
        return requests.get(f"{api_url}{endpoint}", **kwargs)
    
    base_dir = Path(__file__).resolve().parent
    questions_file = base_dir / "questions.yaml"
    results_file = base_dir / "results.json"
    data_dir = base_dir.parent.parent / "data"

    with open(questions_file, "r") as f:
        config = yaml.safe_load(f)

    all_results = []
    
    datasets = config.get("datasets", {})
    if args.dataset:
        if args.dataset in datasets:
            datasets = {args.dataset: datasets[args.dataset]}
        else:
            print(f"Dataset {args.dataset} not found in questions.yaml")
            return

    overall_stats = {"total": 0, "passed": 0, "failed": 0}
    category_stats = defaultdict(lambda: {"total": 0, "passed": 0})
    failure_causes = defaultdict(list)

    for dataset_name, dataset_info in datasets.items():
        print(f"\nEvaluating dataset: {dataset_name}")
        api_post("/reset")

        tables_to_upload = dataset_info.get("tables", [dataset_name])
        upload_failed = False
        for tbl in tables_to_upload:
            csv_path = data_dir / f"{tbl}.csv"
            if csv_path.exists():
                print(f"Uploading {csv_path} to /upload ...")
                try:
                    tbl_loaded = upload_and_wait(api_post, api_get, csv_path, tbl)
                    print(f"Uploaded successfully as table '{tbl_loaded}'")
                except Exception as e:
                    print(f"Failed to upload CSV {tbl}: {e}")
                    upload_failed = True
                    break
            else:
                print(f"Warning: CSV file not found at {csv_path}, proceeding anyway.")
        if upload_failed:
            print(f"Skipping evaluation for '{dataset_name}' due to upload failure.")
            continue

        # Show detected / confirmed relationships
        try:
            rels_res = api_get("/relationships")
            if rels_res.status_code == 200:
                rels = rels_res.json()
                if rels:
                    print(f"Confirmed Relationships ({len(rels)}):")
                    for r in rels:
                        print(f"  - {r['from_table']}.{r['from_column']} -> {r['to_table']}.{r['to_column']} ({r.get('cardinality')}) [{r.get('status')}]")
        except Exception as exc:
            print(f"Could not fetch relationships: {exc}")

        questions = dataset_info.get("questions", [])
        for q in questions:
            q_text = q["text"]
            category = q["category"]
            expected_answerable = q.get("answerable", True)
            
            print(f"  Q: {q_text}")
            
            start_time = time.time()
            error_msg = None
            sql_hint = ""
            executed = False
            returned_rows = False
            failure_category = "success"
            
            try:
                payload = {"question": q_text, "history": []}
                res = api_post("/query", json=payload)
                
                if res.status_code == 200:
                    result = res.json()
                    plan = result.get("plan", {})
                    sql_hint = plan.get("sql_hint", "")
                    error_msg = result.get("error")
                    rows = result.get("results", [])
                    returned_rows = len(rows) > 0
                    
                    if error_msg:
                        if "syntax" in error_msg.lower() or "parser" in error_msg.lower():
                            failure_category = "syntax_error"
                        elif "column" in error_msg.lower() or "binder" in error_msg.lower():
                            failure_category = "wrong_column"
                        else:
                            failure_category = "other_error"
                    else:
                        executed = True
                        if not expected_answerable:
                            # For unanswerable questions, success means acknowledging it's unanswerable or empty/guarded
                            answer = result.get("answer", "").lower()
                            if not returned_rows or "cannot" in answer or "unanswerable" in answer or "not available" in answer:
                                failure_category = "unanswerable_correct"
                            else:
                                failure_category = "success"
                        else:
                            if not returned_rows:
                                failure_category = "empty_result"
                            else:
                                failure_category = "success"
                else:
                    error_msg = f"HTTP {res.status_code}: {res.text}"
                    err_lower = error_msg.lower()
                    if "syntax" in err_lower or "parse" in err_lower:
                        failure_category = "syntax_error"
                    elif "column" in err_lower or "binder" in err_lower or "refer to" in err_lower:
                        failure_category = "wrong_column"
                    elif "timeout" in err_lower:
                        failure_category = "timeout"
                    else:
                        failure_category = "other_error"
                    
            except requests.exceptions.Timeout:
                error_msg = "Timeout"
                failure_category = "timeout"
            except Exception as e:
                error_msg = str(e)
                failure_category = "other_error"
                
            latency = time.time() - start_time
            
            passed = failure_category in ("success", "unanswerable_correct")
            
            record = {
                "dataset": dataset_name,
                "question": q_text,
                "category": category,
                "sql_hint": sql_hint,
                "executed": executed,
                "returned_rows": returned_rows,
                "error": error_msg,
                "latency": latency,
                "failure_category": failure_category,
                "passed": passed
            }
            all_results.append(record)
            
            overall_stats["total"] += 1
            category_stats[category]["total"] += 1
            if passed:
                overall_stats["passed"] += 1
                category_stats[category]["passed"] += 1
            else:
                overall_stats["failed"] += 1
                failure_causes[failure_category].append(q_text)
                
            print(f"     -> {failure_category} ({latency:.2f}s)")

    # Save results
    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
        
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    
    pass_rate = (overall_stats["passed"] / overall_stats["total"] * 100) if overall_stats["total"] > 0 else 0
    print(f"Overall Pass Rate: {pass_rate:.1f}% ({overall_stats['passed']}/{overall_stats['total']})")
    
    print("\nPass Rate by Category:")
    print("| Category | Pass Rate | Passed / Total |")
    print("|----------|-----------|----------------|")
    for cat, stats in sorted(category_stats.items()):
        cat_rate = (stats["passed"] / stats["total"] * 100) if stats["total"] > 0 else 0
        print(f"| {cat} | {cat_rate:.1f}% | {stats['passed']} / {stats['total']} |")
        
    print("\nTop Failure Causes:")
    for cause, qs in sorted(failure_causes.items(), key=lambda x: len(x[1]), reverse=True):
        print(f"- {cause}: {len(qs)} failures")
        print(f"  Example: '{qs[0]}'")
        
    print(f"\nResults saved to {results_file}")

if __name__ == "__main__":
    evaluate()
