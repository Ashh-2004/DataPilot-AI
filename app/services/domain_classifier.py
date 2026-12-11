"""Unified, deterministic domain classification service using Ollama LLM + multi-signal schema/sample heuristics."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import Any

from langchain_ollama import ChatOllama

LOGGER = logging.getLogger(__name__)

SUPPORTED_DOMAINS = [
    "Retail / Sales",
    "Sales",
    "Telecommunications",
    "Banking / Finance",
    "Corporate Finance",
    "Accounting / Ledger",
    "Financial Markets",
    "Revenue Analytics",
    "Marketing",
    "Entertainment / Revenue Analytics",
    "HR",
    "Healthcare",
    "Inventory",
    "Education",
    "Sports",
    "Real Estate",
    "IoT / Telemetry",
    "Other",
]

_DOMAIN_ALIASES: dict[str, str] = {
    "retail": "Retail / Sales",
    "retail / sales": "Retail / Sales",
    "retail sales": "Retail / Sales",
    "e-commerce": "Retail / Sales",
    "ecommerce": "Retail / Sales",
    "pos": "Retail / Sales",
    "sales": "Sales",
    "telco": "Telecommunications",
    "telecommunications": "Telecommunications",
    "telecom": "Telecommunications",
    "banking": "Banking / Finance",
    "banking / finance": "Banking / Finance",
    "bank": "Banking / Finance",
    "corporate finance": "Corporate Finance",
    "financial statements": "Corporate Finance",
    "accounting": "Accounting / Ledger",
    "accounting / ledger": "Accounting / Ledger",
    "ledger": "Accounting / Ledger",
    "financial markets": "Financial Markets",
    "markets": "Financial Markets",
    "stocks": "Financial Markets",
    "finance": "Banking / Finance",
    "revenue analytics": "Revenue Analytics",
    "saas": "Revenue Analytics",
    "subscription": "Revenue Analytics",
    "marketing": "Marketing",
    "entertainment": "Entertainment / Revenue Analytics",
    "entertainment / revenue analytics": "Entertainment / Revenue Analytics",
    "hr": "HR",
    "human resources": "HR",
    "healthcare": "Healthcare",
    "medical": "Healthcare",
    "inventory": "Inventory",
    "supply chain": "Inventory",
    "logistics": "Inventory",
    "education": "Education",
    "sports": "Sports",
    "real estate": "Real Estate",
    "iot": "IoT / Telemetry",
    "iot / telemetry": "IoT / Telemetry",
    "sensor_iot": "IoT / Telemetry",
    "other": "Other",
    "generic": "Other",
}

_FINANCE_FAMILY = {
    "Banking / Finance",
    "Corporate Finance",
    "Accounting / Ledger",
    "Financial Markets",
}


def compute_schema_hash(
    table_name: str | None,
    columns: list[str],
    dtypes: dict[str, str],
    sample_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Compute a deterministic SHA-256 hash of schema + sample fingerprint."""
    col_sig = sorted((str(c).lower(), str(dtypes.get(c, "")).upper()) for c in columns)
    sample_sig = []
    for row in (sample_rows or [])[:3]:
        if isinstance(row, dict):
            sample_sig.append(sorted((str(k).lower(), type(v).__name__) for k, v in row.items()))
    payload = {
        "table_name": (table_name or "").lower(),
        "columns": col_sig,
        "sample_sig": sample_sig,
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def normalize_domain_label(raw_domain: str) -> str:
    """Normalize an arbitrary domain string to one of SUPPORTED_DOMAINS."""
    cleaned = re.sub(r"\s+", " ", (raw_domain or "").strip())
    if not cleaned:
        return "Other"
    for canonical in SUPPORTED_DOMAINS:
        if cleaned.lower() == canonical.lower():
            return canonical
    alias = _DOMAIN_ALIASES.get(cleaned.lower())
    if alias:
        return alias
    return "Other"


def classify_domain(
    columns: list[str],
    dtypes: dict[str, str],
    sample_rows: list[dict[str, Any]],
    model: str = "llama3.2",
    base_url: str = "http://localhost:11434",
    table_name: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Classify dataset domain using complete schema, data types, and sample rows.

    Returns
    -------
    dict with keys:
    domain, subdomain, analytical_context, confidence, evidence, reason,
    likely_kpis, likely_dimensions, suggested_questions (5 items), source, is_override, schema_hash.
    """
    schema_hash = compute_schema_hash(table_name, columns, dtypes, sample_rows)
    heuristic = _fallback_domain_heuristic(columns, dtypes, sample_rows=sample_rows, table_name=table_name)
    heuristic["schema_hash"] = schema_hash

    if not use_llm:
        return heuristic

    truncated_samples = _truncate_sample_rows(sample_rows[:5])
    col_summary = [f"{col} ({dtypes.get(col, 'UNKNOWN')})" for col in columns]
    table_label = table_name or "unknown_table"

    prompt_text = (
        "You are an expert Data Architect. Classify the business domain of a dataset using its COMPLETE schema, "
        "data types, table name, and representative sample rows.\n\n"
        f"Table Name: {table_label}\n"
        f"Columns & Types: {col_summary}\n"
        f"Sample Rows (<=5): {truncated_samples}\n\n"
        "DISAMBIGUATION RULES:\n"
        "- Do NOT classify a dataset as Finance merely because it has monetary columns (price, amount, total_spent, revenue, gross, payment_method) or generic 'transaction_id'/'transaction_date'.\n"
        "- Retail / POS transactions (items, quantities, price_per_unit, payment_method, store/takeaway location) -> 'Retail / Sales'.\n"
        "- Telecom/ISP/mobile subscriber churn (tenure, phone_service, internet_service, streaming, monthly_charges, churn) -> 'Telecommunications'.\n"
        "- Bank accounts, balances, deposits, withdrawals, loans, credit_score, IBAN -> 'Banking / Finance'.\n"
        "- Financial statements, balance sheets, assets, liabilities, equity, EBITDA, net_income, cash_flow -> 'Corporate Finance'.\n"
        "- General ledger, journal entries, debit/credit accounts, vouchers -> 'Accounting / Ledger'.\n"
        "- Stock tickers, OHLCV prices, market_cap, dividends -> 'Financial Markets'.\n"
        "- Touring concerts, artists, shows, box office / ticket gross -> 'Entertainment / Revenue Analytics'.\n"
        "- Ad campaigns, clicks, impressions, CTR, conversions, leads -> 'Marketing'.\n\n"
        "Return ONLY a valid, single JSON object with no markdown codeblocks, matching this EXACT schema:\n"
        "{\n"
        '  "domain": "Retail / Sales | Sales | Telecommunications | Banking / Finance | Corporate Finance | Accounting / Ledger | Financial Markets | Revenue Analytics | Marketing | Entertainment / Revenue Analytics | HR | Healthcare | Inventory | Education | Sports | Real Estate | IoT / Telemetry | Other",\n'
        '  "subdomain": "Specific subdomain, e.g., Cafe Sales, Customer Churn, Touring Revenue",\n'
        '  "analytical_context": "e.g., Transaction Analytics, Retention & Churn Analytics",\n'
        '  "confidence": 0.95,\n'
        '  "evidence": ["col1", "col2"],\n'
        '  "reason": "Brief explanation referencing schema and sample evidence",\n'
        '  "likely_kpis": ["kpi1", "kpi2"],\n'
        '  "likely_dimensions": ["dim1", "dim2"],\n'
        '  "suggested_questions": ["Q1", "Q2", "Q3", "Q4", "Q5"]\n'
        "}\n\n"
        "CRITICAL: 'suggested_questions' MUST contain EXACTLY 5 distinct analytical questions tailored to this dataset."
    )

    timeout_s = float(os.getenv("DATAPILOT_CLASSIFIER_TIMEOUT", os.getenv("OLLAMA_TIMEOUT_SECONDS", "12")))
    llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0.0,
        seed=42,
        num_ctx=2048,
        num_predict=550,
        client_kwargs={"timeout": timeout_s},
    )

    parsed: dict[str, Any] | None = None
    for attempt_idx, prompt in enumerate(
        [
            prompt_text,
            "CRITICAL SYSTEM INSTRUCTION: Output ONLY raw valid JSON. Do not include markdown tags like ```json.\n\n" + prompt_text,
        ],
        start=1,
    ):
        try:
            response = llm.invoke(prompt)
            content = response.content if isinstance(response.content, str) else str(response.content)
            parsed = _parse_and_validate_json(content)
            if parsed:
                break
        except Exception as exc:
            LOGGER.warning("Domain classifier Attempt %d failed: %s", attempt_idx, exc)

    if parsed:
        # Guard against low-confidence or ungrounded Finance misclassification
        llm_domain = parsed["domain"]
        llm_conf = float(parsed.get("confidence", 0.0))
        h_domain = heuristic["domain"]
        h_conf = float(heuristic.get("confidence", 0.0))

        if llm_conf < 0.55 and h_conf >= 0.7:
            LOGGER.info("LLM domain confidence %.2f < 0.55; using evidence-backed heuristic '%s'", llm_conf, h_domain)
            return heuristic

        if llm_domain in _FINANCE_FAMILY and h_domain not in _FINANCE_FAMILY and h_conf >= 0.75:
            LOGGER.info(
                "LLM predicted '%s' without strong finance signals while heuristic strongly matched '%s' (%.2f); using heuristic",
                llm_domain,
                h_domain,
                h_conf,
            )
            return heuristic

        parsed.setdefault("subdomain", heuristic.get("subdomain", llm_domain))
        parsed.setdefault("analytical_context", heuristic.get("analytical_context", "General Analytics"))
        parsed.setdefault("evidence", heuristic.get("evidence", []))
        parsed["source"] = "llm"
        parsed["is_override"] = False
        parsed["schema_hash"] = schema_hash
        return parsed

    LOGGER.info("Domain classifier falling back to multi-signal heuristic")
    return heuristic


def _truncate_sample_rows(sample_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Truncate long string values in sample rows to keep prompt token footprint minimal."""
    truncated: list[dict[str, Any]] = []
    for row in sample_rows[:5]:
        if not isinstance(row, dict):
            continue
        new_row: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, str) and len(v) > 50:
                new_row[k] = v[:47] + "..."
            else:
                new_row[k] = v
        truncated.append(new_row)
    return truncated


def _parse_and_validate_json(content: str) -> dict[str, Any] | None:
    """Parse JSON string and validate required domain classification schema."""
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        return None

    try:
        data = json.loads(content[start : end + 1])
        if not isinstance(data, dict):
            return None

        raw_domain = str(data.get("domain", "")).strip()
        if not raw_domain:
            return None
        domain = normalize_domain_label(raw_domain)

        confidence = float(data.get("confidence", 0.8))
        confidence = min(1.0, max(0.0, confidence))

        subdomain = str(data.get("subdomain") or "").strip() or domain
        analytical_context = str(data.get("analytical_context") or "").strip() or "General Analytics"
        evidence = [str(x) for x in data.get("evidence", []) if x][:8]
        reason = str(data.get("reason", "Inferred from dataset schema and sample attributes."))
        kpis = [str(x) for x in data.get("likely_kpis", []) if x][:5]
        dimensions = [str(x) for x in data.get("likely_dimensions", []) if x][:5]

        raw_questions = [str(q).strip() for q in data.get("suggested_questions", []) if q]
        questions = list(dict.fromkeys(raw_questions))

        fallback_qs = [
            "What are the top summary statistics across key metrics?",
            "How do main metrics break down by primary categories?",
            "Are there any significant trends over time?",
            "What are the key outliers or unusual observations?",
            "Which dimensions contribute most to overall performance?",
        ]
        for fq in fallback_qs:
            if len(questions) < 5 and fq not in questions:
                questions.append(fq)

        return {
            "domain": domain,
            "subdomain": subdomain,
            "analytical_context": analytical_context,
            "confidence": confidence,
            "evidence": evidence,
            "reason": reason,
            "likely_kpis": kpis,
            "likely_dimensions": dimensions,
            "suggested_questions": questions[:5],
            "source": "llm",
            "is_override": False,
        }
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _tokenize_columns(columns: list[str], dtypes: dict[str, str], table_name: str | None = None) -> tuple[set[str], str]:
    """Tokenize column names and table name into normalized word tokens plus full lowercase string."""
    parts = list(columns) + list(dtypes.keys())
    if table_name:
        parts.append(table_name)
    full_str = " ".join(parts).lower()
    tokens: set[str] = set()
    for p in parts:
        for tok in re.split(r"[^a-z0-9]+", str(p).lower()):
            if tok:
                tokens.add(tok)
        tokens.add(str(p).lower())
    return tokens, full_str


def _extract_sample_tokens(sample_rows: list[dict[str, Any]] | None) -> set[str]:
    """Extract lowercase string tokens from sample row values for contextual disambiguation."""
    tokens: set[str] = set()
    for row in (sample_rows or [])[:5]:
        if not isinstance(row, dict):
            continue
        for val in row.values():
            if isinstance(val, str):
                for tok in re.split(r"[^a-z0-9]+", val.lower()):
                    if tok and len(tok) >= 2:
                        tokens.add(tok)
    return tokens


def _fallback_domain_heuristic(
    columns: list[str],
    dtypes: dict[str, str],
    sample_rows: list[dict[str, Any]] | None = None,
    table_name: str | None = None,
) -> dict[str, Any]:
    """Context-aware multi-signal heuristic classifier.

    Note: Monetary columns alone (price, amount, total_spent, revenue, gross) do NOT trigger Finance.
    """
    tokens, col_str = _tokenize_columns(columns, dtypes, table_name=table_name)
    sample_tokens = _extract_sample_tokens(sample_rows)
    all_col_tokens = tokens

    # Weighted signal scoring: (domain, score, matched_evidence)
    rules: list[tuple[str, dict[str, float], dict[str, float]]] = [
        (
            "Retail / Sales",
            {
                "item": 2.5,
                "quantity": 2.0,
                "qty": 2.0,
                "price_per_unit": 3.0,
                "unit_price": 3.0,
                "total_spent": 2.5,
                "payment_method": 2.5,
                "location": 1.2,
                "store": 2.0,
                "pos": 2.5,
                "checkout": 2.5,
                "receipt": 2.5,
                "cart": 2.5,
                "sku": 1.8,
                "product": 1.5,
                "discount": 1.5,
                "retail": 2.5,
                "cafe": 2.5,
                "coffee": 2.0,
            },
            {"in-store": 1.5, "takeaway": 2.0, "coffee": 1.5, "tea": 1.0, "cake": 1.5, "sandwich": 1.5, "salad": 1.5, "smoothie": 1.5, "cookie": 1.5, "cash": 1.0, "credit": 0.5, "digital": 0.5},
        ),
        (
            "Telecommunications",
            {
                "internet_service": 3.5,
                "phone_service": 3.5,
                "multiple_lines": 3.0,
                "streaming_tv": 3.0,
                "streaming_movies": 3.0,
                "online_security": 2.5,
                "online_backup": 2.5,
                "tech_support": 2.5,
                "paperless_billing": 2.5,
                "monthly_charges": 2.5,
                "total_charges": 2.0,
                "tenure_months": 2.5,
                "tenure": 1.8,
                "churn": 2.0,
                "churn_value": 2.5,
                "churn_score": 2.5,
                "churn_label": 2.5,
                "contract": 1.5,
                "telco": 3.0,
                "telecom": 3.0,
                "bandwidth": 2.5,
                "roaming": 2.5,
            },
            {"fiber": 1.5, "dsl": 2.0, "month-to-month": 1.5},
        ),
        (
            "Banking / Finance",
            {
                "account_id": 2.5,
                "account_number": 3.0,
                "account_type": 2.5,
                "balance": 2.5,
                "available_balance": 3.0,
                "deposit": 2.5,
                "withdrawal": 2.5,
                "overdraft": 3.0,
                "loan": 2.5,
                "loan_amount": 3.0,
                "mortgage": 3.0,
                "interest_rate": 2.5,
                "credit_score": 3.0,
                "credit_limit": 3.0,
                "iban": 3.5,
                "swift": 3.0,
                "routing_number": 3.5,
                "bank": 3.0,
                "banking": 3.0,
                "branch": 1.5,
                "atm": 2.5,
                "is_fraud": 2.5,
            },
            {"checking": 1.5, "savings": 1.5, "wire": 1.5, "ach": 1.5},
        ),
        (
            "Corporate Finance",
            {
                "assets": 3.0,
                "total_assets": 3.5,
                "liabilities": 3.0,
                "total_liabilities": 3.5,
                "equity": 3.0,
                "ebitda": 4.0,
                "ebit": 3.5,
                "net_income": 3.5,
                "operating_income": 3.5,
                "gross_margin": 3.0,
                "cash_flow": 3.5,
                "operating_cash_flow": 3.5,
                "balance_sheet": 4.0,
                "income_statement": 4.0,
                "fiscal_year": 2.5,
                "eps": 3.0,
                "capex": 3.5,
                "opex": 3.5,
                "working_capital": 3.5,
            },
            {},
        ),
        (
            "Accounting / Ledger",
            {
                "journal_id": 3.5,
                "ledger": 3.5,
                "gl_code": 3.5,
                "gl_account": 3.5,
                "chart_of_accounts": 4.0,
                "voucher": 3.0,
                "debit": 2.5,
                "credit": 2.5,
                "cost_center": 2.5,
                "posting_date": 2.5,
                "fiscal_period": 2.5,
            },
            {},
        ),
        (
            "Financial Markets",
            {
                "ticker": 3.5,
                "symbol": 2.0,
                "open": 1.5,
                "high": 1.5,
                "low": 1.5,
                "close": 2.0,
                "adj_close": 3.5,
                "market_cap": 3.5,
                "pe_ratio": 3.5,
                "dividend": 3.0,
                "exchange": 2.0,
                "isin": 3.5,
            },
            {},
        ),
        (
            "Entertainment / Revenue Analytics",
            {
                "artist": 3.0,
                "tour": 3.0,
                "tour_title": 3.5,
                "shows": 2.5,
                "concerts": 3.0,
                "venue": 2.5,
                "box_office": 3.5,
                "ticket": 2.0,
                "actual_gross": 3.5,
                "adjusted_gross": 3.5,
                "average_gross": 3.0,
                "album": 2.5,
                "festival": 2.5,
            },
            {"tour": 1.5, "stadium": 1.5, "concert": 1.5},
        ),
        (
            "Marketing",
            {
                "campaign": 3.0,
                "campaign_id": 3.0,
                "campaign_name": 3.0,
                "impressions": 3.0,
                "clicks": 3.0,
                "ctr": 3.0,
                "cpc": 3.0,
                "cpm": 3.0,
                "roas": 3.0,
                "conversion": 2.5,
                "conversions": 2.5,
                "ad_spend": 3.0,
                "ad_group": 3.0,
                "utm_source": 3.5,
                "lead": 2.0,
                "funnel": 2.5,
            },
            {},
        ),
        (
            "HR",
            {
                "employee": 2.5,
                "employee_id": 3.0,
                "salary": 2.5,
                "department": 2.0,
                "hire_date": 3.0,
                "payroll": 3.0,
                "job_role": 2.5,
                "attrition": 3.0,
                "hr": 2.5,
            },
            {},
        ),
        (
            "Healthcare",
            {
                "patient": 3.0,
                "patient_id": 3.0,
                "hospital": 3.0,
                "clinical": 3.0,
                "diagnosis": 3.0,
                "disease": 3.0,
                "treatment": 2.5,
                "doctor": 2.5,
                "comorbidity": 3.5,
                "pneumonia": 3.5,
                "admission": 2.5,
            },
            {},
        ),
        (
            "Inventory",
            {
                "warehouse": 3.0,
                "stock": 2.5,
                "reorder": 3.0,
                "reorder_level": 3.5,
                "supplier": 2.5,
                "inventory": 3.0,
                "sku": 2.0,
                "shipment": 2.5,
            },
            {},
        ),
        (
            "Education",
            {
                "student": 3.0,
                "student_id": 3.0,
                "course": 2.5,
                "grade": 2.5,
                "gpa": 3.5,
                "exam": 2.5,
                "school": 2.5,
                "teacher": 2.5,
                "enrollment": 2.5,
            },
            {},
        ),
        (
            "Sports",
            {
                "player": 2.5,
                "match": 2.5,
                "team": 2.0,
                "wickets": 3.5,
                "runs": 2.5,
                "goals": 2.5,
                "league": 2.5,
                "tournament": 2.5,
            },
            {},
        ),
        (
            "Real Estate",
            {
                "property": 2.5,
                "sqft": 3.5,
                "bedrooms": 3.0,
                "bathrooms": 3.0,
                "listing_price": 3.5,
                "real_estate": 3.5,
            },
            {},
        ),
        (
            "IoT / Telemetry",
            {
                "sensor": 3.0,
                "temperature": 2.5,
                "voltage": 3.0,
                "humidity": 3.0,
                "device_id": 2.5,
                "iot": 3.0,
            },
            {},
        ),
    ]

    best_domain = "Other"
    best_score = 0.0
    best_evidence: list[str] = []

    for dom, col_weights, sample_weights in rules:
        score = 0.0
        evidence: list[str] = []
        for kw, wt in col_weights.items():
            if kw in all_col_tokens:
                score += wt
                evidence.append(kw)
        for kw, wt in sample_weights.items():
            if kw in sample_tokens:
                score += wt
                evidence.append(f"sample:{kw}")
        if score > best_score:
            best_score = score
            best_domain = dom
            best_evidence = evidence

    # Preserve generic "Sales" for simple order/revenue/product schemas without POS/retail-specific signals
    if best_domain == "Other" and any(k in col_str for k in ("sale", "order", "revenue", "profit", "customer")):
        best_domain = "Sales"
        best_score = 3.0
        best_evidence = [k for k in ("sale", "order", "revenue", "profit", "customer") if k in col_str]
    elif best_domain == "Retail / Sales" and best_score < 3.5 and any(k in all_col_tokens for k in ("order_id", "revenue")) and "item" not in all_col_tokens and "quantity" not in all_col_tokens:
        best_domain = "Sales"

    subdomain, analytical_context, kpis, dims = _domain_metadata(best_domain, all_col_tokens, sample_tokens, columns)
    confidence = min(0.95, max(0.55, 0.55 + (best_score / 15.0) * 0.4)) if best_domain != "Other" else 0.50

    num_cols = [c for c in columns if any(t in dtypes.get(c, "").upper() for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC"))]
    cat_cols = [c for c in columns if c not in num_cols]
    n1 = num_cols[0] if num_cols else "metric"
    c1 = cat_cols[0] if cat_cols else "category"

    questions = [
        f"What are the total and average values of {n1} across the dataset?",
        f"How does {n1} break down by {c1}?",
        f"What are the top 10 {c1} segments ranked by {n1}?",
        f"Are there any notable outliers or anomalies in {n1}?",
        f"What overall trends and patterns exist in this {best_domain.lower()} dataset?",
    ]

    reason = (
        f"Inferred '{best_domain}' ({subdomain}) from schema and sample signals: {', '.join(best_evidence[:5])}."
        if best_evidence
        else "General tabular dataset without strong domain-specific column signals."
    )

    return {
        "domain": best_domain,
        "subdomain": subdomain,
        "analytical_context": analytical_context,
        "confidence": round(confidence, 2),
        "evidence": best_evidence[:8],
        "reason": reason,
        "likely_kpis": kpis,
        "likely_dimensions": dims,
        "suggested_questions": questions,
        "source": "heuristic",
        "is_override": False,
        "schema_hash": compute_schema_hash(table_name, columns, dtypes, sample_rows),
    }


def _domain_metadata(
    domain: str,
    col_tokens: set[str],
    sample_tokens: set[str],
    columns: list[str],
) -> tuple[str, str, list[str], list[str]]:
    """Derive subdomain, analytical_context, likely_kpis, and likely_dimensions from matched domain."""
    if domain == "Retail / Sales":
        is_cafe = bool(
            ({"coffee", "tea", "cake", "sandwich", "smoothie", "salad", "cookie", "cafe"} & (col_tokens | sample_tokens))
            or ({"item", "price_per_unit", "total_spent", "payment_method"} <= col_tokens)
        )
        subdomain = "Cafe Sales" if is_cafe else "Retail Transactions"
        return (
            subdomain,
            "Transaction Analytics",
            ["total_spent", "quantity_sold", "average_transaction_value"],
            ["item", "payment_method", "location"],
        )
    if domain == "Sales":
        return (
            "Sales Operations",
            "Sales & Revenue Analytics",
            ["total_revenue", "order_count", "average_order_value"],
            ["product_name", "customer_segment", "region"],
        )
    if domain == "Telecommunications":
        return (
            "Customer Churn",
            "Retention & Churn Analytics",
            ["churn_rate", "monthly_charges", "average_tenure"],
            ["internet_service", "contract", "payment_method"],
        )
    if domain == "Banking / Finance":
        return (
            "Banking Transactions",
            "Account & Transaction Analytics",
            ["total_balance", "transaction_volume", "default_rate"],
            ["account_type", "branch", "credit_tier"],
        )
    if domain == "Corporate Finance":
        return (
            "Financial Statements",
            "Financial Performance & Reporting",
            ["net_income", "ebitda", "operating_cash_flow"],
            ["fiscal_year", "quarter", "business_unit"],
        )
    if domain == "Accounting / Ledger":
        return (
            "General Ledger",
            "Accounting & Audit Analytics",
            ["total_debits", "total_credits", "net_balance"],
            ["gl_code", "cost_center", "fiscal_period"],
        )
    if domain == "Financial Markets":
        return (
            "Market & Equity Data",
            "Market Performance Analytics",
            ["close_price", "trading_volume", "daily_return"],
            ["ticker", "exchange", "sector"],
        )
    if domain == "Entertainment / Revenue Analytics":
        return (
            "Touring Revenue",
            "Revenue & Event Analytics",
            ["actual_gross", "average_gross", "shows"],
            ["artist", "tour_title", "year"],
        )
    if domain == "Marketing":
        return (
            "Campaign Performance",
            "Acquisition & Funnel Analytics",
            ["conversion_rate", "cost_per_acquisition", "total_clicks"],
            ["campaign_name", "channel", "ad_group"],
        )
    if domain == "HR":
        return ("Workforce Analytics", "People & Compensation Analytics", ["headcount", "average_salary", "tenure_years"], ["department", "job_role", "location"])
    if domain == "Healthcare":
        return ("Clinical Records", "Patient & Outcome Analytics", ["patient_count", "readmission_rate", "average_stay_days"], ["diagnosis", "treatment_group", "department"])
    if domain == "Inventory":
        return ("Stock & Supply Chain", "Inventory Optimization", ["total_stock_value", "turnover_rate", "out_of_stock_count"], ["warehouse", "supplier", "sku"])
    if domain == "Education":
        return ("Academic Performance", "Student & Course Analytics", ["average_gpa", "pass_rate", "student_count"], ["course", "department", "academic_year"])
    if domain == "Sports":
        return ("Match & Player Stats", "Sports Performance Analytics", ["total_score", "win_rate", "matches_played"], ["team", "player", "league"])
    if domain == "Real Estate":
        return ("Property Listings", "Real Estate Valuation", ["average_price", "price_per_sqft", "listing_count"], ["location", "property_type", "bedrooms"])
    if domain == "IoT / Telemetry":
        return ("Sensor Telemetry", "Operational Monitoring", ["average_reading", "anomaly_count", "uptime"], ["device_id", "sensor_type", "location"])
    return ("General Tabular", "Exploratory Data Analysis", ["row_count", "column_count"], [c for c in columns[:3]])
