"""Analyzer agent: summarizes results, creates charts, and detects anomalies."""

from typing import Any
import logging
import json

import pandas as pd
from langchain_ollama import ChatOllama

from app.ml.alert_router import AlertRouter
from app.ml.anomaly_detector import AnomalyDetector
from app.services.domain_classifier import classify_domain


LOGGER = logging.getLogger(__name__)


class AnalyzerAgent:
    """Uses Ollama for insights and deterministic statistics for anomaly flags."""

    def __init__(self, model: str, base_url: str, webhook_url: str) -> None:
        self.model = model
        self.base_url = base_url
        self.llm = ChatOllama(model=model, base_url=base_url, temperature=0.2, num_ctx=2048, num_predict=500)
        self.anomaly_detector = AnomalyDetector()
        self.alert_router = AlertRouter()
        if webhook_url and not self.alert_router.webhook_url:
            self.alert_router.webhook_url = webhook_url

    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Return a conversational answer, insights, chart metadata, and anomaly status."""
        results = state.get("results", [])
        
        # If executor already generated a graceful fallback (all attempts failed / unanswerable), preserve it
        if not results and state.get("answer") and state.get("error"):
            return {
                "answer": state["answer"],
                "insight": state["answer"],
                "key_insights": state.get("key_insights", []),
                "limitations": state.get("limitations", []),
                "follow_up_questions": state.get("follow_up_questions", []),
                "chart": None,
                "anomaly": False,
                "anomaly_details": None,
                "anomaly_result": {},
            }
        results_df = pd.DataFrame(results)
        anomaly_result = self.anomaly_detector.detect(results_df)
        if anomaly_result["has_anomaly"]:
            self.alert_router.send(anomaly_result, state["question"])
        profile = self._profile(results, state.get("columns", []))
        analysis_rows = results[:30]
        overview = state.get("dataset_overview", {})
        summary = results_df.describe().to_string() if not results_df.empty else "No rows returned."
        
        from app.agents.planner import PlannerAgent
        is_overview = (
            state.get("plan", {}).get("intent") == "dataset_overview"
            or PlannerAgent._is_overview_question(state.get("question", ""))
        )
        if is_overview and (not overview or not overview.get("tables")):
            profile, classification, sample = PlannerAgent._load_cached_metadata()
            if profile or classification:
                overview = {
                    "tables": overview.get("tables", []),
                    "profile": profile or {},
                    "classification": classification or {},
                    "sample": sample or [],
                }

        fallback = self._overview_fallback(overview)
        if is_overview:
            formatted_context = self._format_overview_context(overview, results)
            prompt_text = (
                "You are an expert AI Data Analyst. The user is asking for a comprehensive overview of their uploaded dataset.\n"
                "Your objective is to provide a clean, beautifully formatted dataset overview in Markdown.\n\n"
                "CRITICAL RULES & NEGATIVE CONSTRAINTS:\n"
                "- NEVER write or output Python code, pandas scripts, SQL queries, or data cleaning scripts.\n"
                "- NEVER explain how to load, parse dates, or analyze the dataset with code.\n"
                "- DO NOT include code blocks (no ```python, ```sql, etc.).\n"
                "- DO NOT mention internal database details, DuckDB, tables, SQL execution, or anomaly scores.\n"
                "- Base your description strictly on the provided dataset context. Do not invent columns or facts.\n"
                "- Respond STRICTLY in natural English prose using Markdown formatting.\n\n"
                "REQUIRED OUTPUT STRUCTURE:\n"
                "1. **Headline**: Bold title identifying the exact dataset domain and volume (e.g., **This is a Sales & E-Commerce Transactions dataset** containing 5,000 records across 12 columns).\n"
                "2. **### Key Characteristics**:\n"
                "   - **Domain / Subject**: The business or analytical domain\n"
                "   - **Scale**: Exact rows × columns\n"
                "   - **Primary Entity**: What each row represents (e.g., a customer transaction, an employee record)\n"
                "   - **Core Purpose**: What this dataset tracks and why it is useful\n"
                "3. **### Core Column Categories**:\n"
                "   Group columns logically into categories (e.g., Demographics & Identifiers, Numeric & KPI Metrics, Dates & Timestamps, Categorical Attributes). Mention column names in backticks with brief descriptions.\n"
                "4. **### Analytical Potential & What You Can Ask**:\n"
                "   A concise 2-3 sentence summary explaining what business or analytical questions can be answered with this dataset. Conclude with a helpful tip noting that the full visual analysis, statistical findings, and HTML/JSON report downloads can be found in the **📊 Dataset Report** tab above.\n\n"
                f"DATASET CONTEXT:\n{formatted_context}\n"

            )
        else:
            prompt_text = (
                "You are an expert AI Data Scientist. Answer the user's question directly in conversational Markdown.\n"
                "Use the query results and dataset profile below to write a clear, natural language answer with key insights.\n"
                "Do NOT talk about SQL syntax or internal database execution.\n\n"
                f"User Question: {state['question']}\n"
                f"Rows Returned: {len(results)}\n"
                f"Query Results Summary:\n{summary}\n"
                f"Data Sample: {analysis_rows}\n"
            )

        try:
            response = self.llm.invoke(prompt_text)
            content = response.content if isinstance(response.content, str) else str(response.content)
            analysis = self._parse_analysis(content)
        except Exception as exc:
            LOGGER.warning("Analyzer LLM invocation failed or timed out: %s; using deterministic fallback", exc)
            analysis = fallback

        if is_overview:
            if not self._is_valid_overview_answer(analysis.get("answer", ""), overview):
                analysis["answer"] = fallback["answer"]
                analysis["key_insights"] = fallback["key_insights"]
                analysis["follow_up_questions"] = fallback["follow_up_questions"]
            elif not analysis.get("follow_up_questions"):
                analysis["follow_up_questions"] = fallback["follow_up_questions"]
        elif not analysis.get("answer") or self._is_clarification_response(analysis.get("answer", "")):
            analysis["answer"] = fallback["answer"]
            analysis["key_insights"] = fallback["key_insights"]
            analysis["follow_up_questions"] = fallback["follow_up_questions"]

        chart = self._chart_spec(results, state.get("columns", []))
        return {
            "answer": analysis["answer"],
            "insight": analysis["answer"],
            "key_insights": analysis["key_insights"],
            "limitations": analysis["limitations"],
            "follow_up_questions": analysis["follow_up_questions"],
            "chart": chart,
            "anomaly": anomaly_result["has_anomaly"],
            "anomaly_details": anomaly_result,
            "anomaly_result": anomaly_result,
        }

    @staticmethod
    def _profile(results: list[dict[str, Any]], columns: list[str]) -> dict[str, Any]:
        """Create compact deterministic facts so the model reasons over the full result shape."""
        profile: dict[str, Any] = {"row_count": len(results), "columns": columns}
        numeric: dict[str, dict[str, float]] = {}
        for column in columns:
            values = [
                float(row[column])
                for row in results
                if isinstance(row.get(column), (int, float)) and not isinstance(row.get(column), bool)
            ]
            if values:
                numeric[column] = {
                    "min": min(values),
                    "max": max(values),
                    "average": sum(values) / len(values),
                }
        profile["numeric_summary"] = numeric
        return profile

    @staticmethod
    def _parse_analysis(content: str) -> dict[str, Any]:
        """Parse structured model output while retaining a useful fallback for imperfect responses."""
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(content[start : end + 1])
                if isinstance(parsed, dict):
                    raw_answer = parsed.get("answer", content)
                    if isinstance(raw_answer, dict):
                        # Extract string if dict or dataframe-shaped object returned
                        answer_str = raw_answer.get("description") or raw_answer.get("text") or str(raw_answer)
                    else:
                        answer_str = str(raw_answer)

                    # Deduplicate key insights, limitations, follow-up questions
                    raw_insights = [str(item).strip() for item in parsed.get("key_insights", []) if item]
                    insights = list(dict.fromkeys([i for i in raw_insights if i and not i.startswith("{")]))

                    raw_limits = [str(item).strip() for item in parsed.get("limitations", []) if item]
                    limitations = list(dict.fromkeys([l for l in raw_limits if l]))

                    raw_questions = [str(item).strip() for item in parsed.get("follow_up_questions", []) if item]
                    follow_ups = list(dict.fromkeys([q for q in raw_questions if q]))

                    return {
                        "answer": answer_str,
                        "key_insights": insights[:5],
                        "limitations": limitations[:5],
                        "follow_up_questions": follow_ups[:3],
                    }
            except json.JSONDecodeError:
                pass
        return {
            "answer": content,
            "key_insights": [],
            "limitations": [],
            "follow_up_questions": [],
        }

    @staticmethod
    def _format_overview_context(overview: dict[str, Any], results: list[dict[str, Any]] | None = None) -> str:
        """Format dataset profile, classification, column groups, and clean sample rows for the overview prompt."""
        tables = overview.get("tables", [])
        classification = overview.get("classification", {})
        profile = overview.get("profile", {})
        lines: list[str] = []

        domain = classification.get("dataset_type", "General Analytical").replace("_", " ").title()
        entity = classification.get("key_entity", "record")
        reason = classification.get("reasoning", "")

        lines.append(f"Domain Classification: {domain}")
        lines.append(f"Each row represents: a {entity}")
        if reason:
            lines.append(f"Domain context: {reason}")

        if tables:
            tbl = tables[0]
            name = tbl.get("name", "uploaded_table")
            row_count = tbl.get("row_count", profile.get("row_count", 0))
            columns = tbl.get("columns", [])
            lines.append(f"\nTable: `{name}` | Total Rows: {row_count:,} | Total Columns: {len(columns)}")

            # Column categorization
            demographics: list[str] = []
            metrics: list[str] = []
            dates: list[str] = []
            categories: list[str] = []

            for c in columns:
                if isinstance(c, dict):
                    cname = str(c.get("name", ""))
                    ctype = str(c.get("type", "")).upper()
                else:
                    cname = str(c)
                    ctype = "TEXT"
                clower = cname.lower()
                if any(k in clower for k in ("age", "sex", "gender", "location", "country", "region", "state", "city", "id")):
                    demographics.append(f"`{cname}` ({ctype})")
                elif any(t in ctype for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT")):
                    metrics.append(f"`{cname}` ({ctype})")
                elif any(t in ctype for t in ("DATE", "TIMESTAMP", "TIME")) or any(k in clower for k in ("date", "time", "year")):
                    dates.append(f"`{cname}` ({ctype})")
                else:
                    categories.append(f"`{cname}` ({ctype})")

            if demographics:
                lines.append(f"- Demographics & Identifiers: {', '.join(demographics)}")
            if metrics:
                lines.append(f"- Numeric & KPI Metrics: {', '.join(metrics)}")
            if dates:
                lines.append(f"- Dates & Timestamps: {', '.join(dates)}")
            if categories:
                lines.append(f"- Attributes & Categories: {', '.join(categories[:10])}")

            # Clean sample rows (up to 3 rows formatted clearly)
            sample_rows = tbl.get("sample", []) or (results[:3] if results else [])
            if sample_rows:
                lines.append("\nSample Data (First 3 Records):")
                for i, row in enumerate(sample_rows[:3], start=1):
                    row_items = [f"{k}: {v}" for k, v in list(row.items())[:8]]
                    lines.append(f"  Record {i}: " + " | ".join(row_items))
        elif profile:
            lines.append(f"Total Rows: {profile.get('row_count', 0)}")
            lines.append(f"Columns: {list(profile.get('columns', {}).keys())}")

        return "\n".join(lines)

    @staticmethod
    def _is_valid_overview_answer(answer: str, overview: dict[str, Any]) -> bool:
        """Validate that the model generated a genuine natural-language overview without code or execution chatter."""
        if not answer or len(answer.strip()) < 80:
            return False

        normalized = answer.casefold()

        # Reject answers containing programming code or scripts
        code_markers = (
            "```python",
            "```sql",
            "```bash",
            "import pandas",
            "import numpy",
            "pd.read_csv",
            "pd.to_datetime",
            "def parse",
            "def clean",
            "plt.",
            "sns.",
        )
        if any(marker in normalized for marker in code_markers):
            return False

        # Reject refusal / clarification cop-outs
        refusal_markers = (
            "didn't specify",
            "did not specify",
            "please let me know which question",
            "as an ai",
            "i cannot determine",
            "no table metadata",
        )
        if any(marker in normalized for marker in refusal_markers):
            return False

        return True

    @staticmethod
    def _is_clarification_response(answer: str) -> bool:
        """Detect when the model ignored a broad overview request."""
        normalized = answer.casefold()
        return any(
            phrase in normalized
            for phrase in (
                "didn't specify",
                "did not specify",
                "please let me know which question",
                "which question you would like",
            )
        )

    @staticmethod
    def _generate_dynamic_follow_ups(overview: dict[str, Any]) -> list[str]:
        """Generate domain-agnostic follow-up questions from actual dataset columns."""
        tables = overview.get("tables", [])
        if not tables:
            return [
                "Can you provide summary statistics for this dataset?",
                "What are the main columns and data types?",
                "Are there any missing or duplicate values?",
            ]

        numeric_cols: list[str] = []
        categorical_cols: list[str] = []
        date_cols: list[str] = []

        for tbl in tables:
            for col in tbl.get("columns", []):
                cname = str(col.get("name", ""))
                ctype = str(col.get("type", "")).upper()
                if any(t in ctype for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "NUMERIC", "BIGINT", "SMALLINT", "HUGEINT")):
                    if cname not in numeric_cols:
                        numeric_cols.append(cname)
                elif any(t in ctype for t in ("DATE", "TIMESTAMP", "TIME")):
                    if cname not in date_cols:
                        date_cols.append(cname)
                else:
                    if cname not in categorical_cols:
                        categorical_cols.append(cname)

        questions: list[str] = []
        if numeric_cols:
            questions.append(f"What is the distribution of {numeric_cols[0]}?")
        if categorical_cols and numeric_cols:
            questions.append(f"Which {categorical_cols[0]} has the highest {numeric_cols[0]}?")
        elif categorical_cols:
            questions.append(f"What are the top categories in {categorical_cols[0]}?")
        if date_cols and numeric_cols:
            questions.append(f"How has {numeric_cols[0]} changed over time by {date_cols[0]}?")
        elif date_cols:
            questions.append(f"What is the timeline range of {date_cols[0]}?")
        if len(numeric_cols) >= 2 and len(questions) < 3:
            questions.append(f"What is the relationship between {numeric_cols[0]} and {numeric_cols[1]}?")

        fallback_defaults = [
            "What are the top summary statistics across all columns?",
            "Are there any unusual outliers or anomalies in the data?",
            "Can you break down the dataset by key dimensions?",
        ]
        for default_q in fallback_defaults:
            if len(questions) < 3 and default_q not in questions:
                questions.append(default_q)

        return questions[:3]

    def _overview_fallback(self, overview: dict[str, Any]) -> dict[str, Any]:
        """Provide a rich Grok-style structured walkthrough of the dataset across all user tables using domain classifier."""
        tables = overview.get("tables", [])
        if not tables:
            return {
                "answer": "No dataset is currently loaded. Please upload a dataset in the sidebar to begin chatting with your data.",
                "key_insights": [],
                "follow_up_questions": AnalyzerAgent._generate_dynamic_follow_ups(overview),
            }

        sections: list[str] = []
        insights: list[str] = []

        for table in tables:
            columns = table.get("columns", [])
            column_names = [str(column.get("name")) for column in columns]
            table_name = str(table.get("name"))
            row_count = table.get("row_count", 0)
            sample_rows = table.get("sample", [])

            dtypes = {str(c.get("name")): str(c.get("type")) for c in columns if "name" in c}
            domain_info = classify_domain(
                column_names, dtypes, sample_rows, model=getattr(self, "model", "llama3.2"), base_url=getattr(self, "base_url", "http://localhost:11434")
            )
            domain = domain_info.get("domain", table_name.replace("_", " ").title())
            purpose = domain_info.get("reason", "General exploratory data analysis, statistical profiling, and pattern discovery.")

            demographics = [c for c in column_names if any(k in c.lower() for k in ("age", "sex", "gender", "unit", "location", "country", "region", "state", "city"))]
            metrics_cols = [c for c in column_names if any(k in c.lower() for k in ("price", "amount", "cost", "revenue", "salary", "total", "score", "count", "value", "quantity"))]
            dates_cols = [c for c in column_names if any(k in c.lower() for k in ("date", "time", "year", "month", "created", "updated", "joined"))]
            other_cols = [c for c in column_names if c not in demographics + metrics_cols + dates_cols]

            col_cats: list[str] = []
            if demographics:
                col_cats.append("- **Demographics & Identification**: " + ", ".join([f"`{c}`" for c in demographics]))
            if metrics_cols:
                col_cats.append("- **Numeric & KPI Metrics**: " + ", ".join([f"`{c}`" for c in metrics_cols]))
            if dates_cols:
                col_cats.append("- **Dates & Timestamps**: " + ", ".join([f"`{c}`" for c in dates_cols]))
            if other_cols:
                col_cats.append("- **Attributes & Descriptors**: " + ", ".join([f"`{c}`" for c in other_cols[:12]]))

            col_breakdown = "\n".join(col_cats) if col_cats else ", ".join([f"`{c}`" for c in column_names[:15]])

            answer = (
                f"**This is a {domain} dataset** containing **{row_count:,} records** across **{len(column_names)} columns**.\n\n"
                f"### Key Characteristics\n"
                f"- **Dataset Table**: `{table_name}`\n"
                f"- **Size**: {row_count:,} rows × {len(column_names)} columns\n"
                f"- **Main Purpose**: {purpose}\n\n"
                f"### Core Column Breakdown & Categories\n"
                f"{col_breakdown}\n\n"
                f"### Summary\n"
                f"In short, the table `{table_name}` is a structured collection of {domain.lower()} data designed for analyzing trends, evaluating key metrics, and performing conversational queries.\n\n"
                f"💡 *Tip: You can view and download the full executive report (HTML & JSON) in the **📊 Dataset Report** tab above.*"
            )

            sections.append(answer)
            insights.append(f"{domain} table `{table_name}` loaded with {row_count:,} records across {len(column_names)} columns.")

        return {
            "answer": "\n\n".join(sections),
            "key_insights": list(dict.fromkeys(insights))[:5],
            "follow_up_questions": domain_info.get("suggested_questions")[:3] if domain_info.get("suggested_questions") else AnalyzerAgent._generate_dynamic_follow_ups(overview),
        }

    @staticmethod
    def _chart_spec(results: list[dict[str, Any]], columns: list[str]) -> dict[str, Any] | None:
        """Build a simple chart spec from the first categorical and numeric columns."""
        if not results or len(columns) < 2:
            return None
        numeric = next(
            (
                column
                for column in columns
                if any(isinstance(row.get(column), (int, float)) for row in results)
            ),
            None,
        )
        category = next((column for column in columns if column != numeric), None)
        return {"type": "bar", "x": category, "y": numeric} if numeric and category else None
