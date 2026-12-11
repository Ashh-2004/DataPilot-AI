# Universal Dataset Questions — All Topics (10-Question Pack)

A dataset-agnostic set of **10 common questions** covering every core analytics topic in **DataPilot AI**. These prompts are phrased so they work out of the box on **any dataset**—whether it is Sales, SaaS/Subscriptions, HR, Finance, Healthcare, Education, Operations, or Sports—without needing to hardcode column names.

---

## Quick-Use Question Bank

| # | Topic | Universal Question (Copy & Paste) |
|---|---|---|
| 1 | **Dataset Overview & Schema** | *"Give me a complete overview of this dataset: row count, column types, key entities, and what each column represents."* |
| 2 | **Data Quality & Completeness** | *"Check the data quality of this dataset—show missing values, duplicate rows, inconsistent formats, and any columns that need cleaning."* |
| 3 | **Descriptive Statistics & Distributions** | *"Summarize the key numeric metrics (count, mean, median, min, max, standard deviation) and describe their distributions or skewness."* |
| 4 | **Top & Bottom Performers (Ranking)** | *"What are the top 10 and bottom 10 records or categories by the primary value/performance metric?"* |
| 5 | **Group Breakdown & Segmentation** | *"Break down the main metrics across the key categorical groups and highlight which segments contribute the most or perform differently."* |
| 6 | **Time-Series Trends & Seasonality** | *"How do the key metrics change over time? Identify overall growth or decline, spikes, dips, and any recurring seasonal patterns."* |
| 7 | **Correlations & Key Drivers** | *"Which variables are most strongly correlated with each other, and what are the main drivers behind the primary outcome or metric?"* |
| 8 | **Anomaly & Outlier Detection** | *"Detect any unusual outliers, spikes, or anomalous records in the dataset and explain what makes them stand out."* |
| 9 | **Forecasting & Risk / Predictive Outlook** | *"Based on historical patterns, what is the short-term forecast or risk outlook, and which segments or entities need attention?"* |
| 10 | **Executive Summary & Recommendations** | *"Summarize the 5 most important insights from this dataset and recommend concrete next actions based on the findings."* |

---

## Topic-by-Topic Breakdown

### 1. Dataset Overview & Schema
- **Question:** *"Give me a complete overview of this dataset: row count, column types, key entities, and what each column represents."*
- **What it reveals:** Dataset shape, numeric vs. categorical vs. date columns, primary identifiers, and domain context.
- **Required columns:** Any dataset.

### 2. Data Quality & Completeness
- **Question:** *"Check the data quality of this dataset—show missing values, duplicate rows, inconsistent formats, and any columns that need cleaning."*
- **What it reveals:** Null percentages, duplicate IDs/rows, constant or low-variance columns, and potential data-entry issues before trusting downstream metrics.
- **Required columns:** Any dataset.

### 3. Descriptive Statistics & Distributions
- **Question:** *"Summarize the key numeric metrics (count, mean, median, min, max, standard deviation) and describe their distributions or skewness."*
- **What it reveals:** Typical values vs. averages (mean vs. median gap), spread, and whether metrics are skewed or normally distributed.
- **Required columns:** At least 1 numeric column.

### 4. Top & Bottom Performers (Ranking)
- **Question:** *"What are the top 10 and bottom 10 records or categories by the primary value/performance metric?"*
- **What it reveals:** Highest-value contributors, best/worst performing items, and concentration (e.g., whether a small group drives most of the total).
- **Required columns:** 1 numeric column + 1 identifier or categorical column.

### 5. Group Breakdown & Segmentation
- **Question:** *"Break down the main metrics across the key categorical groups and highlight which segments contribute the most or perform differently."*
- **What it reveals:** Category share, group-level averages/totals, and performance gaps across regions, departments, plans, products, or cohorts.
- **Required columns:** 1 categorical column + 1 numeric column (or row counts if no numeric column exists).

### 6. Time-Series Trends & Seasonality
- **Question:** *"How do the key metrics change over time? Identify overall growth or decline, spikes, dips, and any recurring seasonal patterns."*
- **What it reveals:** Period-over-period growth, trend direction, peak/off-peak periods, and sudden inflection points.
- **Required columns:** At least 1 date/timestamp column. *(Skip or replace with "across ordered stages/steps" if the dataset has no date column.)*

### 7. Correlations & Key Drivers
- **Question:** *"Which variables are most strongly correlated with each other, and what are the main drivers behind the primary outcome or metric?"*
- **What it reveals:** Positive/negative relationships between numeric features and which factors most strongly explain an outcome (e.g., revenue, score, churn, cost).
- **Required columns:** 2 or more numeric columns (or 1 numeric + 1 status/outcome column).

### 8. Anomaly & Outlier Detection
- **Question:** *"Detect any unusual outliers, spikes, or anomalous records in the dataset and explain what makes them stand out."*
- **What it reveals:** Extreme values, potential errors, fraud/risk signals, or rare high-impact events along with the attributes driving them.
- **Required columns:** At least 1 numeric column.

### 9. Forecasting & Risk / Predictive Outlook
- **Question:** *"Based on historical patterns, what is the short-term forecast or risk outlook, and which segments or entities need attention?"*
- **What it reveals:** Projected trajectory for key metrics, at-risk entities (e.g., churn, drop-off, SLA breach), and early warning signals.
- **Required columns:** Date column for forecasting, or status/target + feature columns for risk analysis.

### 10. Executive Summary & Recommendations
- **Question:** *"Summarize the 5 most important insights from this dataset and recommend concrete next actions based on the findings."*
- **What it reveals:** Decision-ready synthesis of trends, risks, opportunities, and prioritized next steps.
- **Required columns:** Any dataset.

---

## Tips for Best Results
- **Run in order (1 → 10)** when exploring a brand-new dataset: start with structure and data quality before interpreting rankings, drivers, or forecasts.
- **Follow-up naturally:** Once DataPilot identifies key columns (e.g., `revenue`, `region`, `signup_date`), you can ask follow-ups like *"Break that down further by region"* or *"Filter to the last 6 months."*
- **Multi-table datasets:** If you uploaded multiple related tables, add *"across all joined tables"* to questions 1, 5, 7, or 10.
