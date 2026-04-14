# Agentic AI Data Analyst

A full-stack agentic AI system for automated data analysis built with Python and Streamlit.

## Features
- Multi-source data ingestion (CSV, Excel, SQL, API, PDF)
- Automatic data profiling and ML technique recommendation
- ML engine supporting classification, regression, and clustering
- 4 specialist AI agents (SQL, Cleaning, Code, Insight)
- AI Orchestrator for end-to-end autonomous analysis
- Output layer with HTML reports, charts, and CSV exports

## Setup
```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
streamlit run app.py
```

## Add your API key
Set `ANTHROPIC_API_KEY` in the Specialist Agents page for full AI features.