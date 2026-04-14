"""
agents/sql_agent.py
────────────────────
The SQL Agent converts a natural language question into a SQL query,
runs it against the loaded DataFrame (via in-memory SQLite),
and returns the result with an explanation.

It can also:
  - Suggest queries based on the data schema
  - Fix broken queries automatically
  - Explain what a query does in plain English
"""

from __future__ import annotations
import sqlite3
import re
import pandas as pd

from .base import BaseAgent, AgentResult


class SQLAgent(BaseAgent):
    """
    Converts natural language → SQL → result DataFrame.

    Usage
    ─────
        agent  = SQLAgent(api_key="sk-ant-...")
        result = agent.run(
            df       = my_dataframe,
            question = "What is the average salary by department?",
            table    = "employees",
        )
        print(result.output)   # explanation
        print(result.code)     # the SQL query
        print(result.data)     # result DataFrame
    """

    name = "SQL Agent"

    SYSTEM_PROMPT = """You are an expert SQL analyst.
Given a table schema and a user question, write a single clean SQLite SQL query
that answers the question.

Rules:
- Output ONLY the SQL query inside a ```sql ... ``` code block.
- Use the exact table name and column names provided.
- Use SQLite-compatible syntax (no window functions unless simple).
- Always add a LIMIT 1000 unless the user asks for aggregations.
- Do not add any explanation before or after the code block.
- If the question is ambiguous, make a reasonable assumption and query accordingly.
"""

    def run(
        self,
        df:       pd.DataFrame,
        question: str,
        table:    str = "data",
    ) -> AgentResult:
        """
        Parameters
        ----------
        df       : The DataFrame to query.
        question : Natural language question to answer.
        table    : Table name to use in SQL (default "data").
        """
        task = question

        # ── Build schema description ──────────────────────────────────
        schema = self._schema_description(df, table)
        sample = df.head(3).to_string(index=False)

        user_msg = f"""Table schema:
{schema}

Sample data:
{sample}

Question: {question}

Write a SQLite query to answer this question."""

        # ── Ask Claude for SQL ────────────────────────────────────────
        steps = []
        if not self.api_key:
            # No API key — use smart local SQL generation
            sql = self._local_sql_guess(question, df, table)
            if sql:
                result_df, exec_error = self._execute(df, sql, table)
                if not exec_error and result_df is not None:
                    output = (f"[Demo mode] Generated SQL query:\n{sql}\n\n"
                              f"Result: {len(result_df):,} rows × {len(result_df.columns)} columns.\n"
                              f"Add ANTHROPIC_API_KEY for AI-powered SQL generation.")
                    return self._make_ok(task, output=output, code=sql,
                                        data=result_df,
                                        steps=["Generated SQL locally (no API key)"],
                                        warnings=["Demo mode — add ANTHROPIC_API_KEY for full AI SQL generation"])
            return self._make_err(task, "Could not generate SQL without API key. Please add ANTHROPIC_API_KEY.")
        try:
            raw, usage = self._ask_claude(self.SYSTEM_PROMPT, user_msg)
            steps.append("Generated SQL query via Claude.")
        except RuntimeError as exc:
            return self._make_err(task, str(exc))

        # ── Extract SQL from response ─────────────────────────────────
        sql = self._extract_sql(raw)
        if not sql:
            return self._make_err(task, "Could not extract a valid SQL query from the response.")

        steps.append(f"Extracted query: {sql[:80]}…" if len(sql) > 80 else f"Query: {sql}")

        # ── Execute SQL on in-memory SQLite ───────────────────────────
        result_df, exec_error = self._execute(df, sql, table)

        if exec_error:
            # Try to auto-fix once
            steps.append(f"Execution error: {exec_error}. Attempting auto-fix…")
            fix_msg = f"""The following SQL query failed with error: {exec_error}

Query:
```sql
{sql}
```

Schema:
{schema}

Please fix the query and return only the corrected SQL in a ```sql ... ``` block."""
            try:
                fixed_raw, usage2 = self._ask_claude(self.SYSTEM_PROMPT, fix_msg)
                sql2 = self._extract_sql(fixed_raw)
                if sql2:
                    result_df, exec_error2 = self._execute(df, sql2, table)
                    if not exec_error2:
                        sql = sql2
                        steps.append("Auto-fixed query successfully.")
                        exec_error = None
                    else:
                        return self._make_err(task, f"Auto-fix failed: {exec_error2}")
            except Exception:
                return self._make_err(task, f"SQL execution failed: {exec_error}")

        if result_df is None:
            return self._make_err(task, "Query returned no data.")

        steps.append(f"Query returned {len(result_df):,} rows × {len(result_df.columns)} columns.")

        # ── Generate explanation ──────────────────────────────────────
        explain_msg = f"""The user asked: "{question}"

The SQL query used:
```sql
{sql}
```

The result has {len(result_df)} rows and these columns: {list(result_df.columns)}.
First few rows:
{result_df.head(5).to_string(index=False)}

Write a clear 2-3 sentence explanation of what the query does and what the results show.
Be specific — mention actual numbers from the results where helpful."""

        try:
            explanation, _ = self._ask_claude(
                "You are a data analyst explaining SQL results in plain English.",
                explain_msg,
                max_tokens=400,
            )
        except Exception:
            explanation = f"Query executed successfully and returned {len(result_df):,} rows."

        return self._make_ok(
            task,
            output=explanation,
            code=sql,
            data=result_df,
            steps=steps,
            token_usage=usage,
        )

    def suggest_queries(self, df: pd.DataFrame, table: str = "data") -> list[str]:
        """Ask Claude to suggest useful queries for this dataset."""
        schema  = self._schema_description(df, table)
        msg     = f"""Given this table schema:
{schema}

Suggest 5 useful SQL queries a data analyst might want to run.
Return them as a JSON array of objects with keys "question" and "sql".
Only return the JSON array, nothing else."""
        try:
            raw, _ = self._ask_claude(
                "You are a SQL expert. Suggest analytical queries.",
                msg, max_tokens=1000,
            )
            import json, re
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception:
            pass
        return []

    # ── local fallback SQL generation ────────────────────────────────────────

    def _local_sql_guess(self, question: str, df, table: str) -> str:
        """Generate a best-guess SQL query from the question using simple heuristics."""
        q = question.lower()
        cols = list(df.columns)
        num_cols = [c for c in cols if df[c].dtype in ("int64","float64","int32","float32")]
        cat_cols = [c for c in cols if df[c].dtype == object]

        # Average / mean
        if any(w in q for w in ("average","avg","mean")):
            col = next((c for c in num_cols if c.lower() in q), num_cols[0] if num_cols else "*")
            grp = next((c for c in cat_cols if c.lower() in q), None)
            if grp:
                return f"SELECT {grp}, AVG({col}) as avg_{col} FROM {table} GROUP BY {grp} ORDER BY avg_{col} DESC LIMIT 1000"
            return f"SELECT AVG({col}) as avg_{col} FROM {table}"

        # Count
        if any(w in q for w in ("count","how many","number of")):
            grp = next((c for c in cat_cols if c.lower() in q), None)
            if grp:
                return f"SELECT {grp}, COUNT(*) as count FROM {table} GROUP BY {grp} ORDER BY count DESC LIMIT 1000"
            return f"SELECT COUNT(*) as total_rows FROM {table}"

        # Max / top
        if any(w in q for w in ("max","maximum","top","highest","largest")):
            col = next((c for c in num_cols if c.lower() in q), num_cols[0] if num_cols else None)
            if col:
                return f"SELECT * FROM {table} ORDER BY {col} DESC LIMIT 10"

        # Min / lowest
        if any(w in q for w in ("min","minimum","lowest","smallest")):
            col = next((c for c in num_cols if c.lower() in q), num_cols[0] if num_cols else None)
            if col:
                return f"SELECT * FROM {table} ORDER BY {col} ASC LIMIT 10"

        # Sum / total
        if any(w in q for w in ("sum","total")):
            col = next((c for c in num_cols if c.lower() in q), num_cols[0] if num_cols else None)
            grp = next((c for c in cat_cols if c.lower() in q), None)
            if col and grp:
                return f"SELECT {grp}, SUM({col}) as total_{col} FROM {table} GROUP BY {grp} ORDER BY total_{col} DESC"
            if col:
                return f"SELECT SUM({col}) as total_{col} FROM {table}"

        # Default — show sample
        return f"SELECT * FROM {table} LIMIT 100"

    # ── helpers ───────────────────────────────────────────────────────────────

    def _schema_description(self, df: pd.DataFrame, table: str) -> str:
        cols = "\n".join(
            f"  {c} ({df[c].dtype}) — {df[c].nunique()} unique values"
            + (f", e.g. {df[c].dropna().iloc[0]!r}" if df[c].notna().any() else "")
            for c in df.columns
        )
        return f"Table: {table}\nColumns:\n{cols}"

    def _extract_sql(self, text: str) -> str:
        """Extract SQL from ```sql ... ``` or bare SELECT."""
        # Try code block first
        match = re.search(r"```sql\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        # Try bare SQL (starts with SELECT / WITH)
        match = re.search(r"(SELECT|WITH)\s+.*", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(0).strip()
        return ""

    def _execute(
        self, df: pd.DataFrame, sql: str, table: str
    ) -> tuple[pd.DataFrame | None, str | None]:
        """Load df into in-memory SQLite and run the query."""
        try:
            conn = sqlite3.connect(":memory:")
            df.to_sql(table, conn, index=False, if_exists="replace")
            result = pd.read_sql_query(sql, conn)
            conn.close()
            return result, None
        except Exception as exc:
            return None, str(exc)