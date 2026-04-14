"""
agents/code_agent.py
─────────────────────
The Code Agent writes Python analysis code from a natural language
request, executes it safely in a sandboxed environment, and
returns the result with an explanation.

Safety: code runs in a restricted namespace — no file system access,
no network, no imports outside the allowed list.
"""

from __future__ import annotations
import re
import traceback
import pandas as pd
import numpy as np

from .base import BaseAgent, AgentResult


# Allowed imports inside generated code
SAFE_IMPORTS = {
    "pd": pd,
    "pandas": pd,
    "np": np,
    "numpy": np,
    "math": __import__("math"),
    "statistics": __import__("statistics"),
    "re": __import__("re"),
    "json": __import__("json"),
    "collections": __import__("collections"),
    "itertools": __import__("itertools"),
    "datetime": __import__("datetime"),
}

# Forbidden patterns in generated code
FORBIDDEN_PATTERNS = [
    r"\bos\b", r"\bsys\b", r"\bsubprocess\b",
    r"\bopen\b", r"\beval\b", r"\bexec\b",
    r"\b__import__\b", r"\bshutil\b", r"\bpathlib\b",
    r"\brequests\b", r"\burllib\b", r"\bsocket\b",
]


class CodeAgent(BaseAgent):
    """
    Writes and executes Python analysis code.

    Usage
    ─────
        agent  = CodeAgent(api_key="sk-ant-...")
        result = agent.run(
            df      = my_df,
            request = "Calculate the correlation matrix and find the top 3 pairs",
        )
        print(result.output)   # explanation
        print(result.code)     # the Python code
        print(result.data)     # result (DataFrame / dict / string)
    """

    name = "Code Agent"

    SYSTEM_PROMPT = """You are an expert Python data analyst.
Given a DataFrame called `df` and a user request, write clean Python code to answer it.

Rules:
- The DataFrame is already loaded as `df`.
- Only use: pandas (pd), numpy (np), math, statistics, re, json, collections, datetime.
- Do NOT use: os, sys, subprocess, open(), eval(), exec(), requests, urllib.
- Store your final result in a variable called `result`.
  `result` can be a DataFrame, dict, list, string, or number.
- Add 1-2 comment lines explaining what the code does.
- Output ONLY the Python code inside a ```python ... ``` block.
- No print() statements — just assign to `result`.
"""

    def run(
        self,
        df:      pd.DataFrame,
        request: str,
    ) -> AgentResult:
        """
        Parameters
        ----------
        df      : DataFrame to analyse.
        request : Natural language description of the analysis to perform.
        """
        task = request

        # ── Build context ─────────────────────────────────────────────
        profile = self._df_summary(df)

        user_msg = f"""DataFrame profile:
{profile}

User request: {request}

Write Python code using `df` to answer this request.
Store the answer in `result`."""

        # ── Ask Claude for code ───────────────────────────────────────
        steps: list[str] = []
        if not self.api_key:
            code, output = self._local_analysis(df, request)
            if code:
                exec_result, err = self._safe_exec(code, df)
                result_text = self._format_result(exec_result) if not err else f"Error: {err}"
                out = (f"[Demo mode] Generated analysis code locally.\n\n"
                       f"Result:\n{result_text}\n\n"
                       f"Add ANTHROPIC_API_KEY for AI-powered code generation.")
                return self._make_ok(task, output=out, code=code,
                                     data=exec_result,
                                     steps=["Generated code locally (no API key)"],
                                     warnings=["Demo mode — add ANTHROPIC_API_KEY for full AI code generation"])
            return self._make_err(task, "Add ANTHROPIC_API_KEY to enable AI code generation.")
        try:
            raw, usage = self._ask_claude(self.SYSTEM_PROMPT, user_msg)
            steps.append("Generated analysis code via Claude.")
        except RuntimeError as exc:
            return self._make_err(task, str(exc))

        # ── Extract and validate code ─────────────────────────────────
        code = self._extract_code_block(raw, "python")
        if not code:
            return self._make_err(task, "No Python code found in response.")

        # Security scan
        for pattern in FORBIDDEN_PATTERNS:
            if re.search(pattern, code):
                return self._make_err(
                    task,
                    f"Generated code contains forbidden pattern '{pattern}'. "
                    "Please rephrase your request."
                )

        steps.append("Code validated — no forbidden patterns found.")

        # ── Execute code ──────────────────────────────────────────────
        exec_result, exec_error = self._safe_exec(code, df)

        if exec_error:
            # Auto-fix attempt
            steps.append(f"Execution error: {exec_error}. Attempting fix…")
            fix_msg = f"""The following Python code failed:

```python
{code}
```

Error: {exec_error}

DataFrame profile:
{profile}

Fix the code so it works correctly.
Return only the corrected code in a ```python ... ``` block."""
            try:
                fixed_raw, _ = self._ask_claude(self.SYSTEM_PROMPT, fix_msg)
                fixed_code = self._extract_code_block(fixed_raw, "python")
                if fixed_code:
                    exec_result, exec_error2 = self._safe_exec(fixed_code, df)
                    if not exec_error2:
                        code = fixed_code
                        steps.append("Auto-fixed code executed successfully.")
                        exec_error = None
                    else:
                        return self._make_err(task, f"Auto-fix failed: {exec_error2}")
            except Exception:
                return self._make_err(task, f"Execution failed: {exec_error}")

        steps.append("Code executed successfully.")

        # ── Explain the result ────────────────────────────────────────
        result_preview = self._format_result(exec_result)

        explain_msg = f"""The user asked: "{request}"

The Python code produced this result:
{result_preview}

Write a clear 2-4 sentence explanation of what the analysis shows.
Be specific — mention actual values, patterns, or insights from the result."""

        try:
            explanation, _ = self._ask_claude(
                "You are a data analyst explaining Python analysis results clearly.",
                explain_msg,
                max_tokens=400,
            )
        except Exception:
            explanation = f"Analysis complete. Result: {result_preview[:300]}"

        return self._make_ok(
            task,
            output=explanation,
            code=code,
            data=exec_result,
            steps=steps,
            token_usage=usage,
        )

    # ── Local code generation (no API key) ───────────────────────────────────

    def _local_analysis(self, df, request: str) -> tuple[str, str]:
        """Generate basic analysis code from keywords without Claude."""
        q = request.lower()
        num_cols = [c for c in df.columns if df[c].dtype in ("int64","float64","int32","float32")]
        cat_cols = [c for c in df.columns if df[c].dtype == object]

        if any(w in q for w in ("correlation","corr")):
            code = "# Compute correlation matrix for numeric columns\nresult = df.select_dtypes(include='number').corr().round(3)"
            return code, "correlation"
        if any(w in q for w in ("describe","summary","statistics","stats")):
            code = "# Summary statistics for all numeric columns\nresult = df.describe().round(3)"
            return code, "describe"
        if any(w in q for w in ("missing","null","nan")):
            code = "# Count missing values per column\nresult = df.isna().sum().reset_index()\nresult.columns = ['column','missing_count']\nresult['pct'] = (result['missing_count']/len(df)*100).round(2)"
            return code, "missing"
        if any(w in q for w in ("distribution","value_counts","frequency","count")):
            col = next((c for c in cat_cols if c.lower() in q), cat_cols[0] if cat_cols else None)
            if col:
                code = f"# Value counts for {col}\nresult = df['{col}'].value_counts().reset_index()\nresult.columns = ['{col}','count']"
                return code, "value_counts"
        if any(w in q for w in ("duplicate","dupe")):
            code = "# Check for duplicate rows\nresult = {'total_rows': len(df), 'duplicate_rows': int(df.duplicated().sum()), 'unique_rows': int(~df.duplicated()).sum()}"
            return code, "duplicates"
        if num_cols:
            code = f"# Summary statistics\nresult = df[{num_cols[:4]}].describe().round(3)"
            return code, "summary"
        return "", ""

    # ── Safe execution ────────────────────────────────────────────────────────

    def _safe_exec(
        self, code: str, df: pd.DataFrame
    ) -> tuple[object, str | None]:
        """Execute code in a restricted namespace."""
        namespace = {
            "__builtins__": {
                "len": len, "range": range, "enumerate": enumerate,
                "zip": zip, "map": map, "filter": filter,
                "list": list, "dict": dict, "set": set, "tuple": tuple,
                "str": str, "int": int, "float": float, "bool": bool,
                "sorted": sorted, "reversed": reversed, "sum": sum,
                "min": min, "max": max, "abs": abs, "round": round,
                "isinstance": isinstance, "type": type,
                "print": lambda *a, **k: None,  # no-op
            },
            "df": df.copy(),
            **SAFE_IMPORTS,
        }

        try:
            exec(code, namespace)
            result = namespace.get("result", None)
            return result, None
        except Exception:
            return None, traceback.format_exc(limit=3)

    def _format_result(self, result) -> str:
        """Format result for display in prompt."""
        if result is None:
            return "None"
        if isinstance(result, pd.DataFrame):
            return f"DataFrame ({result.shape[0]} rows × {result.shape[1]} cols):\n{result.head(10).to_string()}"
        if isinstance(result, (dict,)):
            import json
            try:
                return json.dumps(result, indent=2, default=str)[:1000]
            except Exception:
                return str(result)[:500]
        if isinstance(result, (list, tuple)):
            return str(result[:20])
        return str(result)[:500]