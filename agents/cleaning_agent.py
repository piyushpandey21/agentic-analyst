"""
agents/cleaning_agent.py
─────────────────────────
The Data Cleaning Agent detects quality issues and fixes them.

What it does
────────────
  1. Detects: nulls, duplicates, outliers, wrong types, inconsistent
              categories, whitespace, mixed case
  2. Asks Claude which fixes to apply and why
  3. Applies fixes to the DataFrame
  4. Returns the cleaned DataFrame + a change report
"""

from __future__ import annotations
import re
import pandas as pd
import numpy as np

from .base import BaseAgent, AgentResult


class CleaningAgent(BaseAgent):
    """
    Detects and fixes data quality issues in a DataFrame.

    Usage
    ─────
        agent  = CleaningAgent(api_key="sk-ant-...")
        result = agent.run(df=my_df, aggressive=False)
        clean_df = result.data
        print(result.output)   # what was fixed
    """

    name = "Data Cleaning Agent"

    SYSTEM_PROMPT = """You are a data cleaning expert.
Given a dataset profile with quality issues, recommend specific cleaning actions.

Respond ONLY with a JSON object in this exact format:
{
  "actions": [
    {
      "issue": "short description of the problem",
      "column": "column_name or 'all'",
      "action": "one of: drop_duplicates | fill_nulls_median | fill_nulls_mode | fill_nulls_constant | drop_null_rows | fix_whitespace | fix_case | clip_outliers | drop_column | convert_type",
      "value": "optional value for fill_nulls_constant or convert_type",
      "reason": "one sentence why this fix is appropriate"
    }
  ],
  "summary": "one paragraph summarising what was cleaned and why"
}

Only recommend actions that are clearly beneficial. Avoid dropping columns unless they are useless (>70% null or constant).
"""

    def run(
        self,
        df:         pd.DataFrame,
        aggressive: bool = False,
        target_col: str | None = None,
    ) -> AgentResult:
        """
        Parameters
        ----------
        df          : Raw DataFrame to clean.
        aggressive  : If True, apply more aggressive cleaning (more null drops etc).
        target_col  : Target column — never drop or heavily impute this.
        """
        task = "Clean and fix data quality issues"
        steps: list[str] = []
        warnings: list[str] = []

        # ── 1. Profile the issues ─────────────────────────────────────
        issues = self._detect_issues(df)
        steps.append(f"Detected {len(issues)} quality issues.")

        if not issues:
            return self._make_ok(
                task,
                output="No significant quality issues detected. Data looks clean!",
                data=df.copy(),
                steps=["No issues found — data returned unchanged."],
            )

        # ── 2. Ask Claude which fixes to apply ───────────────────────
        issues_text = "\n".join(f"- {i}" for i in issues)
        profile_text = self._df_summary(df)

        user_msg = f"""Dataset profile:
{profile_text}

Quality issues detected:
{issues_text}

Target column (do not drop or alter significantly): {target_col or 'none'}
Aggressive mode: {aggressive}

What cleaning actions should be applied?"""

        try:
            raw, usage = self._ask_claude(self.SYSTEM_PROMPT, user_msg, max_tokens=1500)
            steps.append("Received cleaning plan from Claude.")
        except RuntimeError as exc:
            # Fallback: apply basic cleaning without AI
            return self._basic_clean(df, task, steps, str(exc))

        # ── 3. Parse Claude's response ────────────────────────────────
        plan = self._extract_json(raw)
        actions = plan.get("actions", [])
        summary = plan.get("summary", "")

        if not actions:
            return self._basic_clean(df, task, steps, "No actions parsed from Claude response.")

        steps.append(f"Planned {len(actions)} cleaning actions.")

        # ── 4. Apply fixes ────────────────────────────────────────────
        clean_df = df.copy()
        applied: list[str] = []

        for act in actions:
            col    = act.get("column", "all")
            action = act.get("action", "")
            value  = act.get("value", "")
            reason = act.get("reason", "")

            try:
                result_msg = self._apply_action(
                    clean_df, action, col, value, target_col, aggressive
                )
                if result_msg:
                    applied.append(f"✓ {act.get('issue','')} — {result_msg}")
            except Exception as exc:
                warnings.append(f"Could not apply '{action}' on '{col}': {exc}")

        steps.extend(applied)
        steps.append(f"Cleaning complete. Shape: {df.shape} → {clean_df.shape}")

        # ── 5. Build output text ──────────────────────────────────────
        rows_removed = df.shape[0] - clean_df.shape[0]
        cols_removed = df.shape[1] - clean_df.shape[1]

        output_lines = [
            summary or "Cleaning complete.",
            "",
            f"**Changes made:**",
            f"- Rows: {df.shape[0]:,} → {clean_df.shape[0]:,} ({rows_removed:,} removed)",
            f"- Columns: {df.shape[1]} → {clean_df.shape[1]} ({cols_removed} removed)",
            "",
        ]
        output_lines += [f"  {a}" for a in applied]
        output = "\n".join(output_lines)

        return self._make_ok(
            task,
            output=output,
            data=clean_df,
            steps=steps,
            warnings=warnings,
            token_usage=usage,
        )

    # ── Issue detection ───────────────────────────────────────────────────────

    def _detect_issues(self, df: pd.DataFrame) -> list[str]:
        issues: list[str] = []
        n = len(df)

        # Duplicates
        dups = df.duplicated().sum()
        if dups > 0:
            issues.append(f"{dups:,} duplicate rows ({dups/n*100:.1f}%)")

        for col in df.columns:
            s = df[col]
            null_pct = s.isna().mean() * 100

            # High nulls
            if null_pct > 50:
                issues.append(f"'{col}': {null_pct:.1f}% missing values (very high)")
            elif null_pct > 10:
                issues.append(f"'{col}': {null_pct:.1f}% missing values")

            # Constant column
            if s.nunique() <= 1:
                issues.append(f"'{col}': constant column (zero variance)")
                continue

            # Numeric issues
            if pd.api.types.is_numeric_dtype(s):
                clean = s.dropna()
                if len(clean) > 4:
                    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
                    iqr = q3 - q1
                    if iqr > 0:
                        outliers = ((clean < q1 - 3*iqr) | (clean > q3 + 3*iqr)).sum()
                        if outliers > 0:
                            issues.append(f"'{col}': {outliers} extreme outliers (IQR×3)")

            # String issues
            if s.dtype == object:
                sample = s.dropna().astype(str)
                # Whitespace
                if (sample != sample.str.strip()).any():
                    issues.append(f"'{col}': leading/trailing whitespace detected")
                # Mixed case inconsistency
                lower = sample.str.lower()
                if sample.nunique() > lower.nunique():
                    issues.append(f"'{col}': mixed case inconsistency (e.g. 'Yes' vs 'yes')")

        return issues

    # ── Action applicator ─────────────────────────────────────────────────────

    def _apply_action(
        self,
        df:         pd.DataFrame,
        action:     str,
        col:        str,
        value:      str,
        target_col: str | None,
        aggressive: bool,
    ) -> str | None:

        if action == "drop_duplicates":
            before = len(df)
            idx = df.index[~df.duplicated()]
            df = df.loc[idx].reset_index(drop=True)
            return f"Dropped {before - len(df):,} duplicate rows"

        if col == "all" or col not in df.columns:
            return None

        if action == "fill_nulls_median" and pd.api.types.is_numeric_dtype(df[col]):
            med = df[col].median()
            nulls = df[col].isna().sum()
            df[col] = df[col].fillna(med)
            return f"Filled {nulls} nulls in '{col}' with median ({med:.2f})"

        if action == "fill_nulls_mode":
            mode = df[col].mode()
            if len(mode) > 0:
                nulls = df[col].isna().sum()
                df[col] = df[col].fillna(mode[0])
                return f"Filled {nulls} nulls in '{col}' with mode ('{mode[0]}')"

        if action == "fill_nulls_constant":
            nulls = df[col].isna().sum()
            fill_val = value if value else "Unknown"
            df[col] = df[col].fillna(fill_val)
            return f"Filled {nulls} nulls in '{col}' with '{fill_val}'"

        if action == "drop_null_rows":
            if col != target_col or aggressive:
                before = len(df)
                df = df.dropna(subset=[col]).reset_index(drop=True)
                return f"Dropped {before - len(df):,} rows with null '{col}'"

        if action == "fix_whitespace" and df[col].dtype == object:
            df[col] = df[col].str.strip()
            return f"Stripped whitespace in '{col}'"

        if action == "fix_case" and df[col].dtype == object:
            df[col] = df[col].str.lower().str.strip()
            return f"Normalised case in '{col}'"

        if action == "clip_outliers" and pd.api.types.is_numeric_dtype(df[col]):
            q1, q3 = df[col].quantile(0.01), df[col].quantile(0.99)
            before = ((df[col] < q1) | (df[col] > q3)).sum()
            df[col] = df[col].clip(q1, q3)
            return f"Clipped {before} outliers in '{col}' to [1st, 99th] percentile"

        if action == "drop_column":
            if col != target_col:
                df.drop(columns=[col], inplace=True)
                return f"Dropped column '{col}'"

        if action == "convert_type":
            try:
                df[col] = df[col].astype(value)
                return f"Converted '{col}' to {value}"
            except Exception as exc:
                raise ValueError(f"Type conversion failed: {exc}")

        return None

    # ── Basic fallback cleaning ───────────────────────────────────────────────

    def _basic_clean(
        self, df: pd.DataFrame, task: str, steps: list[str], reason: str
    ) -> AgentResult:
        """Apply minimal safe cleaning without AI."""
        clean_df = df.copy()
        applied: list[str] = []
        warnings = [f"Using basic cleaning (AI unavailable: {reason})"]

        # Drop duplicates
        before = len(clean_df)
        clean_df.drop_duplicates(inplace=True)
        clean_df.reset_index(drop=True, inplace=True)
        if len(clean_df) < before:
            applied.append(f"Dropped {before - len(clean_df):,} duplicate rows")

        # Fill numeric nulls with median
        for col in clean_df.select_dtypes(include="number").columns:
            if clean_df[col].isna().any():
                med = clean_df[col].median()
                clean_df[col] = df[col].fillna(med)
                applied.append(f"Filled nulls in '{col}' with median")

        # Strip string whitespace
        for col in clean_df.select_dtypes(include="object").columns:
            clean_df[col] = clean_df[col].str.strip() if clean_df[col].dtype == object else clean_df[col]

        output = "Basic cleaning applied (no API key — AI recommendations unavailable).\n"
        output += "\n".join(f"  ✓ {a}" for a in applied)

        return AgentResult(
            success=True, agent_name=self.name, task=task,
            output=output, data=clean_df,
            steps=steps + applied, warnings=warnings,
        )