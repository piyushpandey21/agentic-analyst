"""
orchestrator/__init__.py
─────────────────────────
The Orchestrator combines Planner + Executor into one entry point.

Usage
─────
    orch   = Orchestrator(api_key="sk-ant-...")
    report = orch.run(
        goal    = "Analyse customer churn and find what drives it",
        df      = my_dataframe,
        on_step = lambda step, agent, status: print(f"Step {step} [{agent}]: {status}"),
    )
    print(report.final_insight)
"""

from __future__ import annotations
import pandas as pd
from typing import Callable, Optional

from .planner  import Planner, Plan, AgentTask
from .executor import Executor, RunReport, StepReport


class Orchestrator:
    """
    Single entry point for the full agentic analysis pipeline.

    Planner → (CleaningAgent → ProfilerAgent → MLEngine →
                SQLAgent → CodeAgent → InsightAgent)
    """

    def __init__(self, api_key: str = ""):
        self.api_key  = api_key
        self._planner = Planner(api_key=api_key)
        self._exec    = Executor(api_key=api_key)

    def plan(
        self,
        goal:       str,
        df:         pd.DataFrame,
        profile_summary: str = "",
    ) -> Plan:
        """Create a plan without running it yet."""
        summary = self._df_brief(df)
        return self._planner.create_plan(goal, summary, profile_summary)

    def run(
        self,
        goal:    str,
        df:      pd.DataFrame,
        on_step: Callable[[int, str, str], None] | None = None,
        existing_plan: Plan | None = None,
    ) -> RunReport:
        """
        Plan and execute a full analysis.

        Parameters
        ----------
        goal          : Plain-English analysis goal.
        df            : Active DataFrame.
        on_step       : Callback for live UI progress updates.
        existing_plan : Use a pre-approved plan instead of generating one.
        """
        plan = existing_plan or self.plan(goal, df)
        return self._exec.run(plan, df, on_step=on_step)

    def _df_brief(self, df: pd.DataFrame) -> str:
        n, m = df.shape
        col_info = ", ".join(
            f"{c} ({df[c].dtype})"
            for c in list(df.columns)[:10]
        )
        extra = f" … +{m-10} more" if m > 10 else ""
        nulls = int(df.isna().sum().sum())
        return (
            f"{n:,} rows × {m} columns.\n"
            f"Columns: {col_info}{extra}\n"
            f"Total null cells: {nulls:,}"
        )


__all__ = ["Orchestrator", "Plan", "AgentTask", "RunReport", "StepReport"]