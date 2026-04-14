"""
orchestrator/planner.py
────────────────────────
The Planner takes a high-level user goal and produces an ordered
list of AgentTask objects — one per step in the analysis pipeline.

Without an API key it uses rule-based planning.
With an API key it asks Claude to produce a smarter plan.

Example goal → plan
───────────────────
Goal: "Analyse customer churn and tell me what drives it"

Plan:
  Step 1 → CleaningAgent  : "Fix data quality issues"
  Step 2 → ProfilerAgent  : "Profile data and detect target variable"
  Step 3 → MLEngine       : "Train churn prediction model"
  Step 4 → SQLAgent       : "Query churn rate by segment"
  Step 5 → InsightAgent   : "Summarise findings and recommendations"
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import re

from agents.base import BaseAgent


@dataclass
class AgentTask:
    """A single step in the orchestration plan."""
    step:        int
    agent:       str          # "cleaning" | "profiler" | "ml" | "sql" | "code" | "insight"
    task:        str          # what this step should do
    depends_on:  list[int]   = field(default_factory=list)   # step numbers this depends on
    config:      dict         = field(default_factory=dict)   # extra params for the agent
    status:      str          = "pending"   # pending | running | done | failed
    result:      Optional[object] = None


@dataclass
class Plan:
    """An ordered list of tasks to execute."""
    goal:    str
    tasks:   list[AgentTask] = field(default_factory=list)
    created: bool            = False


class Planner(BaseAgent):
    """
    Converts a user goal into an ordered list of AgentTasks.

    Usage
    ─────
        planner = Planner(api_key="sk-ant-...")
        plan    = planner.create_plan(goal, df, profile)
    """

    name = "Planner"

    SYSTEM_PROMPT = """You are an AI data analysis orchestrator.
Given a user goal and dataset info, create a step-by-step analysis plan.

Respond ONLY with a JSON array of tasks like this:
[
  {
    "step": 1,
    "agent": "cleaning",
    "task": "Fix data quality issues — handle nulls, duplicates, and outliers",
    "config": {}
  },
  {
    "step": 2,
    "agent": "profiler",
    "task": "Profile the data and auto-detect the target variable",
    "config": {"target_col": null}
  },
  {
    "step": 3,
    "agent": "ml",
    "task": "Train a classification model to predict churn",
    "config": {"technique": "Random Forest Classifier"}
  },
  {
    "step": 4,
    "agent": "sql",
    "task": "What is the churn rate by customer segment?",
    "config": {}
  },
  {
    "step": 5,
    "agent": "insight",
    "task": "Summarise findings and provide actionable recommendations",
    "config": {}
  }
]

Available agents: cleaning, profiler, ml, sql, code, insight
Rules:
- Always start with cleaning if data quality might be an issue
- Always run profiler before ml
- End with insight to summarise
- Keep plans to 3-6 steps
- Only include sql or code steps if they add clear value to the goal
"""

    def create_plan(
        self,
        goal:       str,
        df_summary: str,
        profile_summary: str = "",
    ) -> Plan:
        """
        Parameters
        ----------
        goal            : User's high-level analysis goal.
        df_summary      : Brief description of the loaded data.
        profile_summary : Optional — existing profile info to avoid re-profiling.
        """
        plan = Plan(goal=goal)

        if self.api_key:
            plan.tasks = self._plan_with_claude(goal, df_summary, profile_summary)
        else:
            plan.tasks = self._plan_with_rules(goal, df_summary)

        plan.created = True
        return plan

    # ── Claude-powered planning ───────────────────────────────────────────────

    def _plan_with_claude(
        self, goal: str, df_summary: str, profile_summary: str
    ) -> list[AgentTask]:
        user_msg = f"""User goal: {goal}

Dataset summary:
{df_summary}

{f"Existing profile: {profile_summary}" if profile_summary else ""}

Create an analysis plan to achieve this goal."""

        try:
            raw, _ = self._ask_claude(self.SYSTEM_PROMPT, user_msg, max_tokens=1000)
            return self._parse_plan(raw)
        except Exception:
            return self._plan_with_rules(goal, df_summary)

    def _parse_plan(self, raw: str) -> list[AgentTask]:
        import json, re
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []
        try:
            items = json.loads(match.group())
            tasks = []
            for item in items:
                tasks.append(AgentTask(
                    step       = item.get("step", len(tasks)+1),
                    agent      = item.get("agent", "insight").lower(),
                    task       = item.get("task", ""),
                    depends_on = item.get("depends_on", []),
                    config     = item.get("config", {}),
                ))
            return tasks
        except Exception:
            return []

    # ── Rule-based planning ───────────────────────────────────────────────────

    def _plan_with_rules(self, goal: str, df_summary: str) -> list[AgentTask]:
        """Keyword-based plan generation when no API key is available."""
        g = goal.lower()
        tasks: list[AgentTask] = []
        step = 1

        # Always clean first
        tasks.append(AgentTask(
            step=step, agent="cleaning",
            task="Fix data quality issues — handle nulls, duplicates, and whitespace"
        ))
        step += 1

        # Always profile
        target = self._guess_target(g)
        tasks.append(AgentTask(
            step=step, agent="profiler",
            task="Profile the data and detect column types, target variable, and ML recommendation",
            config={"target_col": target} if target else {},
        ))
        step += 1

        # ML if analysis/predict/classify/forecast/churn/fraud mentioned
        ml_keywords = ("predict","classify","model","churn","fraud","forecast",
                       "analyse","analyze","regression","cluster","segment")
        if any(k in g for k in ml_keywords):
            technique = self._guess_technique(g)
            tasks.append(AgentTask(
                step=step, agent="ml",
                task=f"Train a {'classifier' if self._is_classification(g) else 'model'} to {goal[:60]}",
                config={"technique": technique} if technique else {},
            ))
            step += 1

        # SQL if comparison/segment/group/breakdown mentioned
        sql_keywords = ("segment","group","breakdown","compare","by","per","each","top","bottom")
        if any(k in g for k in sql_keywords):
            sql_q = self._guess_sql_question(g)
            tasks.append(AgentTask(
                step=step, agent="sql",
                task=sql_q,
                config={},
            ))
            step += 1

        # Code for correlation/distribution/outlier analysis
        code_keywords = ("correlation","distribution","outlier","trend","pattern")
        if any(k in g for k in code_keywords):
            tasks.append(AgentTask(
                step=step, agent="code",
                task=f"Compute {next(k for k in code_keywords if k in g)} analysis",
                config={},
            ))
            step += 1

        # Always end with insight
        tasks.append(AgentTask(
            step=step, agent="insight",
            task=f"Summarise all findings and provide actionable recommendations for: {goal}",
        ))

        return tasks

    # ── Keyword helpers ───────────────────────────────────────────────────────

    def _guess_target(self, goal: str) -> str | None:
        for kw in ("churn","fraud","default","survived","price","sales",
                   "revenue","score","rating","target","label"):
            if kw in goal:
                return kw
        return None

    def _guess_technique(self, goal: str) -> str:
        if any(k in goal for k in ("cluster","segment","group")):
            return "K-Means Clustering"
        if any(k in goal for k in ("forecast","time","trend","series")):
            return "Prophet"
        if any(k in goal for k in ("price","revenue","sales","amount","cost")):
            return "Random Forest Regressor"
        return "Random Forest Classifier"

    def _is_classification(self, goal: str) -> bool:
        return any(k in goal for k in ("classify","churn","fraud","default","survived","yes","no"))

    def _guess_sql_question(self, goal: str) -> str:
        if "segment" in goal or "group" in goal:
            return "What is the breakdown by each category?"
        if "top" in goal:
            return "What are the top 10 records?"
        if "compare" in goal:
            return "Compare averages across all categories"
        return "Show the count and average of key columns grouped by category"