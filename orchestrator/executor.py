"""
orchestrator/executor.py
─────────────────────────
The Executor takes a Plan and runs each AgentTask in order,
passing results between steps and collecting a full run report.

It wires together all components:
  CleaningAgent → ProfilerAgent → MLEngine → SQLAgent → CodeAgent → InsightAgent
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Callable
import time
import pandas as pd

from agents      import SQLAgent, CleaningAgent, CodeAgent, InsightAgent, AgentResult
from profiler    import ProfilerAgent
from ml_engine   import MLEngine
from .planner    import Plan, AgentTask


@dataclass
class StepReport:
    """Result of one executed step."""
    step:        int
    agent:       str
    task:        str
    success:     bool
    output:      Optional[str]   = None
    code:        Optional[str]   = None
    data:        Optional[object] = None
    duration_sec: float          = 0.0
    error:       Optional[str]   = None
    warnings:    list[str]       = field(default_factory=list)


@dataclass
class RunReport:
    """Full report of an orchestration run."""
    goal:        str
    success:     bool
    steps:       list[StepReport]  = field(default_factory=list)
    final_insight: Optional[str]  = None
    total_sec:   float             = 0.0
    error:       Optional[str]     = None

    # Artifacts produced during the run
    clean_df:    Optional[pd.DataFrame] = None
    result_df:   Optional[pd.DataFrame] = None   # SQL / code result
    ml_result:   Optional[object]       = None


class Executor:
    """
    Executes an orchestration Plan step by step.

    Usage
    ─────
        executor = Executor(api_key="sk-ant-...")
        report   = executor.run(plan, df, on_step=callback)
        print(report.final_insight)
    """

    def __init__(self, api_key: str = ""):
        self.api_key       = api_key
        self._pa           = ProfilerAgent()
        self._ml           = MLEngine()

    def run(
        self,
        plan:    Plan,
        df:      pd.DataFrame,
        on_step: Callable[[int, str, str], None] | None = None,
    ) -> RunReport:
        """
        Execute all steps in the plan.

        Parameters
        ----------
        plan    : Plan from Planner.create_plan().
        df      : The active DataFrame.
        on_step : Optional callback(step_num, agent_name, status) for live UI updates.
        """
        report = RunReport(goal=plan.goal, success=False)
        t_start = time.time()

        # Working state — agents share these as they run
        working_df      = df.copy()
        profile         = None
        recommendation  = None
        ml_result       = None
        sql_result_df   = None
        code_result     = None
        insight_outputs: list[str] = []

        for task in plan.tasks:
            if on_step:
                on_step(task.step, task.agent, "running")

            task.status = "running"
            t0 = time.time()
            step_report = self._run_step(
                task, working_df, profile, recommendation, ml_result,
                sql_result_df, code_result,
            )
            step_report.duration_sec = round(time.time() - t0, 2)
            report.steps.append(step_report)

            if not step_report.success:
                task.status = "failed"
                if on_step:
                    on_step(task.step, task.agent, "failed")
                # Non-fatal: continue to next step unless it's a hard dependency
                continue

            task.status = "done"
            if on_step:
                on_step(task.step, task.agent, "done")

            # ── Propagate results forward ─────────────────────────────
            if task.agent == "cleaning" and isinstance(step_report.data, pd.DataFrame):
                working_df = step_report.data

            if task.agent == "profiler" and step_report.data:
                profile, recommendation = step_report.data

            if task.agent == "ml":
                ml_result = step_report.data
                report.ml_result = ml_result

            if task.agent == "sql" and isinstance(step_report.data, pd.DataFrame):
                sql_result_df = step_report.data
                report.result_df = sql_result_df

            if task.agent == "code":
                code_result = step_report.data

            if task.agent == "insight" and step_report.output:
                insight_outputs.append(step_report.output)

        # ── Final assembly ────────────────────────────────────────────
        report.clean_df      = working_df
        report.final_insight = "\n\n---\n\n".join(insight_outputs) if insight_outputs else None
        report.total_sec     = round(time.time() - t_start, 2)
        report.success       = any(s.success for s in report.steps)

        return report

    # ── Step dispatcher ───────────────────────────────────────────────────────

    def _run_step(
        self,
        task:           AgentTask,
        df:             pd.DataFrame,
        profile,
        recommendation,
        ml_result,
        sql_result_df,
        code_result,
    ) -> StepReport:

        agent = task.agent.lower()

        try:
            if agent == "cleaning":
                return self._run_cleaning(task, df)
            elif agent == "profiler":
                return self._run_profiler(task, df)
            elif agent == "ml":
                return self._run_ml(task, df, profile, recommendation)
            elif agent == "sql":
                return self._run_sql(task, df)
            elif agent == "code":
                return self._run_code(task, df)
            elif agent == "insight":
                return self._run_insight(task, df, profile, recommendation,
                                         ml_result, sql_result_df, code_result)
            else:
                return StepReport(step=task.step, agent=agent, task=task.task,
                                  success=False, error=f"Unknown agent: {agent}")
        except Exception as exc:
            return StepReport(step=task.step, agent=agent, task=task.task,
                              success=False, error=str(exc))

    # ── Individual step runners ───────────────────────────────────────────────

    def _run_cleaning(self, task: AgentTask, df: pd.DataFrame) -> StepReport:
        agent  = CleaningAgent(api_key=self.api_key)
        result = agent.run(
            df,
            aggressive=task.config.get("aggressive", False),
            target_col=task.config.get("target_col"),
        )
        return StepReport(
            step=task.step, agent="cleaning", task=task.task,
            success=result.success,
            output=result.output,
            data=result.data,
            warnings=result.warnings,
            error=result.error,
        )

    def _run_profiler(self, task: AgentTask, df: pd.DataFrame) -> StepReport:
        target = task.config.get("target_col")
        try:
            profile, rec = self._pa.run(df, target_col=target)
            summary = (
                f"Data profiled: {profile.row_count:,} rows, {profile.col_count} columns. "
                f"Target: '{profile.target_col}' ({profile.target_kind}). "
                f"Recommended: {rec.primary}."
            )
            return StepReport(
                step=task.step, agent="profiler", task=task.task,
                success=True, output=summary,
                data=(profile, rec),
            )
        except Exception as exc:
            return StepReport(step=task.step, agent="profiler", task=task.task,
                              success=False, error=str(exc))

    def _run_ml(
        self, task: AgentTask, df: pd.DataFrame, profile, recommendation
    ) -> StepReport:
        if profile is None or recommendation is None:
            # Auto-profile first
            try:
                profile, recommendation = self._pa.run(df)
            except Exception as exc:
                return StepReport(step=task.step, agent="ml", task=task.task,
                                  success=False, error=f"Could not auto-profile: {exc}")

        technique = task.config.get("technique") or recommendation.primary
        try:
            result = self._ml.run(
                df, profile, recommendation,
                override_technique=technique,
                run_cv=task.config.get("run_cv", False),
                test_size=task.config.get("test_size", 0.2),
            )
            if not result.success:
                return StepReport(step=task.step, agent="ml", task=task.task,
                                  success=False, error=result.error)

            tr = result.training
            # Build metrics summary
            if result.task_type == "classification":
                metrics_str = (f"Accuracy: {tr.accuracy:.1%}, F1: {tr.f1:.3f}"
                               + (f", AUC: {tr.auc_roc:.3f}" if tr.auc_roc else ""))
            elif result.task_type == "regression":
                metrics_str = f"R²: {tr.r2:.3f}, RMSE: {tr.rmse:.2f}, MAE: {tr.mae:.2f}"
            else:
                metrics_str = f"Clusters: {tr.n_clusters_found}, Silhouette: {tr.silhouette}"

            output = f"Trained {technique}. {metrics_str}."

            return StepReport(
                step=task.step, agent="ml", task=task.task,
                success=True, output=output, data=result,
            )
        except Exception as exc:
            return StepReport(step=task.step, agent="ml", task=task.task,
                              success=False, error=str(exc))

    def _run_sql(self, task: AgentTask, df: pd.DataFrame) -> StepReport:
        agent  = SQLAgent(api_key=self.api_key)
        result = agent.run(df, task.task, table=task.config.get("table", "data"))
        return StepReport(
            step=task.step, agent="sql", task=task.task,
            success=result.success,
            output=result.output,
            code=result.code,
            data=result.data,
            warnings=result.warnings,
            error=result.error,
        )

    def _run_code(self, task: AgentTask, df: pd.DataFrame) -> StepReport:
        agent  = CodeAgent(api_key=self.api_key)
        result = agent.run(df, task.task)
        return StepReport(
            step=task.step, agent="code", task=task.task,
            success=result.success,
            output=result.output,
            code=result.code,
            data=result.data,
            warnings=result.warnings,
            error=result.error,
        )

    def _run_insight(
        self, task: AgentTask, df, profile, recommendation,
        ml_result, sql_result_df, code_result,
    ) -> StepReport:
        agent = InsightAgent(api_key=self.api_key)

        # Build context from everything gathered so far
        context_parts = [f"Analysis goal: {task.task}"]

        if profile:
            context_parts.append(
                f"Data: {profile.row_count:,} rows, {profile.col_count} columns. "
                f"Target: '{profile.target_col}' ({profile.target_kind}). "
                f"Quality score: {profile.quality_score}/100."
            )

        if ml_result and ml_result.success:
            tr = ml_result.training
            if ml_result.task_type == "classification":
                context_parts.append(
                    f"ML model ({ml_result.technique}): "
                    f"accuracy={tr.accuracy:.1%}, f1={tr.f1:.3f}"
                )
            elif ml_result.task_type == "regression":
                context_parts.append(
                    f"ML model ({ml_result.technique}): "
                    f"r2={tr.r2:.3f}, rmse={tr.rmse:.2f}"
                )

        if sql_result_df is not None:
            context_parts.append(
                f"SQL analysis returned {len(sql_result_df):,} rows with columns: "
                f"{list(sql_result_df.columns)[:5]}"
            )

        if code_result is not None and isinstance(code_result, pd.DataFrame):
            context_parts.append(
                f"Code analysis result: {code_result.shape[0]} rows × {code_result.shape[1]} cols"
            )

        context = "\n".join(context_parts)

        # If ML results exist, use the richer ML summary
        if ml_result and ml_result.success and profile:
            tr = ml_result.training
            pr = ml_result.prep
            metrics = {}
            if ml_result.task_type == "classification":
                metrics = {"accuracy": tr.accuracy, "f1": tr.f1,
                           "precision": tr.precision, "recall": tr.recall}
            elif ml_result.task_type == "regression":
                metrics = {"r2": tr.r2, "rmse": tr.rmse, "mae": tr.mae}
            else:
                metrics = {"silhouette": tr.silhouette, "clusters": tr.n_clusters_found}

            result = agent.summarise_ml(
                technique   = ml_result.technique,
                metrics     = {k: v for k, v in metrics.items() if v is not None},
                task_type   = ml_result.task_type,
                target      = pr.target_name if pr else "target",
                feature_imp = tr.feature_importance,
                n_train     = len(pr.X_train) if pr else 0,
                n_test      = len(pr.X_test)  if pr else 0,
                class_names = pr.class_names  if pr else None,
            )
        else:
            result = agent.answer_question(task.task, df=df, context=context)

        return StepReport(
            step=task.step, agent="insight", task=task.task,
            success=result.success,
            output=result.output,
            error=result.error,
        )