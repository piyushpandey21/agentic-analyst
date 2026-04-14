"""
agents/insight_agent.py
────────────────────────
The Insight Agent reads ML results, data profiles, and analysis
outputs and produces clear, actionable plain-English explanations.

It answers questions like:
  - "What do these results mean?"
  - "What are the key findings?"
  - "What should I do next?"
  - "Which features matter most?"
"""

from __future__ import annotations
from typing import Optional
import pandas as pd

from .base import BaseAgent, AgentResult


class InsightAgent(BaseAgent):
    """
    Converts technical ML/analysis results into plain English insights.

    Usage
    ─────
        agent  = InsightAgent(api_key="sk-ant-...")
        result = agent.summarise_ml(
            technique   = "Random Forest Classifier",
            metrics     = {"accuracy": 0.86, "f1": 0.84},
            feature_imp = feature_importance_df,
            target      = "churn",
            task_type   = "classification",
        )
        print(result.output)   # plain English insight report
    """

    name = "Insight Agent"

    SYSTEM_PROMPT = """You are a senior data scientist explaining ML results
to a business audience with no technical background.

Your explanations must be:
- Clear and jargon-free (define any technical term you use)
- Specific (mention actual numbers and column names)
- Actionable (end with concrete recommendations)
- Structured with clear sections

Never say "the model" — say what the model actually does (e.g. "the churn predictor").
"""

    # ── ML result summary ─────────────────────────────────────────────────────

    def summarise_ml(
        self,
        technique:    str,
        metrics:      dict,
        task_type:    str,
        target:       str,
        feature_imp:  Optional[pd.DataFrame] = None,
        n_train:      int = 0,
        n_test:       int = 0,
        class_names:  list[str] | None = None,
    ) -> AgentResult:
        """
        Generate a plain-English summary of ML training results.
        """
        task = f"Summarise {technique} results"

        # Build feature importance text
        fi_text = ""
        if feature_imp is not None and len(feature_imp) > 0:
            top = feature_imp.head(5)
            fi_text = "\nTop 5 most important features:\n" + "\n".join(
                f"  {i+1}. {row['feature']} ({row['importance_pct']:.1f}% importance)"
                for i, row in top.iterrows()
            )

        # Format metrics
        metrics_text = "\n".join(f"  {k}: {v}" for k, v in metrics.items())

        user_msg = f"""ML Model Results:

Technique: {technique}
Task: {task_type}
Target variable: '{target}'
Training samples: {n_train:,}
Test samples: {n_test:,}
Classes: {', '.join(class_names) if class_names else 'N/A'}

Performance metrics:
{metrics_text}
{fi_text}

Write a clear business-friendly report with these sections:
1. **What this model does** (1-2 sentences)
2. **How well it performs** (interpret the metrics in plain English)
3. **Key drivers** (which features matter most and what that means)
4. **Recommendations** (what actions should be taken based on this)

Keep it under 300 words. Be specific with numbers."""

        try:
            output, usage = self._ask_claude(self.SYSTEM_PROMPT, user_msg, max_tokens=600)
        except RuntimeError as exc:
            output = self._fallback_ml_summary(technique, metrics, task_type, target, fi_text)
            usage  = {}

        return self._make_ok(
            task,
            output=output,
            steps=[f"Summarised {technique} results for target '{target}'"],
            token_usage=usage,
        )

    # ── Data profile summary ──────────────────────────────────────────────────

    def summarise_profile(
        self,
        profile_dict: dict,
        recommendation: str,
    ) -> AgentResult:
        """Generate a plain-English summary of a DataProfile."""
        task = "Summarise data profile"

        user_msg = f"""Data Profile:
{profile_dict}

ML Recommendation: {recommendation}

Write a 150-word plain-English summary of:
1. What the data looks like (size, types, quality)
2. Key data quality issues to be aware of
3. Why the recommended ML approach makes sense for this data"""

        try:
            output, usage = self._ask_claude(self.SYSTEM_PROMPT, user_msg, max_tokens=400)
        except RuntimeError as exc:
            output = f"Data profiled successfully. Recommendation: {recommendation}"
            usage  = {}

        return self._make_ok(task, output=output, token_usage=usage)

    # ── General Q&A ──────────────────────────────────────────────────────────

    def answer_question(
        self,
        question:    str,
        df:          Optional[pd.DataFrame] = None,
        context:     str = "",
    ) -> AgentResult:
        """
        Answer a free-form question about the data or results.
        """
        task = question
        parts = []

        if context:
            parts.append(f"Context:\n{context}")

        if df is not None:
            parts.append(f"Data summary:\n{self._df_summary(df)}")

        parts.append(f"Question: {question}")
        parts.append("Provide a clear, specific answer in 2-4 sentences.")

        user_msg = "\n\n".join(parts)

        try:
            output, usage = self._ask_claude(self.SYSTEM_PROMPT, user_msg, max_tokens=400)
        except RuntimeError as exc:
            return self._make_err(task, str(exc))

        return self._make_ok(task, output=output,
                             steps=["Answered question via Claude"],
                             token_usage=usage)

    # ── Comparison ────────────────────────────────────────────────────────────

    def compare_models(
        self,
        models: list[dict],  # [{"name": ..., "metrics": {...}}, ...]
        task_type: str,
        target: str,
    ) -> AgentResult:
        """Compare multiple model results and recommend the best one."""
        task = "Compare models"

        models_text = "\n\n".join(
            f"Model: {m['name']}\n" + "\n".join(f"  {k}: {v}" for k, v in m['metrics'].items())
            for m in models
        )

        user_msg = f"""These models were trained to predict '{target}' ({task_type}):

{models_text}

Write a 150-word comparison that:
1. Identifies the best-performing model and why
2. Notes any trade-offs between models (accuracy vs interpretability, speed vs performance)
3. Gives a clear recommendation on which to use"""

        try:
            output, usage = self._ask_claude(self.SYSTEM_PROMPT, user_msg, max_tokens=400)
        except RuntimeError as exc:
            return self._make_err(task, str(exc))

        return self._make_ok(task, output=output, token_usage=usage)

    # ── Fallback ──────────────────────────────────────────────────────────────

    def _fallback_ml_summary(
        self, technique, metrics, task_type, target, fi_text
    ) -> str:
        lines = [
            f"**{technique}** was trained to predict **{target}** ({task_type}).",
            "",
            "**Performance:**",
        ]
        for k, v in metrics.items():
            if isinstance(v, float):
                lines.append(f"- {k}: {v:.4f}")
            else:
                lines.append(f"- {k}: {v}")
        if fi_text:
            lines.append("")
            lines.append("**Feature importance:**")
            lines.append(fi_text)
        lines.append("")
        lines.append("*(Add your ANTHROPIC_API_KEY for AI-generated insights.)*")
        return "\n".join(lines)