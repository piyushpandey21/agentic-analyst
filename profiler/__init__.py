"""
profiler/__init__.py
─────────────────────
ProfilerAgent is the single class the rest of the system uses.
It runs DataProfiler + MLSelector in one call.
"""

from __future__ import annotations
import pandas as pd
from .data_profiler import DataProfiler, DataProfile
from .ml_selector   import MLSelector, MLRecommendation


class ProfilerAgent:
    """
    Combines DataProfiler + MLSelector into a single agent.

    Usage
    ─────
        agent = ProfilerAgent()
        profile, recommendation = agent.run(df, target_col="churn")
    """

    def __init__(self):
        self._profiler = DataProfiler()
        self._selector = MLSelector()

    def run(
        self,
        df: pd.DataFrame,
        target_col: str | None = None,
        user_technique: str | None = None,
    ) -> tuple[DataProfile, MLRecommendation]:
        """
        Profile the DataFrame and recommend an ML technique.

        Parameters
        ----------
        df             : The loaded DataFrame.
        target_col     : Column to predict (None = auto-detect).
        user_technique : If the user specified a technique, pass it here.

        Returns
        -------
        (DataProfile, MLRecommendation)
        """
        profile        = self._profiler.profile(df, target_col=target_col)
        recommendation = self._selector.select(profile, user_specified=user_technique)

        # Attach recommendation back to profile for easy access
        profile.ml_recommendation = recommendation.primary
        profile.ml_reasoning       = recommendation.reasoning

        return profile, recommendation


__all__ = ["ProfilerAgent", "DataProfile", "MLRecommendation", "DataProfiler", "MLSelector"]