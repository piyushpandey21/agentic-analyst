"""
ml_engine/__init__.py
──────────────────────
MLEngine wires Preprocessor → Trainer in one clean call.

Usage
─────
    engine = MLEngine()
    result = engine.run(df, profile, recommendation)
    if result.success:
        print(result.training.accuracy)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd

from profiler.data_profiler import DataProfile
from profiler.ml_selector   import MLRecommendation
from .preprocessor          import Preprocessor, PreprocessResult
from .trainer               import Trainer, TrainingResult


@dataclass
class MLResult:
    success:   bool
    technique: str
    task_type: str
    prep:      Optional[PreprocessResult] = None
    training:  Optional[TrainingResult]   = None
    error:     Optional[str]              = None
    warnings:  list[str] = field(default_factory=list)


class MLEngine:

    def __init__(self):
        self._pre     = Preprocessor()
        self._trainer = Trainer()

    def run(
        self,
        df: pd.DataFrame,
        profile: DataProfile,
        recommendation: MLRecommendation,
        override_technique: str | None = None,
        n_clusters: int = 3,
        test_size: float = 0.2,
        cv_folds: int = 5,
        run_cv: bool = True,
        scale_features: bool = True,
    ) -> MLResult:

        technique = override_technique or recommendation.primary
        task_type = self._resolve_task(profile, recommendation, override_technique)

        # Preprocess
        try:
            prep = self._pre.transform(
                df, profile, task_type,
                test_size=test_size,
                scale_features=scale_features,
            )
        except Exception as exc:
            return MLResult(success=False, technique=technique,
                            task_type=task_type,
                            error=f"Preprocessing failed: {exc}")

        if len(prep.X_train) == 0:
            return MLResult(success=False, technique=technique,
                            task_type=task_type,
                            error="No training samples after preprocessing. "
                                  "Check for excessive null values.")

        # Train
        try:
            training = self._trainer.train(
                technique, prep,
                n_clusters=n_clusters,
                cv_folds=cv_folds,
                run_cv=run_cv,
            )
        except Exception as exc:
            return MLResult(success=False, technique=technique,
                            task_type=task_type,
                            error=f"Training failed: {exc}")

        if not training.success:
            return MLResult(success=False, technique=technique,
                            task_type=task_type, error=training.error)

        return MLResult(
            success=True,
            technique=technique,
            task_type=task_type,
            prep=prep,
            training=training,
            warnings=prep.warnings + training.warnings,
        )

    def _resolve_task(self, profile: DataProfile, rec: MLRecommendation,
                      override_technique: str | None = None) -> str:
        """Determine task type from technique name, recommendation, and profile."""
        # If technique name contains clustering keywords → clustering
        tech = (override_technique or rec.primary or "").lower()
        cluster_keywords = ("cluster", "kmeans", "k-means", "dbscan",
                            "hdbscan", "agglomerative", "hierarchical")
        if any(k in tech for k in cluster_keywords):
            return "clustering"

        # Trust recommendation task_type
        if rec.task_type in ("classification", "regression", "clustering"):
            return rec.task_type
        if rec.task_type in ("timeseries", "nlp", "anomaly"):
            return "regression"

        # Fall back to profile
        if not profile.target_col:
            return "clustering"
        if profile.target_kind == "regression":
            return "regression"
        if profile.target_kind in ("binary_classification", "multiclass"):
            return "classification"
        return "clustering"


__all__ = ["MLEngine", "MLResult", "PreprocessResult", "TrainingResult"]