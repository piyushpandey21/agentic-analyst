"""
output/__init__.py
───────────────────
ExportManager is the single entry point for all output generation.

Produces:
  - HTML report (charts + metrics + insights embedded)
  - CSV exports (clean data, predictions, analysis results)
  - Chart images as bytes (for Streamlit display)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import io
import pandas as pd

from .chart_generator  import (
    distribution_charts, correlation_heatmap,
    feature_importance_chart, confusion_matrix_chart,
    actual_vs_predicted, class_distribution,
    cluster_scatter, missing_values_chart, timeseries_chart,
)
from .report_generator import generate_html_report


@dataclass
class ExportBundle:
    """All generated outputs in one object."""
    html_report:     Optional[str]   = None   # full HTML string
    csv_clean:       Optional[bytes] = None   # cleaned data CSV
    csv_predictions: Optional[bytes] = None   # model predictions CSV
    charts:          dict            = field(default_factory=dict)  # name → bytes
    errors:          list[str]       = field(default_factory=list)


class ExportManager:
    """
    Generates all output formats from analysis results.

    Usage
    ─────
        mgr    = ExportManager()
        bundle = mgr.generate(
            df         = clean_df,
            goal       = "Predict loan defaults",
            profile    = profile,
            ml_result  = ml_result,
            insight    = insight_text,
        )
        # bundle.html_report  → full HTML file
        # bundle.charts       → {"distribution": bytes, "correlation": bytes, ...}
        # bundle.csv_clean    → CSV bytes
    """

    def generate(
        self,
        df:            pd.DataFrame,
        goal:          str          = "",
        profile=None,
        ml_result=None,
        insight_text:  str          = "",
        source_name:   str          = "Uploaded dataset",
    ) -> ExportBundle:

        bundle = ExportBundle()
        errors: list[str] = []

        # ── Charts ────────────────────────────────────────────────────
        try:
            bundle.charts["distribution"] = distribution_charts(df)
        except Exception as e:
            errors.append(f"Distribution chart: {e}")

        try:
            if df.select_dtypes(include="number").shape[1] >= 2:
                bundle.charts["correlation"] = correlation_heatmap(df)
        except Exception as e:
            errors.append(f"Correlation chart: {e}")

        try:
            bundle.charts["missing_values"] = missing_values_chart(df)
        except Exception as e:
            errors.append(f"Missing values chart: {e}")

        if ml_result and ml_result.success:
            tr = ml_result.training
            pr = ml_result.prep
            try:
                if tr.feature_importance is not None:
                    bundle.charts["feature_importance"] = feature_importance_chart(tr.feature_importance)
            except Exception as e:
                errors.append(f"Feature importance chart: {e}")

            try:
                if ml_result.task_type == "classification" and tr.confusion_mat is not None:
                    bundle.charts["confusion_matrix"] = confusion_matrix_chart(
                        tr.confusion_mat, pr.class_names if pr else []
                    )
            except Exception as e:
                errors.append(f"Confusion matrix chart: {e}")

            try:
                if ml_result.task_type == "regression" and pr and tr.y_pred is not None:
                    bundle.charts["actual_vs_predicted"] = actual_vs_predicted(
                        pr.y_test, tr.y_pred,
                        target_name=pr.target_name if pr else "target"
                    )
            except Exception as e:
                errors.append(f"Actual vs predicted chart: {e}")

            try:
                if ml_result.task_type == "clustering" and pr and tr.cluster_labels is not None:
                    bundle.charts["clusters"] = cluster_scatter(
                        pr.X_test, tr.cluster_labels,
                        feature_names=pr.feature_names
                    )
            except Exception as e:
                errors.append(f"Cluster chart: {e}")

        # ── HTML report ───────────────────────────────────────────────
        try:
            bundle.html_report = generate_html_report(
                df=df, goal=goal, profile=profile,
                ml_result=ml_result, insight_text=insight_text,
                source_name=source_name,
            )
        except Exception as e:
            errors.append(f"HTML report: {e}")

        # ── CSV exports ───────────────────────────────────────────────
        try:
            bundle.csv_clean = df.to_csv(index=False).encode()
        except Exception as e:
            errors.append(f"Clean CSV: {e}")

        try:
            if ml_result and ml_result.success:
                tr = ml_result.training
                pr = ml_result.prep
                if ml_result.task_type == "classification" and tr.y_pred is not None and pr:
                    inv = pr.label_encoder.inverse_transform if pr.label_encoder else lambda x: x
                    pred_df = pd.DataFrame({
                        "actual":    inv(pr.y_test.astype(int)),
                        "predicted": inv(tr.y_pred.astype(int)),
                        "correct":   (pr.y_test == tr.y_pred).astype(int),
                    })
                    if tr.y_pred_proba is not None:
                        for i, cls in enumerate(pr.class_names or []):
                            pred_df[f"prob_{cls}"] = tr.y_pred_proba[:, i].round(4)
                    bundle.csv_predictions = pred_df.to_csv(index=False).encode()

                elif ml_result.task_type == "regression" and tr.y_pred is not None and pr:
                    pred_df = pd.DataFrame({
                        "actual":    pr.y_test.round(4),
                        "predicted": tr.y_pred.round(4),
                        "error":     (pr.y_test - tr.y_pred).round(4),
                        "abs_error": abs(pr.y_test - tr.y_pred).round(4),
                    })
                    bundle.csv_predictions = pred_df.to_csv(index=False).encode()

                elif ml_result.task_type == "clustering" and tr.cluster_labels is not None:
                    pred_df = pd.DataFrame({"cluster": tr.cluster_labels})
                    bundle.csv_predictions = pred_df.to_csv(index=False).encode()

        except Exception as e:
            errors.append(f"Predictions CSV: {e}")

        bundle.errors = errors
        return bundle


__all__ = ["ExportManager", "ExportBundle"]