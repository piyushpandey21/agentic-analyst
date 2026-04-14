"""
output/report_generator.py
───────────────────────────
Builds a self-contained HTML report combining:
  - Data profile summary
  - ML results and metrics
  - Charts (embedded as base64)
  - Insight text
  - Raw data sample

The report is a single .html file with no external dependencies —
open it in any browser without an internet connection.
"""

from __future__ import annotations
import base64
import datetime
from typing import Optional
import numpy as np
import pandas as pd

from .chart_generator import (
    distribution_charts, correlation_heatmap,
    feature_importance_chart, confusion_matrix_chart,
    actual_vs_predicted, class_distribution,
    cluster_scatter, missing_values_chart,
)


def _b64_img(png_bytes: bytes) -> str:
    if not png_bytes:
        return ""
    return f'<img src="data:image/png;base64,{base64.b64encode(png_bytes).decode()}" style="max-width:100%;border-radius:8px;margin:12px 0">'


def _metric_card(label: str, value: str, color: str = "#7F77DD") -> str:
    return f"""
    <div style="background:#1e1e1e;border:1px solid #333;border-radius:10px;
                padding:16px 20px;text-align:center;min-width:120px">
        <div style="color:#888;font-size:12px;margin-bottom:6px">{label}</div>
        <div style="color:{color};font-size:22px;font-weight:600">{value}</div>
    </div>"""


def _section(title: str, content: str, icon: str = "") -> str:
    return f"""
    <section style="margin:32px 0">
        <h2 style="color:#c0bcf0;border-bottom:1px solid #333;
                   padding-bottom:8px;font-size:18px;font-weight:500">
            {icon} {title}
        </h2>
        {content}
    </section>"""


def generate_html_report(
    df:            pd.DataFrame,
    goal:          str          = "",
    profile=None,
    ml_result=None,
    insight_text:  str          = "",
    source_name:   str          = "Uploaded dataset",
) -> str:
    """
    Build a complete self-contained HTML analysis report.

    Parameters
    ----------
    df           : The analysed DataFrame.
    goal         : The analysis goal / title.
    profile      : DataProfile object (optional).
    ml_result    : MLResult object (optional).
    insight_text : Plain-English insight summary (optional).
    source_name  : Data source label.
    """
    now    = datetime.datetime.now().strftime("%d %b %Y, %H:%M")
    title  = goal or "Data Analysis Report"
    n_rows = len(df)
    n_cols = len(df.columns)

    sections: list[str] = []

    # ── 1. Summary metrics ────────────────────────────────────────────────────
    null_pct  = round(df.isna().sum().sum() / (n_rows * n_cols) * 100, 1)
    dup_count = df.duplicated().sum()
    q_score   = getattr(profile, "quality_score", "—") if profile else "—"
    q_color   = ("#1D9E75" if isinstance(q_score, int) and q_score >= 80
                 else "#EF9F27" if isinstance(q_score, int) and q_score >= 60
                 else "#D85A30")

    metrics_html = f"""
    <div style="display:flex;gap:16px;flex-wrap:wrap;margin:16px 0">
        {_metric_card("Rows",        f"{n_rows:,}")}
        {_metric_card("Columns",     str(n_cols))}
        {_metric_card("Missing",     f"{null_pct}%",  "#EF9F27" if null_pct > 5 else "#1D9E75")}
        {_metric_card("Duplicates",  str(dup_count),  "#D85A30" if dup_count > 0 else "#1D9E75")}
        {_metric_card("Quality",     f"{q_score}/100", q_color)}
    </div>"""
    sections.append(_section("Dataset overview", metrics_html, "📊"))

    # ── 2. Data profile ───────────────────────────────────────────────────────
    if profile:
        target_info = ""
        if profile.target_col:
            target_info = f"""
            <p style="color:#aaa">
                <b style="color:#c0bcf0">Target column:</b> {profile.target_col}
                &nbsp;|&nbsp; <b style="color:#c0bcf0">Task:</b> {profile.target_kind}
                &nbsp;|&nbsp; <b style="color:#c0bcf0">ML recommendation:</b> {profile.ml_recommendation or "—"}
            </p>"""

        issues_html = ""
        if profile.quality_issues:
            issues_html = "<ul style='color:#e8b86d;margin:8px 0'>" + \
                "".join(f"<li>{i}</li>" for i in profile.quality_issues) + "</ul>"

        schema_rows = "".join(
            f"<tr><td>{c.name}</td><td>{c.kind}</td><td>{c.dtype}</td>"
            f"<td>{c.null_pct:.1f}%</td><td>{c.unique_count}</td>"
            f"<td>{'⚠' if c.has_outliers else '—'}</td></tr>"
            for c in profile.columns
        )
        schema_table = f"""
        <table style="width:100%;border-collapse:collapse;font-size:13px;margin-top:12px">
            <thead>
                <tr style="background:#2a2a2a;color:#9090b0">
                    <th style="padding:8px;text-align:left">Column</th>
                    <th>Kind</th><th>Type</th>
                    <th>Nulls %</th><th>Unique</th><th>Outliers</th>
                </tr>
            </thead>
            <tbody style="color:#ccc">{schema_rows}</tbody>
        </table>"""

        profile_content = target_info + issues_html + schema_table
        sections.append(_section("Data profile", profile_content, "🔍"))

    # ── 3. Charts ─────────────────────────────────────────────────────────────
    charts_html = ""

    # Distribution
    dist_bytes = distribution_charts(df)
    if dist_bytes:
        charts_html += "<h3 style='color:#aaa;font-size:14px;margin:20px 0 8px'>Feature distributions</h3>"
        charts_html += _b64_img(dist_bytes)

    # Missing values
    mv_bytes = missing_values_chart(df)
    if mv_bytes:
        charts_html += "<h3 style='color:#aaa;font-size:14px;margin:20px 0 8px'>Missing values</h3>"
        charts_html += _b64_img(mv_bytes)

    # Correlation
    if df.select_dtypes(include="number").shape[1] >= 2:
        corr_bytes = correlation_heatmap(df)
        if corr_bytes:
            charts_html += "<h3 style='color:#aaa;font-size:14px;margin:20px 0 8px'>Correlation heatmap</h3>"
            charts_html += _b64_img(corr_bytes)

    if charts_html:
        sections.append(_section("Visualisations", charts_html, "📈"))

    # ── 4. ML results ─────────────────────────────────────────────────────────
    if ml_result and ml_result.success:
        tr = ml_result.training
        pr = ml_result.prep
        ml_html = f"<p style='color:#aaa'><b style='color:#c0bcf0'>Technique:</b> {ml_result.technique}</p>"

        # Metrics
        if ml_result.task_type == "classification":
            ml_metrics = f"""
            <div style="display:flex;gap:12px;flex-wrap:wrap;margin:12px 0">
                {_metric_card("Accuracy",  f"{tr.accuracy:.1%}"  if tr.accuracy  else "—")}
                {_metric_card("F1 Score",  f"{tr.f1:.4f}"        if tr.f1        else "—", "#1D9E75")}
                {_metric_card("Precision", f"{tr.precision:.4f}" if tr.precision else "—")}
                {_metric_card("Recall",    f"{tr.recall:.4f}"    if tr.recall    else "—")}
                {_metric_card("AUC-ROC",   f"{tr.auc_roc:.4f}"  if tr.auc_roc   else "—", "#EF9F27")}
            </div>"""
            ml_html += ml_metrics

            # Confusion matrix
            if tr.confusion_mat is not None:
                cm_bytes = confusion_matrix_chart(
                    tr.confusion_mat,
                    pr.class_names if pr else []
                )
                if cm_bytes:
                    ml_html += "<h3 style='color:#aaa;font-size:14px;margin:16px 0 8px'>Confusion matrix</h3>"
                    ml_html += _b64_img(cm_bytes)

            # Class distribution
            if pr and pr.y_test is not None:
                cd_bytes = class_distribution(
                    pr.y_test,
                    class_names=pr.class_names,
                    title="Test set class distribution"
                )
                if cd_bytes:
                    ml_html += _b64_img(cd_bytes)

        elif ml_result.task_type == "regression":
            ml_metrics = f"""
            <div style="display:flex;gap:12px;flex-wrap:wrap;margin:12px 0">
                {_metric_card("R²",   f"{tr.r2:.4f}"   if tr.r2   is not None else "—", "#1D9E75")}
                {_metric_card("RMSE", f"{tr.rmse:.4f}" if tr.rmse is not None else "—", "#EF9F27")}
                {_metric_card("MAE",  f"{tr.mae:.4f}"  if tr.mae  is not None else "—")}
                {_metric_card("MAPE", f"{tr.mape:.2f}%" if tr.mape is not None else "—")}
            </div>"""
            ml_html += ml_metrics

            if pr and tr.y_pred is not None:
                avp_bytes = actual_vs_predicted(
                    pr.y_test, tr.y_pred,
                    target_name=pr.target_name if pr else "target"
                )
                if avp_bytes:
                    ml_html += _b64_img(avp_bytes)

        elif ml_result.task_type == "clustering":
            ml_metrics = f"""
            <div style="display:flex;gap:12px;flex-wrap:wrap;margin:12px 0">
                {_metric_card("Clusters",   str(tr.n_clusters_found or "—"))}
                {_metric_card("Silhouette", f"{tr.silhouette:.4f}" if tr.silhouette else "—", "#1D9E75")}
                {_metric_card("DB Index",   f"{tr.davies_bouldin:.4f}" if tr.davies_bouldin else "—")}
            </div>"""
            ml_html += ml_metrics

            if pr and tr.cluster_labels is not None:
                cs_bytes = cluster_scatter(pr.X_test, tr.cluster_labels,
                                           feature_names=pr.feature_names)
                if cs_bytes:
                    ml_html += _b64_img(cs_bytes)

        # Feature importance
        if tr.feature_importance is not None:
            fi_bytes = feature_importance_chart(tr.feature_importance)
            if fi_bytes:
                ml_html += "<h3 style='color:#aaa;font-size:14px;margin:16px 0 8px'>Feature importance</h3>"
                ml_html += _b64_img(fi_bytes)
                # Top features table
                top5 = tr.feature_importance.head(5)
                rows = "".join(
                    f"<tr><td style='padding:6px 12px'>{r['feature']}</td>"
                    f"<td style='padding:6px 12px;color:#c0bcf0'>{r['importance_pct']:.1f}%</td></tr>"
                    for _, r in top5.iterrows()
                )
                ml_html += f"""
                <table style="font-size:13px;color:#ccc;margin-top:8px">
                    <tr style="color:#888"><th style="padding:6px 12px;text-align:left">Feature</th>
                    <th style="padding:6px 12px">Importance</th></tr>{rows}
                </table>"""

        sections.append(_section("ML model results", ml_html, "🤖"))

    # ── 5. Insight text ───────────────────────────────────────────────────────
    if insight_text:
        # Convert markdown-ish to HTML
        insight_html_text = insight_text.replace("\n", "<br>")
        insight_content = f"""
        <div style="background:#1e1e1e;border-left:3px solid #7F77DD;
                    padding:16px 20px;border-radius:0 8px 8px 0;
                    color:#ddd;line-height:1.7;font-size:14px">
            {insight_html_text}
        </div>"""
        sections.append(_section("Analysis insights", insight_content, "💡"))

    # ── 6. Data sample ────────────────────────────────────────────────────────
    sample_rows = "".join(
        f"<tr>{''.join(f'<td style=padding:6px10px>{str(v)[:40]}</td>' for v in row)}</tr>"
        for row in df.head(10).values
    )
    col_headers = "".join(
        f"<th style='padding:6px 10px;text-align:left;color:#9090b0'>{c}</th>"
        for c in df.columns
    )
    sample_content = f"""
    <div style="overflow-x:auto">
    <table style="width:100%;border-collapse:collapse;font-size:12px;color:#ccc">
        <thead><tr style="background:#2a2a2a">{col_headers}</tr></thead>
        <tbody>{sample_rows}</tbody>
    </table>
    </div>
    <p style="color:#666;font-size:12px;margin-top:8px">
        Showing first 10 of {n_rows:,} rows
    </p>"""
    sections.append(_section("Data sample", sample_content, "📋"))

    # ── Assemble HTML ─────────────────────────────────────────────────────────
    all_sections = "\n".join(sections)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
  * {{ box-sizing:border-box; margin:0; padding:0 }}
  body {{ background:#121212; color:#e0e0e0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
         line-height:1.6; padding:0 }}
  .container {{ max-width:960px; margin:0 auto; padding:32px 24px }}
  h1 {{ color:#c0bcf0; font-size:26px; font-weight:600; margin-bottom:4px }}
  .meta {{ color:#666; font-size:13px; margin-bottom:24px }}
  table tr:nth-child(even) {{ background:#1a1a1a }}
  table tr:hover {{ background:#252525 }}
  a {{ color:#7F77DD }}
</style>
</head>
<body>
<div class="container">
  <h1>📊 {title}</h1>
  <p class="meta">Source: {source_name} &nbsp;|&nbsp; Generated: {now}</p>
  {all_sections}
  <footer style="margin-top:48px;padding-top:16px;border-top:1px solid #333;
                 color:#555;font-size:12px;text-align:center">
    Generated by Agentic AI Data Analyst · {now}
  </footer>
</div>
</body>
</html>"""
    return html