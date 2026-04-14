"""
output/chart_generator.py
──────────────────────────
Generates charts from DataFrames and ML results using matplotlib.
Returns charts as base64-encoded PNG strings (embeddable in HTML)
or saves them to a BytesIO buffer for Streamlit display.

Chart types
────────────
  - Distribution histogram
  - Correlation heatmap
  - Feature importance bar chart
  - Confusion matrix heatmap
  - Actual vs Predicted scatter (regression)
  - Class distribution bar
  - Cluster scatter plot
  - Missing values bar chart
  - Time series line chart
"""

from __future__ import annotations
import io
import base64
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ── Colour palette ────────────────────────────────────────────────────────────
PRIMARY   = "#7F77DD"   # purple
SECONDARY = "#1D9E75"   # teal
ACCENT    = "#D85A30"   # coral
GRAY      = "#888780"
BG        = "#1a1a1a"
FG        = "#e0e0e0"

PALETTE   = [PRIMARY, SECONDARY, ACCENT, "#EF9F27", "#378ADD",
             "#D4537E", "#639922", "#5F5E5A"]


def _style_axes(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    """Apply consistent dark-themed styling to an axes."""
    ax.set_facecolor("#2a2a2a")
    ax.tick_params(colors=FG, labelsize=9)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    if title:   ax.set_title(title, fontsize=11, pad=10)
    if xlabel:  ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:  ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, color="#333", linewidth=0.5, linestyle="--", alpha=0.7)


def _fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor=BG, edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _fig_to_base64(fig) -> str:
    return base64.b64encode(_fig_to_bytes(fig)).decode()


# ── Public chart functions ────────────────────────────────────────────────────

def distribution_charts(df: pd.DataFrame, max_cols: int = 6) -> bytes:
    """Histogram grid for all numeric columns."""
    num_cols = df.select_dtypes(include="number").columns[:max_cols]
    n = len(num_cols)
    if n == 0:
        return b""
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 3.5*rows))
    fig.patch.set_facecolor(BG)
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for i, col in enumerate(num_cols):
        ax = axes[i]
        data = df[col].dropna()
        ax.hist(data, bins=30, color=PRIMARY, alpha=0.85, edgecolor="#555")
        _style_axes(ax, title=col, ylabel="Count")
        ax.axvline(data.mean(), color=ACCENT, linewidth=1.5, linestyle="--",
                   label=f"Mean: {data.mean():.1f}")
        ax.legend(fontsize=8, labelcolor=FG, facecolor="#333")

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature distributions", color=FG, fontsize=13, y=1.01)
    plt.tight_layout()
    return _fig_to_bytes(fig)


def correlation_heatmap(df: pd.DataFrame) -> bytes:
    """Correlation matrix heatmap."""
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] < 2:
        return b""
    corr = num_df.corr()
    n    = len(corr)
    size = max(6, min(n * 0.9, 14))
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "custom", [ACCENT, "#2a2a2a", PRIMARY], N=256)
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.ax.tick_params(colors=FG, labelsize=8)

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right",
                       fontsize=8, color=FG)
    ax.set_yticklabels(corr.columns, fontsize=8, color=FG)
    for spine in ax.spines.values(): spine.set_visible(False)

    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(val) > 0.5 else FG)

    ax.set_title("Correlation heatmap", color=FG, fontsize=12, pad=12)
    plt.tight_layout()
    return _fig_to_bytes(fig)


def feature_importance_chart(fi_df: pd.DataFrame, top_n: int = 15) -> bytes:
    """Horizontal bar chart of feature importances."""
    if fi_df is None or fi_df.empty:
        return b""
    top = fi_df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(8, max(4, len(top) * 0.45)))
    fig.patch.set_facecolor(BG)

    colors = [PRIMARY if v >= top["importance"].max() * 0.7 else SECONDARY
              for v in top["importance"]]
    bars = ax.barh(top["feature"], top["importance_pct"],
                   color=colors, alpha=0.9, edgecolor="#444")
    for bar, val in zip(bars, top["importance_pct"]):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=8, color=FG)

    _style_axes(ax, title=f"Top {len(top)} feature importances",
                xlabel="Importance (%)", ylabel="Feature")
    ax.invert_yaxis()
    ax.set_xlim(0, top["importance_pct"].max() * 1.18)
    plt.tight_layout()
    return _fig_to_bytes(fig)


def confusion_matrix_chart(cm: np.ndarray, class_names: list[str]) -> bytes:
    """Confusion matrix heatmap."""
    if cm is None:
        return b""
    n    = len(cm)
    size = max(5, n * 1.2)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "cm", ["#2a2a2a", PRIMARY], N=256)
    im = ax.imshow(cm, cmap=cmap, aspect="auto")
    fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(colors=FG)

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    labels = class_names if class_names else [str(i) for i in range(n)]
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9, color=FG)
    ax.set_yticklabels(labels, fontsize=9, color=FG)

    thresh = cm.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if cm[i,j] < thresh else BG)

    ax.set_xlabel("Predicted", color=FG, fontsize=10)
    ax.set_ylabel("Actual",    color=FG, fontsize=10)
    ax.set_title("Confusion matrix", color=FG, fontsize=12)
    for sp in ax.spines.values(): sp.set_visible(False)
    plt.tight_layout()
    return _fig_to_bytes(fig)


def actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray,
                        target_name: str = "target") -> bytes:
    """Scatter plot of actual vs predicted values for regression."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(BG)

    # Scatter
    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.5, color=PRIMARY, s=18, edgecolors="none")
    mn = min(y_true.min(), y_pred.min())
    mx = max(y_true.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], color=ACCENT, linewidth=1.5,
            linestyle="--", label="Perfect prediction")
    _style_axes(ax, title="Actual vs Predicted",
                xlabel=f"Actual {target_name}", ylabel=f"Predicted {target_name}")
    ax.legend(fontsize=8, labelcolor=FG, facecolor="#333")

    # Residuals
    ax2 = axes[1]
    residuals = y_true - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.5, color=SECONDARY, s=18, edgecolors="none")
    ax2.axhline(0, color=ACCENT, linewidth=1.5, linestyle="--")
    _style_axes(ax2, title="Residuals", xlabel="Predicted", ylabel="Residual")

    fig.suptitle("Regression diagnostics", color=FG, fontsize=13)
    plt.tight_layout()
    return _fig_to_bytes(fig)


def class_distribution(y: np.ndarray, class_names: list[str] | None = None,
                       title: str = "Class distribution") -> bytes:
    """Bar chart of class frequencies."""
    unique, counts = np.unique(y, return_counts=True)
    labels = class_names if class_names and len(class_names) == len(unique) \
             else [str(u) for u in unique]
    fig, ax = plt.subplots(figsize=(max(5, len(unique) * 1.2), 4))
    fig.patch.set_facecolor(BG)
    colors  = PALETTE[:len(unique)]
    bars    = ax.bar(labels, counts, color=colors, alpha=0.9, edgecolor="#444")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(cnt), ha="center", fontsize=9, color=FG)
    _style_axes(ax, title=title, xlabel="Class", ylabel="Count")
    plt.tight_layout()
    return _fig_to_bytes(fig)


def cluster_scatter(X: np.ndarray, labels: np.ndarray,
                    feature_names: list[str] | None = None) -> bytes:
    """2D scatter of clusters (uses first 2 features or PCA)."""
    if X.shape[1] >= 2:
        x_data, y_data = X[:, 0], X[:, 1]
        xlabel = feature_names[0] if feature_names else "Feature 1"
        ylabel = feature_names[1] if feature_names and len(feature_names) > 1 else "Feature 2"
    else:
        return b""

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(BG)
    unique = np.unique(labels)
    for i, lbl in enumerate(unique):
        mask   = labels == lbl
        color  = PALETTE[i % len(PALETTE)]
        name   = f"Noise" if lbl < 0 else f"Cluster {lbl}"
        ax.scatter(x_data[mask], y_data[mask], c=color, alpha=0.7,
                   s=25, label=name, edgecolors="none")

    _style_axes(ax, title="Cluster visualisation",
                xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize=9, labelcolor=FG, facecolor="#333",
              loc="best", framealpha=0.5)
    plt.tight_layout()
    return _fig_to_bytes(fig)


def missing_values_chart(df: pd.DataFrame) -> bytes:
    """Horizontal bar chart of missing value percentages."""
    nulls = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
    nulls = nulls[nulls > 0]
    if nulls.empty:
        return b""
    fig, ax = plt.subplots(figsize=(8, max(3, len(nulls) * 0.4)))
    fig.patch.set_facecolor(BG)
    colors = [ACCENT if v > 30 else PRIMARY for v in nulls.values]
    ax.barh(nulls.index, nulls.values, color=colors, alpha=0.9, edgecolor="#444")
    for i, v in enumerate(nulls.values):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8, color=FG)
    _style_axes(ax, title="Missing values by column",
                xlabel="Missing %", ylabel="Column")
    ax.set_xlim(0, min(nulls.max() * 1.2, 105))
    ax.invert_yaxis()
    plt.tight_layout()
    return _fig_to_bytes(fig)


def timeseries_chart(df: pd.DataFrame, time_col: str,
                     value_col: str) -> bytes:
    """Line chart for time series data."""
    try:
        ts = df[[time_col, value_col]].dropna().sort_values(time_col)
        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_facecolor(BG)
        ax.plot(ts[time_col], ts[value_col], color=PRIMARY,
                linewidth=1.2, alpha=0.9)
        ax.fill_between(ts[time_col], ts[value_col],
                        alpha=0.15, color=PRIMARY)
        _style_axes(ax, title=f"{value_col} over time",
                    xlabel=time_col, ylabel=value_col)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        return _fig_to_bytes(fig)
    except Exception:
        return b""