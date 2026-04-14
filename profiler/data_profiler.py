"""
profiler/data_profiler.py
──────────────────────────
Scans a pandas DataFrame and produces a rich DataProfile object
containing everything the ML selector and orchestrator need to
make smart decisions about the data.

What it detects
───────────────
  - Shape, memory, duplicates
  - Per-column: dtype, nulls, unique count, distribution stats
  - Numeric correlations
  - Date/time columns and time-series signals
  - Text columns (high cardinality strings)
  - Target variable (auto-detected or user-specified)
  - Class imbalance (for classification targets)
  - Data quality score (0–100)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
import numpy as np


# ── Column profile ────────────────────────────────────────────────────────────

@dataclass
class ColumnProfile:
    name:         str
    dtype:        str
    kind:         str          # "numeric" | "categorical" | "datetime" | "text" | "boolean" | "id"
    null_count:   int
    null_pct:     float        # 0.0 – 100.0
    unique_count: int
    unique_pct:   float
    # numeric only
    mean:         Optional[float] = None
    std:          Optional[float] = None
    min:          Optional[float] = None
    max:          Optional[float] = None
    median:       Optional[float] = None
    skewness:     Optional[float] = None
    kurtosis:     Optional[float] = None
    zeros_pct:    Optional[float] = None
    # categorical only
    top_values:   list[tuple]   = field(default_factory=list)  # [(value, count), ...]
    # datetime only
    date_min:     Optional[str] = None
    date_max:     Optional[str] = None
    date_range_days: Optional[int] = None
    # flags
    is_constant:  bool = False
    is_id_like:   bool = False
    has_outliers: bool = False


# ── Full dataset profile ──────────────────────────────────────────────────────

@dataclass
class DataProfile:
    # shape
    row_count:      int
    col_count:      int
    memory_mb:      float
    duplicate_rows: int
    duplicate_pct:  float

    # column breakdown
    columns:        list[ColumnProfile] = field(default_factory=list)

    # column type counts
    numeric_cols:   list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)
    datetime_cols:  list[str] = field(default_factory=list)
    text_cols:      list[str] = field(default_factory=list)
    boolean_cols:   list[str] = field(default_factory=list)
    id_cols:        list[str] = field(default_factory=list)

    # target variable
    target_col:     Optional[str] = None
    target_kind:    Optional[str] = None   # "binary_classification" | "multiclass" |
                                           # "regression" | "unknown"
    target_classes: Optional[int] = None
    class_balance:  Optional[dict] = None  # {class: pct}
    is_imbalanced:  bool = False

    # time series
    has_time_series: bool = False
    time_col:        Optional[str] = None

    # correlations (numeric only)
    high_correlations: list[dict] = field(default_factory=list)  # [{col_a, col_b, r}]

    # quality
    overall_null_pct:  float = 0.0
    quality_score:     int   = 100    # 0–100
    quality_issues:    list[str] = field(default_factory=list)

    # ml recommendation (filled by MLSelector)
    ml_recommendation: Optional[str] = None
    ml_reasoning:      Optional[str] = None


# ── Profiler ──────────────────────────────────────────────────────────────────

class DataProfiler:
    """
    Analyzes a DataFrame and returns a DataProfile.

    Usage
    ─────
        profiler = DataProfiler()
        profile  = profiler.profile(df, target_col="churn")
    """

    # Thresholds
    HIGH_CARDINALITY_RATIO  = 0.95   # unique/total > this → id-like
    TEXT_MIN_AVG_LEN        = 20     # avg string length → text column
    HIGH_CORR_THRESHOLD     = 0.85
    IMBALANCE_THRESHOLD     = 0.15   # minority class < 15% → imbalanced
    OUTLIER_IQR_FACTOR      = 3.0

    def profile(
        self,
        df: pd.DataFrame,
        target_col: str | None = None,
    ) -> DataProfile:
        """
        Main entry point. Returns a complete DataProfile.

        Parameters
        ----------
        df         : The DataFrame to profile.
        target_col : Optional column name to treat as the prediction target.
                     If None, the profiler attempts to auto-detect it.
        """
        df = df.copy()

        # ── basic shape ───────────────────────────────────────────────
        row_count  = len(df)
        col_count  = len(df.columns)
        memory_mb  = round(df.memory_usage(deep=True).sum() / 1024 / 1024, 3)
        dup_rows   = int(df.duplicated().sum())
        dup_pct    = round(dup_rows / row_count * 100, 2) if row_count > 0 else 0.0

        profile = DataProfile(
            row_count=row_count,
            col_count=col_count,
            memory_mb=memory_mb,
            duplicate_rows=dup_rows,
            duplicate_pct=dup_pct,
        )

        # ── per-column profiles ────────────────────────────────────────
        for col in df.columns:
            cp = self._profile_column(df, col, row_count)
            profile.columns.append(cp)

            if cp.kind == "numeric":
                profile.numeric_cols.append(col)
            elif cp.kind == "categorical":
                profile.categorical_cols.append(col)
            elif cp.kind == "datetime":
                profile.datetime_cols.append(col)
            elif cp.kind == "text":
                profile.text_cols.append(col)
            elif cp.kind == "boolean":
                profile.boolean_cols.append(col)
            elif cp.kind == "id":
                profile.id_cols.append(col)

        # ── time series detection ──────────────────────────────────────
        if profile.datetime_cols:
            profile.has_time_series = True
            profile.time_col = profile.datetime_cols[0]

        # ── target detection ───────────────────────────────────────────
        if target_col and target_col in df.columns:
            profile.target_col = target_col
        else:
            profile.target_col = self._auto_detect_target(df, profile)

        if profile.target_col:
            self._profile_target(df, profile)

        # ── correlations ───────────────────────────────────────────────
        if len(profile.numeric_cols) >= 2:
            profile.high_correlations = self._find_correlations(df, profile.numeric_cols)

        # ── overall null rate ──────────────────────────────────────────
        total_cells = row_count * col_count
        if total_cells > 0:
            total_nulls = df.isna().sum().sum()
            profile.overall_null_pct = round(total_nulls / total_cells * 100, 2)

        # ── quality score ──────────────────────────────────────────────
        self._compute_quality(profile)

        return profile

    # ── column profiling ──────────────────────────────────────────────────────

    def _profile_column(self, df: pd.DataFrame, col: str, row_count: int) -> ColumnProfile:
        series = df[col]
        null_count  = int(series.isna().sum())
        null_pct    = round(null_count / row_count * 100, 2) if row_count > 0 else 0.0
        unique_count = int(series.nunique())
        unique_pct   = round(unique_count / row_count * 100, 2) if row_count > 0 else 0.0
        is_constant  = unique_count <= 1

        dtype_str = str(series.dtype)

        # ── datetime ──────────────────────────────────────────────────
        if pd.api.types.is_datetime64_any_dtype(series):
            return self._profile_datetime(col, series, dtype_str, null_count, null_pct,
                                          unique_count, unique_pct, is_constant)

        # ── boolean ───────────────────────────────────────────────────
        if pd.api.types.is_bool_dtype(series):
            return ColumnProfile(
                name=col, dtype=dtype_str, kind="boolean",
                null_count=null_count, null_pct=null_pct,
                unique_count=unique_count, unique_pct=unique_pct,
                is_constant=is_constant,
                top_values=series.value_counts().head(2).items().__class__(
                    series.value_counts().head(2).items()
                ),
            )

        # ── numeric ───────────────────────────────────────────────────
        if pd.api.types.is_numeric_dtype(series):
            return self._profile_numeric(col, series, dtype_str, null_count, null_pct,
                                         unique_count, unique_pct, is_constant, row_count)

        # ── object / string ───────────────────────────────────────────
        return self._profile_categorical(col, series, dtype_str, null_count, null_pct,
                                         unique_count, unique_pct, is_constant, row_count)

    def _profile_numeric(self, col, series, dtype_str, null_count, null_pct,
                         unique_count, unique_pct, is_constant, row_count) -> ColumnProfile:
        clean = series.dropna()
        is_id = (unique_pct > self.HIGH_CARDINALITY_RATIO * 100 and
                 pd.api.types.is_integer_dtype(series))

        has_outliers = False
        if len(clean) > 4:
            q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outlier_mask = (clean < q1 - self.OUTLIER_IQR_FACTOR * iqr) | \
                               (clean > q3 + self.OUTLIER_IQR_FACTOR * iqr)
                has_outliers = outlier_mask.sum() > 0

        zeros_pct = round((clean == 0).sum() / len(clean) * 100, 2) if len(clean) > 0 else None

        return ColumnProfile(
            name=col, dtype=dtype_str,
            kind="id" if is_id else "numeric",
            null_count=null_count, null_pct=null_pct,
            unique_count=unique_count, unique_pct=unique_pct,
            is_constant=is_constant, is_id_like=is_id,
            has_outliers=has_outliers,
            mean=round(float(clean.mean()), 4) if len(clean) > 0 else None,
            std=round(float(clean.std()), 4) if len(clean) > 1 else None,
            min=round(float(clean.min()), 4) if len(clean) > 0 else None,
            max=round(float(clean.max()), 4) if len(clean) > 0 else None,
            median=round(float(clean.median()), 4) if len(clean) > 0 else None,
            skewness=round(float(clean.skew()), 4) if len(clean) > 2 else None,
            kurtosis=round(float(clean.kurtosis()), 4) if len(clean) > 3 else None,
            zeros_pct=zeros_pct,
        )

    def _profile_categorical(self, col, series, dtype_str, null_count, null_pct,
                              unique_count, unique_pct, is_constant, row_count) -> ColumnProfile:
        clean = series.dropna().astype(str)

        # Detect text vs categorical
        avg_len = clean.str.len().mean() if len(clean) > 0 else 0
        is_text = avg_len >= self.TEXT_MIN_AVG_LEN and unique_pct > 50

        # ID-like: nearly all unique
        is_id = unique_pct > self.HIGH_CARDINALITY_RATIO * 100

        if is_id:
            kind = "id"
        elif is_text:
            kind = "text"
        else:
            kind = "categorical"

        top_values = [(str(k), int(v))
                      for k, v in series.value_counts().head(10).items()]

        return ColumnProfile(
            name=col, dtype=dtype_str, kind=kind,
            null_count=null_count, null_pct=null_pct,
            unique_count=unique_count, unique_pct=unique_pct,
            is_constant=is_constant, is_id_like=is_id,
            top_values=top_values,
        )

    def _profile_datetime(self, col, series, dtype_str, null_count, null_pct,
                          unique_count, unique_pct, is_constant) -> ColumnProfile:
        clean = series.dropna()
        date_min = str(clean.min())[:10] if len(clean) > 0 else None
        date_max = str(clean.max())[:10] if len(clean) > 0 else None
        date_range = int((clean.max() - clean.min()).days) if len(clean) > 1 else None

        return ColumnProfile(
            name=col, dtype=dtype_str, kind="datetime",
            null_count=null_count, null_pct=null_pct,
            unique_count=unique_count, unique_pct=unique_pct,
            is_constant=is_constant,
            date_min=date_min, date_max=date_max,
            date_range_days=date_range,
        )

    # ── target detection ──────────────────────────────────────────────────────

    def _auto_detect_target(self, df: pd.DataFrame, profile: DataProfile) -> str | None:
        """
        Heuristic: look for columns named like common target variables.
        Falls back to the last non-ID column.
        """
        target_hints = [
            "target", "label", "y", "output", "result", "class",
            "churn", "fraud", "default", "survived", "outcome",
            "price", "sales", "revenue", "score", "rating", "value",
            "status", "category", "type", "is_", "has_",
        ]

        for col in df.columns:
            col_lower = col.lower()
            if any(hint in col_lower for hint in target_hints):
                return col

        # Last non-ID column as fallback
        non_id = [c for c in df.columns if c not in profile.id_cols]
        return non_id[-1] if non_id else None

    def _profile_target(self, df: pd.DataFrame, profile: DataProfile):
        col = profile.target_col
        series = df[col].dropna()
        unique = series.nunique()

        is_numeric = pd.api.types.is_numeric_dtype(series)

        if is_numeric:
            if unique == 2:
                profile.target_kind = "binary_classification"
            elif unique <= 20:
                profile.target_kind = "multiclass"
            else:
                profile.target_kind = "regression"
        elif col in profile.categorical_cols or col in profile.boolean_cols:
            if unique == 2:
                profile.target_kind = "binary_classification"
            else:
                profile.target_kind = "multiclass"
        else:
            profile.target_kind = "unknown"

        profile.target_classes = unique

        # Class balance
        if profile.target_kind in ("binary_classification", "multiclass"):
            vc = series.value_counts(normalize=True)
            profile.class_balance = {str(k): round(float(v) * 100, 1)
                                      for k, v in vc.items()}
            min_class_pct = vc.min()
            profile.is_imbalanced = min_class_pct < self.IMBALANCE_THRESHOLD

    # ── correlations ──────────────────────────────────────────────────────────

    def _find_correlations(self, df: pd.DataFrame, numeric_cols: list[str]) -> list[dict]:
        high = []
        try:
            corr = df[numeric_cols].corr().abs()
            for i, col_a in enumerate(numeric_cols):
                for col_b in numeric_cols[i + 1:]:
                    r = corr.loc[col_a, col_b]
                    if pd.notna(r) and r >= self.HIGH_CORR_THRESHOLD:
                        high.append({
                            "col_a": col_a,
                            "col_b": col_b,
                            "r": round(float(r), 3),
                        })
        except Exception:
            pass
        return sorted(high, key=lambda x: x["r"], reverse=True)

    # ── quality score ─────────────────────────────────────────────────────────

    def _compute_quality(self, profile: DataProfile):
        score = 100
        issues: list[str] = []

        # Null rate
        if profile.overall_null_pct > 30:
            score -= 25
            issues.append(f"High missing data: {profile.overall_null_pct:.1f}% of all values are null.")
        elif profile.overall_null_pct > 10:
            score -= 10
            issues.append(f"Moderate missing data: {profile.overall_null_pct:.1f}% null values.")

        # Duplicates
        if profile.duplicate_pct > 10:
            score -= 15
            issues.append(f"{profile.duplicate_pct:.1f}% duplicate rows detected.")
        elif profile.duplicate_pct > 2:
            score -= 5
            issues.append(f"{profile.duplicate_pct:.1f}% duplicate rows detected.")

        # Constant columns
        constant = [c.name for c in profile.columns if c.is_constant]
        if constant:
            score -= 5 * len(constant)
            issues.append(f"Constant columns (zero variance): {', '.join(constant)}.")

        # Class imbalance
        if profile.is_imbalanced:
            score -= 10
            issues.append("Target variable is imbalanced. Consider oversampling or class weights.")

        # High correlations (multicollinearity)
        if len(profile.high_correlations) > 3:
            score -= 5
            issues.append(f"{len(profile.high_correlations)} highly correlated feature pairs (r > 0.85).")

        # Outliers
        outlier_cols = [c.name for c in profile.columns if c.has_outliers]
        if outlier_cols:
            issues.append(f"Outliers detected in: {', '.join(outlier_cols[:5])}.")

        # Very small dataset
        if profile.row_count < 100:
            score -= 10
            issues.append("Very small dataset (<100 rows). ML results may not generalise well.")

        profile.quality_score = max(0, score)
        profile.quality_issues = issues