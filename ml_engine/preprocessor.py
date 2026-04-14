"""
ml_engine/preprocessor.py
──────────────────────────
Transforms a raw DataFrame into train/test splits ready for ML.

Steps applied automatically
────────────────────────────
  1. Drop ID-like, constant, text, and datetime columns
  2. Separate features (X) and target (y)
  3. Encode categorical columns (ordinal)
  4. Impute missing values (median strategy)
  5. Scale numeric features (StandardScaler)
  6. Train/test split (stratified for classification)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

from profiler.data_profiler import DataProfile


@dataclass
class PreprocessResult:
    X_train:       np.ndarray
    X_test:        np.ndarray
    y_train:       np.ndarray
    y_test:        np.ndarray
    feature_names: list[str]
    target_name:   str
    task_type:     str
    label_encoder: Optional[LabelEncoder]   = None
    scaler:        Optional[StandardScaler] = None
    dropped_cols:  list[str] = field(default_factory=list)
    encoded_cols:  list[str] = field(default_factory=list)
    imputed_cols:  list[str] = field(default_factory=list)
    n_classes:     int       = 0
    class_names:   list[str] = field(default_factory=list)
    warnings:      list[str] = field(default_factory=list)


class Preprocessor:

    def transform(
        self,
        df: pd.DataFrame,
        profile: DataProfile,
        task_type: str,
        test_size: float = 0.2,
        random_state: int = 42,
        scale_features: bool = True,
    ) -> PreprocessResult:

        df = df.copy()
        warnings: list[str] = []

        # ── 1. Drop useless columns ───────────────────────────────────
        drop_cols = set()
        drop_cols.update(profile.id_cols)
        drop_cols.update(c.name for c in profile.columns if c.is_constant)
        drop_cols.update(profile.text_cols)
        drop_cols.update(profile.datetime_cols)

        existing_drops = [c for c in drop_cols if c in df.columns]
        if existing_drops:
            df = df.drop(columns=existing_drops)
            warnings.append(f"Dropped columns: {', '.join(existing_drops)}")

        # ── 2. Separate X and y ───────────────────────────────────────
        target = profile.target_col
        if task_type == "clustering" or not target or target not in df.columns:
            X_df = df.select_dtypes(include=["number", "bool"])
            y_raw = None
            target_name = "none"
        else:
            X_df = df.drop(columns=[target])
            y_raw = df[target].copy()
            target_name = target

        # ── 3. Encode categoricals ────────────────────────────────────
        cat_cols = [c for c in X_df.columns
                    if X_df[c].dtype == "object"
                    or str(X_df[c].dtype) == "category"
                    or str(X_df[c].dtype) == "bool"]
        if cat_cols:
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            X_df = X_df.copy()
            try:
                X_df[cat_cols] = enc.fit_transform(X_df[cat_cols].astype(str))
            except Exception:
                # Fallback: encode each column individually
                from sklearn.preprocessing import LabelEncoder as LE
                for c in cat_cols:
                    le = LE()
                    X_df[c] = le.fit_transform(X_df[c].astype(str))
            warnings.append(f"Encoded categorical columns: {', '.join(cat_cols)}")

        # Force all remaining non-numeric columns to numeric
        for c in X_df.columns:
            if X_df[c].dtype == "object":
                from sklearn.preprocessing import LabelEncoder as LE
                le = LE()
                X_df[c] = le.fit_transform(X_df[c].astype(str))
                if c not in cat_cols:
                    cat_cols.append(c)
                    warnings.append(f"Force-encoded unexpected string column: '{c}'")


        # ── 4. Impute missing values ──────────────────────────────────
        null_cols = [c for c in X_df.columns if X_df[c].isna().any()]
        if null_cols:
            imp = SimpleImputer(strategy="median")
            X_df = X_df.copy()
            X_df[null_cols] = imp.fit_transform(X_df[null_cols])
            warnings.append(f"Imputed nulls in: {', '.join(null_cols[:5])}"
                            + (f" +{len(null_cols)-5} more" if len(null_cols) > 5 else ""))

        feature_names = list(X_df.columns)
        # Final safety: convert any remaining non-numeric to numeric
        for c in X_df.columns:
            if not pd.api.types.is_numeric_dtype(X_df[c]):
                from sklearn.preprocessing import LabelEncoder as _LE
                _le = _LE()
                X_df[c] = _le.fit_transform(X_df[c].fillna("missing").astype(str))
        X = X_df.values.astype(float)

        # ── 5. Encode target ──────────────────────────────────────────
        label_encoder = None
        class_names: list[str] = []
        n_classes = 0

        if y_raw is not None:
            if task_type == "classification":
                # Drop rows where target is null
                mask = y_raw.notna()
                if not mask.all():
                    X = X[mask.values]
                    y_raw = y_raw[mask]
                    warnings.append(f"Dropped {(~mask).sum()} rows with null target.")
                le = LabelEncoder()
                y = le.fit_transform(y_raw.astype(str))
                label_encoder = le
                class_names = [str(c) for c in le.classes_]
                n_classes = len(class_names)
            else:
                y = pd.to_numeric(y_raw, errors="coerce").values
                null_mask = ~np.isnan(y)
                if not null_mask.all():
                    X = X[null_mask]
                    y = y[null_mask]
                    warnings.append(f"Dropped {(~null_mask).sum()} rows with null target.")
        else:
            y = np.zeros(len(X))

        # ── 6. Scale features ─────────────────────────────────────────
        scaler = None
        if scale_features and len(X) > 0:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)

        # ── 7. Train/test split ───────────────────────────────────────
        if task_type == "clustering":
            X_train = X_test = X
            y_train = y_test = y
        else:
            stratify = None
            if task_type == "classification" and n_classes >= 2:
                # Only stratify if every class has at least 2 samples
                counts = np.bincount(y.astype(int))
                if counts.min() >= 2:
                    stratify = y

            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size,
                    random_state=random_state, stratify=stratify
                )
            except ValueError:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )

        if len(X_train) < 5:
            warnings.append("Very few training samples. Results may not be reliable.")

        return PreprocessResult(
            X_train=X_train, X_test=X_test,
            y_train=y_train, y_test=y_test,
            feature_names=feature_names,
            target_name=target_name,
            task_type=task_type,
            label_encoder=label_encoder,
            scaler=scaler,
            dropped_cols=existing_drops,
            encoded_cols=cat_cols,
            imputed_cols=null_cols,
            n_classes=n_classes,
            class_names=class_names,
            warnings=warnings,
        )