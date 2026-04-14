"""
profiler/ml_selector.py
────────────────────────
Reads a DataProfile and recommends the best ML technique(s).

Decision logic
──────────────
  1. Time series present          → ARIMA / Prophet / LSTM
  2. Text columns dominate        → NLP pipeline
  3. No target column             → Clustering / Anomaly detection
  4. Target is regression         → Linear → Tree → Ensemble → Neural
  5. Target is binary class       → Logistic → Tree → Ensemble
  6. Target is multiclass         → Tree → Ensemble → Neural
  7. Very small data (<500 rows)  → Simple models (avoid deep learning)
  8. High dimensionality          → PCA first, then model
"""

from __future__ import annotations
from dataclasses import dataclass, field
from .data_profiler import DataProfile


@dataclass
class MLRecommendation:
    primary:        str            # Best technique name
    primary_lib:    str            # Python library/class to use
    alternatives:   list[str]      = field(default_factory=list)
    reasoning:      str            = ""
    preprocessing:  list[str]      = field(default_factory=list)
    warnings:       list[str]      = field(default_factory=list)
    task_type:      str            = ""   # "classification" | "regression" |
                                          # "clustering" | "timeseries" | "nlp" | "anomaly"
    metrics:        list[str]      = field(default_factory=list)  # suggested eval metrics


class MLSelector:
    """
    Selects the best ML technique for a given DataProfile.

    Usage
    ─────
        selector = MLSelector()
        rec = selector.select(profile)
        print(rec.primary, rec.reasoning)
    """

    def select(self, profile: DataProfile, user_specified: str | None = None) -> MLRecommendation:
        """
        Parameters
        ----------
        profile        : DataProfile from DataProfiler.
        user_specified : If the user named a technique, validate and wrap it.
                         If None, auto-select.
        """
        if user_specified:
            return self._wrap_user_specified(user_specified, profile)
        return self._auto_select(profile)

    # ── auto-selection logic ──────────────────────────────────────────────────

    def _auto_select(self, p: DataProfile) -> MLRecommendation:
        preprocessing = self._build_preprocessing(p)

        # ── Rule 1: Time series ───────────────────────────────────────
        if p.has_time_series and p.target_col:
            return self._recommend_timeseries(p, preprocessing)

        # ── Rule 2: Mostly text columns ───────────────────────────────
        if len(p.text_cols) > 0 and len(p.text_cols) >= len(p.numeric_cols):
            return self._recommend_nlp(p, preprocessing)

        # ── Rule 3: No target → unsupervised ─────────────────────────
        if not p.target_col or p.target_kind == "unknown":
            return self._recommend_unsupervised(p, preprocessing)

        # ── Rule 4–6: Supervised ──────────────────────────────────────
        if p.target_kind == "regression":
            return self._recommend_regression(p, preprocessing)
        elif p.target_kind == "binary_classification":
            return self._recommend_binary_classification(p, preprocessing)
        elif p.target_kind == "multiclass":
            return self._recommend_multiclass(p, preprocessing)

        return self._recommend_fallback(p, preprocessing)

    # ── task-specific recommenders ────────────────────────────────────────────

    def _recommend_regression(self, p: DataProfile, preprocessing: list[str]) -> MLRecommendation:
        warnings = []
        n = p.row_count
        n_features = len(p.numeric_cols) + len(p.categorical_cols)

        if n < 500:
            primary      = "Linear Regression (Ridge)"
            primary_lib  = "sklearn.linear_model.Ridge"
            alternatives = ["Decision Tree Regressor", "Random Forest Regressor"]
            reasoning    = (
                f"Small dataset ({n:,} rows). Ridge Regression is robust with limited data, "
                "prevents overfitting via L2 regularisation, and is fully interpretable."
            )
        elif n_features > 50:
            primary      = "Random Forest Regressor"
            primary_lib  = "sklearn.ensemble.RandomForestRegressor"
            alternatives = ["XGBoost Regressor", "Ridge Regression", "SVR"]
            reasoning    = (
                f"High-dimensional data ({n_features} features). Random Forest handles "
                "many features well, is robust to outliers, and provides built-in feature importance."
            )
            if p.high_correlations:
                preprocessing.insert(0, "PCA or feature selection (high multicollinearity detected)")
        elif n > 10_000:
            primary      = "XGBoost Regressor"
            primary_lib  = "xgboost.XGBRegressor"
            alternatives = ["LightGBM Regressor", "Random Forest Regressor", "Neural Network"]
            reasoning    = (
                f"Large dataset ({n:,} rows). XGBoost consistently achieves top performance "
                "on tabular data, handles missing values natively, and trains efficiently."
            )
        else:
            primary      = "Random Forest Regressor"
            primary_lib  = "sklearn.ensemble.RandomForestRegressor"
            alternatives = ["XGBoost Regressor", "Ridge Regression", "Gradient Boosting"]
            reasoning    = (
                f"Medium dataset ({n:,} rows, {n_features} features). Random Forest gives "
                "strong out-of-the-box performance with minimal tuning required."
            )

        if p.is_imbalanced:
            warnings.append("Target distribution is skewed — consider log-transforming the target.")

        return MLRecommendation(
            primary=primary, primary_lib=primary_lib,
            alternatives=alternatives, reasoning=reasoning,
            preprocessing=preprocessing, warnings=warnings,
            task_type="regression",
            metrics=["RMSE", "MAE", "R²", "MAPE"],
        )

    def _recommend_binary_classification(self, p: DataProfile, preprocessing: list[str]) -> MLRecommendation:
        warnings = []
        n = p.row_count

        if p.is_imbalanced:
            warnings.append(
                "Class imbalance detected. Use class_weight='balanced' or SMOTE oversampling."
            )

        if n < 500:
            primary      = "Logistic Regression"
            primary_lib  = "sklearn.linear_model.LogisticRegression"
            alternatives = ["Decision Tree", "SVM", "Random Forest"]
            reasoning    = (
                f"Small dataset ({n:,} rows). Logistic Regression is interpretable, "
                "fast, and works well with limited data. Outputs calibrated probabilities."
            )
        elif n > 10_000:
            primary      = "XGBoost Classifier"
            primary_lib  = "xgboost.XGBClassifier"
            alternatives = ["LightGBM", "Random Forest", "Logistic Regression"]
            reasoning    = (
                f"Large dataset ({n:,} rows). XGBoost is the industry standard for "
                "binary classification on tabular data — high accuracy with fast training."
            )
        else:
            primary      = "Random Forest Classifier"
            primary_lib  = "sklearn.ensemble.RandomForestClassifier"
            alternatives = ["XGBoost Classifier", "Logistic Regression", "SVM"]
            reasoning    = (
                f"Medium dataset ({n:,} rows). Random Forest is robust, handles mixed "
                "feature types, requires minimal preprocessing, and is hard to overfit."
            )

        return MLRecommendation(
            primary=primary, primary_lib=primary_lib,
            alternatives=alternatives, reasoning=reasoning,
            preprocessing=preprocessing, warnings=warnings,
            task_type="classification",
            metrics=["Accuracy", "F1 Score", "AUC-ROC", "Precision", "Recall"],
        )

    def _recommend_multiclass(self, p: DataProfile, preprocessing: list[str]) -> MLRecommendation:
        warnings = []
        n = p.row_count
        classes = p.target_classes or 3

        if p.is_imbalanced:
            warnings.append(
                f"Class imbalance detected across {classes} classes. "
                "Use class_weight='balanced' or stratified sampling."
            )

        if classes > 20:
            primary      = "Random Forest Classifier"
            primary_lib  = "sklearn.ensemble.RandomForestClassifier"
            alternatives = ["XGBoost Classifier", "Neural Network (MLP)"]
            reasoning    = (
                f"Many classes ({classes}). Random Forest handles high class counts "
                "natively using one-vs-rest internally."
            )
        elif n > 5_000:
            primary      = "XGBoost Classifier"
            primary_lib  = "xgboost.XGBClassifier"
            alternatives = ["LightGBM", "Random Forest", "Neural Network (MLP)"]
            reasoning    = (
                f"{classes}-class classification with {n:,} rows. XGBoost with "
                "multi:softprob objective gives calibrated per-class probabilities."
            )
        else:
            primary      = "Random Forest Classifier"
            primary_lib  = "sklearn.ensemble.RandomForestClassifier"
            alternatives = ["Logistic Regression (OvR)", "SVM", "XGBoost"]
            reasoning    = (
                f"{classes}-class problem with {n:,} rows. Random Forest handles "
                "multiclass natively with no additional configuration."
            )

        return MLRecommendation(
            primary=primary, primary_lib=primary_lib,
            alternatives=alternatives, reasoning=reasoning,
            preprocessing=preprocessing, warnings=warnings,
            task_type="classification",
            metrics=["Accuracy", "Macro F1", "Weighted F1", "Confusion Matrix"],
        )

    def _recommend_timeseries(self, p: DataProfile, preprocessing: list[str]) -> MLRecommendation:
        days = None
        for c in p.columns:
            if c.name == p.time_col and c.date_range_days:
                days = c.date_range_days
                break

        if days and days < 60:
            primary      = "Exponential Smoothing (Holt-Winters)"
            primary_lib  = "statsmodels.tsa.holtwinters.ExponentialSmoothing"
            alternatives = ["ARIMA", "Prophet"]
            reasoning    = (
                f"Short time range ({days} days). Exponential Smoothing works well "
                "with limited history and captures trend + seasonality simply."
            )
        elif p.row_count > 1000:
            primary      = "Prophet"
            primary_lib  = "prophet.Prophet"
            alternatives = ["ARIMA", "XGBoost with lag features", "LSTM"]
            reasoning    = (
                f"Sufficient history ({p.row_count:,} observations). Prophet handles "
                "seasonality, holidays, and missing values automatically with minimal tuning."
            )
        else:
            primary      = "ARIMA"
            primary_lib  = "statsmodels.tsa.arima.model.ARIMA"
            alternatives = ["Prophet", "Exponential Smoothing", "SARIMA"]
            reasoning    = (
                "Classic ARIMA is well-suited for this series length. "
                "Use auto_arima (pmdarima) to select p, d, q parameters automatically."
            )

        return MLRecommendation(
            primary=primary, primary_lib=primary_lib,
            alternatives=alternatives,
            reasoning=reasoning,
            preprocessing=["Sort by time column", "Check for gaps in time series",
                           "Handle missing timestamps"] + preprocessing,
            task_type="timeseries",
            metrics=["MAE", "RMSE", "MAPE", "SMAPE"],
        )

    def _recommend_nlp(self, p: DataProfile, preprocessing: list[str]) -> MLRecommendation:
        has_target = bool(p.target_col and p.target_kind != "unknown")

        if has_target and p.target_kind in ("binary_classification", "multiclass"):
            primary      = "TF-IDF + Logistic Regression"
            primary_lib  = "sklearn.feature_extraction.text.TfidfVectorizer + LogisticRegression"
            alternatives = ["BERT (sentence-transformers)", "Naive Bayes", "SVM with TF-IDF"]
            reasoning    = (
                "Text classification task. TF-IDF + Logistic Regression is fast, "
                "interpretable, and strong baseline. Upgrade to sentence-transformers for higher accuracy."
            )
            task_type = "classification"
            metrics   = ["Accuracy", "F1 Score", "AUC-ROC"]
        else:
            primary      = "Topic Modelling (LDA)"
            primary_lib  = "sklearn.decomposition.LatentDirichletAllocation"
            alternatives = ["K-Means on TF-IDF", "BERTopic", "Sentence embeddings + UMAP"]
            reasoning    = (
                "No labelled target — discovering topics in text. "
                "LDA is the standard baseline; BERTopic gives richer results with embeddings."
            )
            task_type = "clustering"
            metrics   = ["Coherence Score", "Perplexity"]

        return MLRecommendation(
            primary=primary, primary_lib=primary_lib,
            alternatives=alternatives, reasoning=reasoning,
            preprocessing=["Lowercase text", "Remove punctuation/stopwords",
                           "Tokenise", "TF-IDF or embeddings"] + preprocessing,
            task_type=task_type, metrics=metrics,
        )

    def _recommend_unsupervised(self, p: DataProfile, preprocessing: list[str]) -> MLRecommendation:
        n = p.row_count
        n_features = len(p.numeric_cols)

        if n_features > 20:
            primary      = "PCA + K-Means Clustering"
            primary_lib  = "sklearn.decomposition.PCA + sklearn.cluster.KMeans"
            alternatives = ["UMAP + HDBSCAN", "Gaussian Mixture Models", "Hierarchical Clustering"]
            reasoning    = (
                f"High-dimensional data ({n_features} numeric features) with no target. "
                "PCA first reduces noise, then K-Means finds natural groupings. "
                "Use the elbow method to choose number of clusters."
            )
        elif n > 10_000:
            primary      = "DBSCAN"
            primary_lib  = "sklearn.cluster.DBSCAN"
            alternatives = ["K-Means", "HDBSCAN", "MiniBatch K-Means"]
            reasoning    = (
                f"Large dataset ({n:,} rows) with no target. DBSCAN finds clusters of "
                "arbitrary shape and automatically identifies outliers — no need to specify k."
            )
        else:
            primary      = "K-Means Clustering"
            primary_lib  = "sklearn.cluster.KMeans"
            alternatives = ["DBSCAN", "Hierarchical Clustering", "Gaussian Mixture"]
            reasoning    = (
                f"No target variable detected. K-Means will find natural groupings "
                "in your {n:,} rows. Use silhouette score to find optimal k (try k=2–10)."
            )

        return MLRecommendation(
            primary=primary, primary_lib=primary_lib,
            alternatives=alternatives, reasoning=reasoning,
            preprocessing=preprocessing,
            task_type="clustering",
            metrics=["Silhouette Score", "Davies-Bouldin Index", "Inertia (elbow plot)"],
        )

    def _recommend_fallback(self, p: DataProfile, preprocessing: list[str]) -> MLRecommendation:
        return MLRecommendation(
            primary="Random Forest Classifier",
            primary_lib="sklearn.ensemble.RandomForestClassifier",
            alternatives=["XGBoost", "Logistic Regression", "SVM"],
            reasoning="General-purpose recommendation. Random Forest is a robust default for most tabular tasks.",
            preprocessing=preprocessing,
            task_type="classification",
            metrics=["Accuracy", "F1 Score"],
        )

    # ── user-specified validation ─────────────────────────────────────────────

    def _wrap_user_specified(self, technique: str, p: DataProfile) -> MLRecommendation:
        """Wrap a user-specified technique with appropriate warnings."""
        warnings = []
        tech_lower = technique.lower()

        # Compatibility checks
        if any(t in tech_lower for t in ["arima", "prophet", "lstm"]) and not p.has_time_series:
            warnings.append(
                f"'{technique}' is a time series model but no datetime column was detected. "
                "Ensure your data has a proper time index."
            )

        if any(t in tech_lower for t in ["kmeans", "dbscan", "clustering"]) and p.target_col:
            warnings.append(
                f"'{technique}' is unsupervised but a target column '{p.target_col}' was detected. "
                "The target will be ignored during clustering."
            )

        if any(t in tech_lower for t in ["bert", "tfidf", "nlp"]) and not p.text_cols:
            warnings.append(
                f"'{technique}' is an NLP model but no text columns were detected."
            )

        preprocessing = self._build_preprocessing(p)

        return MLRecommendation(
            primary=technique,
            primary_lib="user-specified",
            alternatives=[],
            reasoning=f"Using '{technique}' as specified by the user.",
            preprocessing=preprocessing,
            warnings=warnings,
            task_type=p.target_kind or "unknown",
            metrics=self._default_metrics(p),
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    def _build_preprocessing(self, p: DataProfile) -> list[str]:
        steps = []
        if p.overall_null_pct > 0:
            steps.append("Impute missing values (median for numeric, mode for categorical)")
        if p.categorical_cols:
            steps.append("Encode categorical columns (Label Encoding or One-Hot Encoding)")
        if p.duplicate_rows > 0:
            steps.append(f"Remove {p.duplicate_rows:,} duplicate rows")
        if any(c.has_outliers for c in p.columns):
            steps.append("Handle outliers (clip, log-transform, or IQR filtering)")
        if p.numeric_cols:
            steps.append("Scale numeric features (StandardScaler or MinMaxScaler)")
        if p.id_cols:
            steps.append(f"Drop ID-like columns: {', '.join(p.id_cols)}")
        return steps

    def _default_metrics(self, p: DataProfile) -> list[str]:
        if p.target_kind == "regression":
            return ["RMSE", "MAE", "R²"]
        elif p.target_kind in ("binary_classification", "multiclass"):
            return ["Accuracy", "F1 Score", "AUC-ROC"]
        return ["Silhouette Score"]