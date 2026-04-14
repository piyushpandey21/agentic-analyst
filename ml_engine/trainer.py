"""
ml_engine/trainer.py
─────────────────────
Trains the selected ML model and returns a full TrainingResult.

Supported models
─────────────────
Classification : Logistic Regression, Decision Tree, Random Forest,
                 Gradient Boosting, SVM, KNN, Naive Bayes, XGBoost*
Regression     : Linear, Ridge, Lasso, Decision Tree, Random Forest,
                 Gradient Boosting, SVR, KNN, XGBoost*
Clustering     : K-Means, DBSCAN, Agglomerative

* XGBoost used if installed, falls back to Gradient Boosting otherwise.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import time
import warnings as _warnings
import numpy as np
import pandas as pd

from sklearn.linear_model  import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.tree          import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble      import (RandomForestClassifier, RandomForestRegressor,
                                   GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.svm           import SVC, SVR
from sklearn.neighbors     import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes   import GaussianNB
from sklearn.cluster       import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, davies_bouldin_score,
)

from .preprocessor import PreprocessResult


@dataclass
class TrainingResult:
    success:          bool
    technique:        str
    task_type:        str
    model:            Any                   = None
    train_time_sec:   float                 = 0.0

    # Predictions
    y_pred:           Optional[np.ndarray]  = None
    y_pred_proba:     Optional[np.ndarray]  = None

    # Classification
    accuracy:         Optional[float]       = None
    f1:               Optional[float]       = None
    precision:        Optional[float]       = None
    recall:           Optional[float]       = None
    auc_roc:          Optional[float]       = None
    confusion_mat:    Optional[np.ndarray]  = None
    class_report:     Optional[str]         = None
    cv_mean:          Optional[float]       = None
    cv_std:           Optional[float]       = None

    # Regression
    rmse:             Optional[float]       = None
    mae:              Optional[float]       = None
    r2:               Optional[float]       = None
    mape:             Optional[float]       = None

    # Clustering
    silhouette:       Optional[float]       = None
    davies_bouldin:   Optional[float]       = None
    n_clusters_found: Optional[int]         = None
    cluster_labels:   Optional[np.ndarray]  = None

    # Feature importance
    feature_importance: Optional[pd.DataFrame] = None

    error:            Optional[str]         = None
    warnings:         list[str]             = field(default_factory=list)


class Trainer:

    # ── model maps ────────────────────────────────────────────────────────────

    def _make_classifier(self, tech: str):
        t = tech.lower()
        if "logistic"        in t: return LogisticRegression(max_iter=1000, random_state=42)
        if "naive bayes"     in t: return GaussianNB()
        if "knn"             in t or "k-nearest" in t: return KNeighborsClassifier()
        if "svm"             in t or "svc"        in t: return SVC(probability=True, random_state=42)
        if "gradient"        in t: return GradientBoostingClassifier(random_state=42)
        if "decision tree"   in t: return DecisionTreeClassifier(random_state=42)
        if "xgboost"         in t or "xgb"        in t: return self._try_xgb_clf()
        if "lightgbm"        in t or "lgbm"       in t: return self._try_lgbm_clf()
        if "random forest"   in t: return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        # default
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    def _make_regressor(self, tech: str):
        t = tech.lower()
        if "ridge"           in t: return Ridge()
        if "lasso"           in t: return Lasso()
        if "linear"          in t: return LinearRegression()
        if "knn"             in t: return KNeighborsRegressor()
        if "svr"             in t or "support vector reg" in t: return SVR()
        if "gradient"        in t: return GradientBoostingRegressor(random_state=42)
        if "decision tree"   in t: return DecisionTreeRegressor(random_state=42)
        if "xgboost"         in t or "xgb" in t: return self._try_xgb_reg()
        if "lightgbm"        in t or "lgbm" in t: return self._try_lgbm_reg()
        if "random forest"   in t: return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

    def _make_clusterer(self, tech: str, n_clusters: int):
        t = tech.lower()
        if "dbscan"           in t: return DBSCAN(eps=0.5, min_samples=5)
        if "agglomerative"    in t or "hierarchical" in t:
            return AgglomerativeClustering(n_clusters=n_clusters)
        return KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

    # ── main entry ────────────────────────────────────────────────────────────

    def train(
        self,
        technique: str,
        prep: PreprocessResult,
        n_clusters: int = 3,
        cv_folds: int = 5,
        run_cv: bool = True,
    ) -> TrainingResult:
        if prep.task_type == "clustering":
            return self._cluster(technique, prep, n_clusters)
        elif prep.task_type == "regression":
            return self._regress(technique, prep, cv_folds, run_cv)
        else:
            return self._classify(technique, prep, cv_folds, run_cv)

    # ── classification ────────────────────────────────────────────────────────

    def _classify(self, technique: str, prep: PreprocessResult,
                  cv_folds: int, run_cv: bool) -> TrainingResult:
        model = self._make_classifier(technique)
        warns = list(prep.warnings)

        try:
            t0 = time.time()
            model.fit(prep.X_train, prep.y_train)
            elapsed = round(time.time() - t0, 3)

            y_pred = model.predict(prep.X_test)
            y_proba = None
            if hasattr(model, "predict_proba"):
                try: y_proba = model.predict_proba(prep.X_test)
                except Exception: pass

            avg = "binary" if prep.n_classes == 2 else "weighted"
            acc  = round(float(accuracy_score(prep.y_test, y_pred)), 4)
            f1   = round(float(f1_score(prep.y_test, y_pred, average=avg, zero_division=0)), 4)
            prec = round(float(precision_score(prep.y_test, y_pred, average=avg, zero_division=0)), 4)
            rec  = round(float(recall_score(prep.y_test, y_pred, average=avg, zero_division=0)), 4)
            cm   = confusion_matrix(prep.y_test, y_pred)
            cr   = classification_report(
                prep.y_test, y_pred,
                target_names=prep.class_names if prep.class_names else None,
                zero_division=0
            )

            auc = None
            if y_proba is not None:
                try:
                    if prep.n_classes == 2:
                        auc = round(float(roc_auc_score(prep.y_test, y_proba[:, 1])), 4)
                    else:
                        auc = round(float(roc_auc_score(prep.y_test, y_proba, multi_class="ovr")), 4)
                except Exception: pass

            cv_mean = cv_std = None
            if run_cv:
                cv_mean, cv_std = self._cross_validate(
                    model, prep.X_train, prep.y_train, cv_folds, "f1_weighted")

            fi = self._feature_importance(model, prep.feature_names)

        except Exception as exc:
            return TrainingResult(success=False, technique=technique,
                                  task_type="classification", error=str(exc))

        return TrainingResult(
            success=True, technique=technique, task_type="classification",
            model=model, train_time_sec=elapsed,
            y_pred=y_pred, y_pred_proba=y_proba,
            accuracy=acc, f1=f1, precision=prec, recall=rec,
            auc_roc=auc, confusion_mat=cm, class_report=cr,
            cv_mean=cv_mean, cv_std=cv_std,
            feature_importance=fi, warnings=warns,
        )

    # ── regression ────────────────────────────────────────────────────────────

    def _regress(self, technique: str, prep: PreprocessResult,
                 cv_folds: int, run_cv: bool) -> TrainingResult:
        model = self._make_regressor(technique)
        warns = list(prep.warnings)

        try:
            t0 = time.time()
            model.fit(prep.X_train, prep.y_train)
            elapsed = round(time.time() - t0, 3)

            y_pred = model.predict(prep.X_test)
            y_true = prep.y_test

            rmse = round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4)
            mae  = round(float(mean_absolute_error(y_true, y_pred)), 4)
            r2   = round(float(r2_score(y_true, y_pred)), 4)

            mape = None
            nz = y_true != 0
            if nz.sum() > 0:
                mape = round(float(
                    np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100
                ), 2)

            cv_mean = cv_std = None
            if run_cv:
                cv_mean, cv_std = self._cross_validate(
                    model, prep.X_train, prep.y_train, cv_folds, "r2")

            fi = self._feature_importance(model, prep.feature_names)

        except Exception as exc:
            return TrainingResult(success=False, technique=technique,
                                  task_type="regression", error=str(exc))

        return TrainingResult(
            success=True, technique=technique, task_type="regression",
            model=model, train_time_sec=elapsed,
            y_pred=y_pred,
            rmse=rmse, mae=mae, r2=r2, mape=mape,
            cv_mean=cv_mean, cv_std=cv_std,
            feature_importance=fi, warnings=warns,
        )

    # ── clustering ────────────────────────────────────────────────────────────

    def _cluster(self, technique: str, prep: PreprocessResult,
                 n_clusters: int) -> TrainingResult:
        X = prep.X_train
        if "pca" in technique.lower() and X.shape[1] > 2:
            pca = PCA(n_components=min(10, X.shape[1]), random_state=42)
            X = pca.fit_transform(X)

        model = self._make_clusterer(technique, n_clusters)
        warns = list(prep.warnings)

        try:
            t0 = time.time()
            labels = model.fit_predict(X)
            elapsed = round(time.time() - t0, 3)

            valid = labels[labels >= 0]
            n_found = int(len(np.unique(valid)))

            sil = db = None
            if n_found >= 2 and len(X) > n_found:
                try:
                    mask = labels >= 0
                    sil = round(float(silhouette_score(X[mask], labels[mask])), 4)
                    db  = round(float(davies_bouldin_score(X[mask], labels[mask])), 4)
                except Exception: pass

        except Exception as exc:
            return TrainingResult(success=False, technique=technique,
                                  task_type="clustering", error=str(exc))

        return TrainingResult(
            success=True, technique=technique, task_type="clustering",
            model=model, train_time_sec=elapsed,
            cluster_labels=labels, n_clusters_found=n_found,
            silhouette=sil, davies_bouldin=db, warnings=warns,
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    def _cross_validate(self, model, X, y, folds, scoring):
        try:
            folds = min(folds, len(np.unique(y)) if scoring == "f1_weighted" else folds)
            folds = max(2, min(folds, len(X) // 2))
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                scores = cross_val_score(model, X, y, cv=folds, scoring=scoring)
            return round(float(scores.mean()), 4), round(float(scores.std()), 4)
        except Exception:
            return None, None

    def _feature_importance(self, model, feature_names) -> Optional[pd.DataFrame]:
        try:
            if hasattr(model, "feature_importances_"):
                imp = model.feature_importances_
            elif hasattr(model, "coef_"):
                coef = model.coef_
                imp = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
            else:
                return None
            n = min(len(imp), len(feature_names))
            df = pd.DataFrame({
                "feature":    feature_names[:n],
                "importance": imp[:n],
            }).sort_values("importance", ascending=False).reset_index(drop=True)
            df["importance"]     = df["importance"].round(6)
            df["importance_pct"] = (df["importance"] / df["importance"].sum() * 100).round(2)
            return df
        except Exception:
            return None

    def _try_xgb_clf(self):
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(random_state=42, verbosity=0, eval_metric="logloss")
        except ImportError:
            return GradientBoostingClassifier(random_state=42)

    def _try_xgb_reg(self):
        try:
            from xgboost import XGBRegressor
            return XGBRegressor(random_state=42, verbosity=0)
        except ImportError:
            return GradientBoostingRegressor(random_state=42)

    def _try_lgbm_clf(self):
        try:
            from lightgbm import LGBMClassifier
            return LGBMClassifier(random_state=42, verbosity=-1)
        except ImportError:
            return GradientBoostingClassifier(random_state=42)

    def _try_lgbm_reg(self):
        try:
            from lightgbm import LGBMRegressor
            return LGBMRegressor(random_state=42, verbosity=-1)
        except ImportError:
            return GradientBoostingRegressor(random_state=42)