from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.features.windows import FEATURE_COLUMNS, FEATURE_VERSION

LOG1P_COLUMNS = {
    "view_count", "search_count", "add_to_cart_count", "remove_from_cart_count",
    "purchase_count", "unique_items", "unique_categories_30d", "recent_7d_views",
    "recent_7d_searches", "recent_7d_add_to_cart", "recent_7d_remove_from_cart", "recent_7d_purchases",
}


def _log_counts(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(**{column: np.log1p(frame[column]) for column in frame if column in LOG1P_COLUMNS})


def _safe_metric(fn, y, p, default=None):
    if len(set(y)) < 2 and fn in {roc_auc_score, average_precision_score}:
        return default
    try:
        value = float(fn(y, p))
        return value if np.isfinite(value) else default
    except ValueError:
        return default


def _top_k(y: pd.Series, p: np.ndarray, fraction: float = 0.1) -> tuple[float | None, float | None]:
    positives = int(np.asarray(y).sum())
    if positives == 0:
        return None, None
    n = max(1, int(len(y) * fraction))
    idx = np.argsort(-p, kind="stable")[:n]
    truth = np.asarray(y)[idx]
    return float(truth.mean()), float(truth.sum() / positives)


def _evaluate(model, frame: pd.DataFrame, feature_columns: list[str]) -> dict:
    x, y = frame[feature_columns], frame["label"].astype(int)
    p = model.predict_proba(x)[:, 1]
    precision, recall = _top_k(y, p)
    prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    calibration = [{"mean_predicted": float(pred), "fraction_positive": float(actual)} for actual, pred in zip(prob_true, prob_pred)]
    segments = []
    if "cutoff" in frame:
        work = frame[["cutoff", "label"]].copy()
        work["prediction"] = p
        work["time_segment"] = pd.to_datetime(work["cutoff"]).dt.strftime("%Y-%m-%d")
        for segment, part in work.groupby("time_segment", sort=True):
            segments.append({"time_segment": segment, "n": len(part), "positive_rate": float(part["label"].mean()), "pr_auc": _safe_metric(average_precision_score, part["label"], part["prediction"]), "roc_auc": _safe_metric(roc_auc_score, part["label"], part["prediction"]), "brier": float(brier_score_loss(part["label"], part["prediction"]))})
    top_k_n = max(1, int(len(y) * 0.1))
    return {"n": len(y), "positive_rate": float(y.mean()), "top_k_fraction": 0.1, "top_k_n": top_k_n, "roc_auc": _safe_metric(roc_auc_score, y, p), "pr_auc": _safe_metric(average_precision_score, y, p), "precision_at_10": precision, "recall_at_10": recall, "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])), "calibration_curve": calibration, "time_segments": segments}


def _stability_metrics(model, frame: pd.DataFrame, feature_columns: list[str]) -> dict:
    if frame.empty:
        return {"n": 0, "positive_rate": None, "pr_auc": None, "roc_auc": None, "precision_at_10": None, "recall_at_10": None, "brier": None}
    x = frame[feature_columns]
    y = frame["label"].astype(int)
    p = model.predict_proba(x)[:, 1]
    precision, recall = _top_k(y, p)
    return {"n": len(y), "positive_rate": float(y.mean()), "pr_auc": _safe_metric(average_precision_score, y, p), "roc_auc": _safe_metric(roc_auc_score, y, p), "precision_at_10": precision, "recall_at_10": recall, "brier": float(brier_score_loss(y, p))}


def _stability_segments(model, frame: pd.DataFrame, feature_columns: list[str]) -> list[dict]:
    if frame.empty or "cutoff" not in frame:
        return []
    work = frame.copy()
    work["日期"] = pd.to_datetime(work["cutoff"], utc=True).dt.strftime("%Y-%m-%d")
    segments: list[dict] = []
    for date, part in work.groupby("日期", sort=True):
        segments.append({"维度": "日期", "分组": date, **_stability_metrics(model, part, feature_columns)})
    return segments


def _model_fingerprint(model) -> str:
    return hashlib.sha256(pickle.dumps(model, protocol=4)).hexdigest()


def train_models(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    output_dir: str | Path,
    feature_columns: list[str] | None = None,
    feature_version: str = FEATURE_VERSION,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_columns = feature_columns or FEATURE_COLUMNS
    train, valid, test = splits
    x_train, y_train = train[feature_columns], train["label"].astype(int)
    tree_model = LGBMClassifier(
        max_depth=4, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=2, n_estimators=160, learning_rate=0.05,
        random_state=2026, n_jobs=1, verbosity=-1, metric="average_precision",
    )
    models = {
        "logistic": make_pipeline(
            FunctionTransformer(_log_counts, feature_names_out="one-to-one"),
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=400, solver="liblinear", random_state=2026),
        ),
        "tree": tree_model,
    }
    results = {"feature_version": feature_version, "feature_columns": feature_columns, "split": {"train_rows": len(train), "valid_rows": len(valid), "test_rows": len(test), "train_end": str(train.cutoff.max()), "test_start": str(test.cutoff.min())}, "tree_backend": "LightGBM", "models": {}, "artifacts": {}}
    early_stop_info = {"used": False, "fit_rows": len(train), "early_stop_rows": 0, "best_iteration": None,
                       "valid_used_for_early_stopping": False}
    for name, model in models.items():
        if name == "tree" and train.cutoff.nunique() >= 3 and train.label.nunique() == 2:
            # Keep the model-selection validation split untouched. A chronological tail of
            # the training split is reserved solely for choosing the boosting iteration.
            cutoffs = sorted(train.cutoff.dropna().unique())
            split_at = max(1, min(len(cutoffs) - 1, int(len(cutoffs) * 0.8)))
            fit_cutoffs = cutoffs[:split_at]
            es_cutoffs = cutoffs[split_at:]
            train_fit = train.loc[train.cutoff.isin(fit_cutoffs)]
            train_es = train.loc[train.cutoff.isin(es_cutoffs)]
            if not train_fit.empty and not train_es.empty and train_fit.label.nunique() == 2 and train_es.label.nunique() == 2:
                model.fit(x_train.loc[train_fit.index], y_train.loc[train_fit.index],
                          eval_set=[(train_es[feature_columns], train_es.label)],
                          callbacks=[early_stopping(20, first_metric_only=True, verbose=False)])
                best_iteration = int(getattr(model, "best_iteration_", 0) or model.n_estimators)
                model.set_params(n_estimators=best_iteration)
                model.fit(x_train, y_train)
                early_stop_info = {"used": True, "fit_rows": len(train_fit), "early_stop_rows": len(train_es),
                                   "best_iteration": best_iteration, "valid_used_for_early_stopping": False}
            else:
                model.fit(x_train, y_train)
        else:
            model.fit(x_train, y_train)
        results["models"][name] = {"validation": _evaluate(model, valid, feature_columns), "test": _evaluate(model, test, feature_columns)}
        fingerprint = _model_fingerprint(model)
        joblib.dump({"model": model, "feature_columns": feature_columns, "feature_version": feature_version, "model_name": name, "model_fingerprint": fingerprint}, output_dir / f"{name}.joblib")
        results["artifacts"][name] = {"path": f"{name}.joblib", "model_fingerprint": fingerprint, "feature_version": feature_version}
    comparable = [name for name, result in results["models"].items() if result["validation"].get("pr_auc") is not None]
    final_name = max(comparable, key=lambda name: results["models"][name]["validation"]["pr_auc"]) if comparable else "logistic"
    results["selection_status"] = "validation_pr_auc" if comparable else "no_positive_validation_baseline"
    results["selection_note"] = "模型按验证集 PR-AUC 选择。" if comparable else "验证集没有正类，无法比较模型；保留逻辑回归作为可解释基线，不代表优胜模型。"
    bundle = joblib.load(output_dir / f"{final_name}.joblib")
    results["selected_model"] = final_name
    results["tree_iterations"] = int(tree_model.n_estimators_)
    results["early_stopping"] = early_stop_info
    results["stability"] = {"evaluation_scope": "最终测试集，仅用于报告，不参与选模", "segments": _stability_segments(bundle["model"], test, feature_columns)}
    results["explanation"] = explain_model(bundle["model"], feature_columns=bundle["feature_columns"], feature_version=bundle["feature_version"], model_name=final_name, model_fingerprint=bundle["model_fingerprint"])
    results["lightgbm_explanation"] = explain_model(
        tree_model, feature_columns, feature_version, "tree", results["artifacts"]["tree"]["model_fingerprint"],
    )
    (output_dir / "selected_model.txt").write_text(final_name, encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return results


def explain_model(model, feature_columns: list[str] | None = None, feature_version: str = FEATURE_VERSION, model_name: str | None = None, model_fingerprint: str | None = None) -> dict:
    feature_columns = feature_columns or FEATURE_COLUMNS
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    booster = getattr(estimator, "booster_", None)
    if callable(getattr(booster, "feature_importance", None)):
        importance = booster.feature_importance(importance_type="gain")
        method = "LightGBM 特征重要性（分裂增益占比）"
        if not np.any(importance):
            importance = booster.feature_importance(importance_type="split")
            method = "LightGBM 特征重要性（分裂次数占比）"
    elif isinstance(estimator, LogisticRegression):
        importance = np.abs(estimator.coef_[0])
        method = "逻辑回归标准化系数绝对值占比"
    elif hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
        method = "树模型原生特征重要性占比"
    elif isinstance(estimator, HistGradientBoostingClassifier):
        # 此估计器未公开 feature_importances_，从拟合后的非叶节点汇总分裂增益。
        importance = np.zeros(len(feature_columns))
        for iteration in estimator._predictors:
            for tree in iteration:
                splits = tree.nodes[tree.nodes["is_leaf"] == 0]
                np.add.at(importance, splits["feature_idx"], splits["gain"])
        method = "直方图梯度提升树特征重要性（分裂增益占比）"
    else:
        raise TypeError(f"模型不支持原生特征重要性：{type(estimator).__name__}")
    importance = np.asarray(importance, dtype=float)
    total = importance.sum()
    if total > 0:
        importance = importance / total
    order = np.argsort(-importance, kind="stable")
    return {"method": method, "feature_version": feature_version, "model_name": model_name, "model_fingerprint": model_fingerprint, "global_importance": [{"feature": feature_columns[i], "importance": float(importance[i])} for i in order]}
