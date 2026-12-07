from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from src.features.windows import FEATURE_COLUMNS


def _safe_exp(value: float) -> float | None:
    result = float(np.exp(np.clip(value, -700, 700)))
    return result if np.isfinite(result) else None


def behavior_summary(events: pd.DataFrame) -> dict:
    counts = events.groupby([events["timestamp"].dt.floor("D"), "event_type"]).size().unstack(fill_value=0)
    funnel = {e: int((events["event_type"] == e).sum()) for e in ["view", "search", "add_to_cart", "purchase"]}
    users = events.groupby("user_id").agg(events=("event_type", "size"), purchased=("event_type", lambda s: int((s == "purchase").any())))
    users["activity_group"] = pd.qcut(users["events"].rank(method="first"), q=3, labels=["low", "medium", "high"])
    groups = users.groupby("activity_group", observed=True)["purchased"].agg(["count", "sum", "mean"]).reset_index()
    trend = counts.reset_index().rename(columns={"timestamp": "date"})
    return {"funnel": funnel, "daily_trend": trend.to_dict(orient="records"), "activity_purchase": groups.to_dict(orient="records")}


def compare_add_to_cart(dataset: pd.DataFrame) -> dict:
    work = dataset.assign(has_add_to_cart=dataset["add_to_cart_count"] > 0)
    tab = pd.crosstab(work["has_add_to_cart"], work["label"]).reindex(index=[False, True], columns=[0, 1], fill_value=0)
    chi2, p_value, _, _ = chi2_contingency(tab.to_numpy())
    rates = tab[1] / tab.sum(axis=1).replace(0, np.nan)
    n1, n0 = int(tab.loc[True].sum()), int(tab.loc[False].sum())
    diff = float(rates.loc[True] - rates.loc[False])
    se = float(np.sqrt((rates.loc[True] * (1 - rates.loc[True]) / max(n1, 1)) + (rates.loc[False] * (1 - rates.loc[False]) / max(n0, 1))))
    z = float(norm.ppf(0.975) * se)
    finite_diff = diff if np.isfinite(diff) else None
    interval = [diff - z, diff + z] if finite_diff is not None else [None, None]
    return {"method": "chi-square on user snapshots", "add_to_cart_rate": float(rates.loc[True]) if np.isfinite(rates.loc[True]) else None, "no_add_to_cart_rate": float(rates.loc[False]) if np.isfinite(rates.loc[False]) else None, "rate_difference": finite_diff, "ci95": interval, "chi2": float(chi2), "p_value": float(p_value), "interpretation": "association only; observational logs do not establish causality"}


def _vif_summary(x: pd.DataFrame) -> dict:
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
    except ImportError:
        return {"available": False, "reason": "statsmodels is not installed"}
    design = x.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    rows = []
    for index, name in enumerate(design.columns):
        if name == "const":
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                value = float(variance_inflation_factor(design.to_numpy(), index))
            if not np.isfinite(value):
                value = None
        except (np.linalg.LinAlgError, ValueError):
            value = None
        rows.append({"feature": name, "vif": value})
    return {"available": True, "features": rows, "threshold_note": "VIF 大于 5 表示需要关注共线性，不能单独作为删除变量依据"}


def _calibration_summary(y: pd.Series, predicted: np.ndarray) -> dict:
    predicted = np.clip(np.asarray(predicted, dtype=float), 1e-6, 1 - 1e-6)
    actual, mean_predicted = calibration_curve(y, predicted, n_bins=10, strategy="quantile")
    return {
        "brier": float(brier_score_loss(y, predicted)),
        "log_loss": float(log_loss(y, predicted, labels=[0, 1])),
        "mean_predicted": float(predicted.mean()),
        "observed_rate": float(y.mean()),
        "bins": [{"mean_predicted": float(pred), "fraction_positive": float(rate)} for rate, pred in zip(actual, mean_predicted)],
    }


def logistic_association(dataset: pd.DataFrame) -> dict:
    x = (dataset[FEATURE_COLUMNS].astype(float)
         .replace([np.inf, -np.inf], np.nan)
         .fillna(0.0))
    y = dataset["label"].astype(int)
    try:
        import statsmodels.api as sm
        design = sm.add_constant(x, has_constant="add")
        try:
            fitted = sm.Logit(y, design).fit(disp=False, maxiter=200)
            model_name = "statsmodels Logit"
        except (np.linalg.LinAlgError, ValueError):
            fitted = sm.GLM(y, design, family=sm.families.Binomial()).fit()
            model_name = "statsmodels Binomial GLM fallback"
        params = fitted.params.drop("const")
        intervals = fitted.conf_int().loc[FEATURE_COLUMNS]
        rows = [{"feature": name, "coefficient": float(params[name]), "odds_ratio": _safe_exp(params[name]), "ci95_or": [_safe_exp(intervals.loc[name, 0]), _safe_exp(intervals.loc[name, 1])]} for name in FEATURE_COLUMNS]
        return {"model": model_name, "n": len(dataset), "positive_rate": float(y.mean()), "features": rows, "calibration": _calibration_summary(y, fitted.predict(design)), "vif": _vif_summary(design), "limitation": "coefficients describe adjusted association, not causal effect"}
    except (ImportError, np.linalg.LinAlgError, ValueError):
        pass
    model = LogisticRegression(max_iter=500).fit(x, y)
    design = np.column_stack([np.ones(len(x)), x.to_numpy()])
    p = np.clip(model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
    cov = np.linalg.pinv(design.T @ (design * (p * (1 - p))[:, None]))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))[1:]
    rows = []
    for name, beta, std in zip(FEATURE_COLUMNS, model.coef_[0], se):
        rows.append({"feature": name, "coefficient": float(beta), "odds_ratio": _safe_exp(beta), "ci95_or": [_safe_exp(beta - 1.96 * std), _safe_exp(beta + 1.96 * std)]})
    return {"model": "sklearn LogisticRegression; Wald-style intervals", "n": len(dataset), "positive_rate": float(y.mean()), "features": rows, "calibration": _calibration_summary(y, p), "vif": _vif_summary(pd.DataFrame(design, columns=["const", *FEATURE_COLUMNS])), "limitation": "coefficients describe adjusted association, not causal effect"}
