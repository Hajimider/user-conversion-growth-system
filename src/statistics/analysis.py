from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import confint_proportions_2indep
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from src.features.windows import FEATURE_COLUMNS

ACTIVITY_GROUPS = ["none", "low", "medium", "high"]
COLLINEAR = ["net_add_to_cart"]


def behavior_summary(events: pd.DataFrame) -> dict:
    counts = events.groupby([events.timestamp.dt.floor("D"), "event_type"]).size().unstack(fill_value=0)
    activity = events.assign(purchase=events.event_type.eq("purchase"), interaction=events.event_type.ne("purchase"))
    users = activity.groupby("user_id").agg(interactions=("interaction", "sum"), purchased=("purchase", "max"))
    users["activity_group"] = pd.cut(users.interactions, [-1, 0, 1, 5, np.inf], labels=ACTIVITY_GROUPS)
    groups = (users.groupby("activity_group", observed=True).purchased
              .agg(count="size", users="size", sum="sum", buyers="sum", mean="mean", purchase_rate="mean").reset_index())
    trend = counts.reset_index().rename(columns={"timestamp": "date"})
    return {"daily_trend": trend.to_dict("records"), "activity_purchase": groups.to_dict("records")}


def compare_add_to_cart(train: pd.DataFrame) -> dict:
    """每名训练期用户取最后一条快照，保证组内观测单位为客户。"""
    work = train.sort_values("cutoff", kind="stable").drop_duplicates("user_id", keep="last")
    tab = pd.crosstab(work.add_to_cart_count.gt(0), work.label).reindex(
        index=[False, True], columns=[0, 1], fill_value=0,
    )
    sizes = tab.sum(axis=1)
    rates = tab[1] / sizes.replace(0, np.nan)
    n0, n1 = int(sizes.loc[False]), int(sizes.loc[True])
    result = {
        "method": "Pearson chi-square and Newcombe 95% CI",
        "scope": "训练期，每名用户最后一条快照",
        "n": len(work),
        "add_to_cart_n": n1,
        "no_add_to_cart_n": n0,
        "add_to_cart_rate": float(rates.loc[True]) if n1 else None,
        "no_add_to_cart_rate": float(rates.loc[False]) if n0 else None,
        "rate_difference": None,
        "ci95": [None, None],
        "chi2": None,
        "p_value": None,
        "cramers_v": None,
        "interpretation": "观察性关联",
    }
    if n0 and n1:
        result["rate_difference"] = float(rates.loc[True] - rates.loc[False])
        result["ci95"] = list(map(float, confint_proportions_2indep(
            int(tab.loc[True, 1]), n1, int(tab.loc[False, 1]), n0, method="newcomb", compare="diff",
        )))
        if tab.sum(axis=0).gt(0).all():
            chi2, p_value, _, _ = chi2_contingency(tab.to_numpy(), correction=False)
            result.update(chi2=float(chi2), p_value=float(p_value), cramers_v=float(np.sqrt(chi2 / len(work))))
    return result


def _vif_summary(design: pd.DataFrame) -> dict:
    features = design.drop(columns="const", errors="ignore")
    correlation = features.corr().to_numpy()
    if np.isfinite(correlation).all() and np.linalg.matrix_rank(correlation) == len(features.columns):
        values = np.diag(np.linalg.inv(correlation))
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            values = [variance_inflation_factor(design.to_numpy(), design.columns.get_loc(name))
                      for name in features.columns]
    return {
        "available": True,
        "features": [{"feature": name, "vif": float(value) if np.isfinite(value) else None}
                     for name, value in zip(features.columns, values)],
        "threshold_note": "VIF 大于 5 表示需要关注共线性，不能单独作为删除变量依据",
    }


def logistic_association(train: pd.DataFrame) -> dict:
    """训练期 Logit，以同一客户为簇估计稳健区间。

    缺失价格桶只用训练期条件中位数插补。均值和最大值高度相关时保留均值
    与 ``price_bucket_spread``，避免共线导致系数符号不稳定。
    """
    base_features = [name for name in FEATURE_COLUMNS if name not in COLLINEAR and name != "max_price_bucket_30d"]
    x = train[base_features].astype(float).replace([np.inf, -np.inf], np.nan).copy()
    if {"mean_price_bucket_30d", "max_price_bucket_30d"}.issubset(train.columns):
        x["price_bucket_spread"] = (train["max_price_bucket_30d"] - train["mean_price_bucket_30d"]).astype(float)
    medians = x.median(numeric_only=True)
    x = x.fillna(medians).fillna(0.0)
    constant = x.columns[x.nunique().le(1)].tolist()
    x = x.drop(columns=constant)
    dropped_for_vif: list[str] = []
    # Remove only the strongest redundant variable at each step, retaining a stable
    # interpretable price mean and spread while bounding VIF.
    while len(x.columns) > 1:
        corr = x.corr().to_numpy()
        if not np.isfinite(corr).all() or np.linalg.matrix_rank(corr) < len(x.columns):
            candidate = x.columns[-1]
            x = x.drop(columns=[candidate])
            dropped_for_vif.append(candidate)
            continue
        values = np.diag(np.linalg.inv(corr))
        max_index = int(np.argmax(values))
        if float(values[max_index]) <= 20.0:
            break
        candidate = x.columns[max_index]
        if candidate == "mean_price_bucket_30d" and "price_bucket_spread" in x.columns:
            candidate = "price_bucket_spread"
        x = x.drop(columns=[candidate])
        dropped_for_vif.append(candidate)
    design = sm.add_constant(x, has_constant="add")
    y = train.label.astype(int)
    dropped_collinear = list(dict.fromkeys([*COLLINEAR, "max_price_bucket_30d", *dropped_for_vif]))
    result = {
        "model": "statsmodels Logit",
        "scope": "训练期快照",
        "cov_type": "cluster",
        "cluster_unit": "user_id",
        "n_clusters": int(train.user_id.nunique()),
        "n": len(train),
        "positive_rate": float(y.mean()) if len(y) else None,
        "dropped_collinear": list(COLLINEAR),
        "dropped_redundant": [name for name in dropped_collinear if name not in COLLINEAR],
        "dropped_constant": constant,
        "imputation": {"strategy": "median", "fit_scope": "training_snapshots", "features": list(x.columns)},
        "features": [],
        "vif": {"available": False, "features": []},
        "limitation": "调整后观察性关联",
    }
    if y.nunique() != 2 or result["n_clusters"] < 2:
        return {**result, "reason": "训练窗需要两种标签和至少两个客户簇"}
    if np.linalg.matrix_rank(design.to_numpy()) < design.shape[1]:
        return {**result, "reason": "训练样本的设计矩阵仍存在秩亏，无法估计独立系数"}
    try:
        fitted = sm.Logit(y, design).fit(
            disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": train["user_id"]},
        )
    except (PerfectSeparationError, np.linalg.LinAlgError, ValueError):
        return {**result, "reason": "训练样本无法估计聚类稳健 Logit"}
    intervals = fitted.conf_int()
    if not fitted.mle_retvals["converged"] or not np.isfinite(intervals.to_numpy()).all():
        return {**result, "reason": "聚类稳健 Logit 未得到有效收敛区间"}
    result["vif"] = _vif_summary(design)
    result["features"] = [
        {"feature": name, "coefficient": float(fitted.params[name]),
         "odds_ratio": float(np.exp(fitted.params[name])),
         "ci95_or": np.exp(intervals.loc[name]).tolist()}
        for name in design.columns if name != "const"
    ]
    return result

