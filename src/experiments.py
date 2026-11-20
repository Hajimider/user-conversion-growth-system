from __future__ import annotations

import math
from statistics import NormalDist


def two_proportion_sample_size(baseline_rate: float, relative_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Return the per-arm sample size for a two-sided proportion test."""
    if not 0 < baseline_rate < 1 or relative_lift <= 0 or not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("baseline_rate、relative_lift、alpha 和 power 必须在有效范围内")
    treatment_rate = baseline_rate * (1 + relative_lift)
    if treatment_rate >= 1:
        raise ValueError("目标点击率必须小于 1")
    difference = treatment_rate - baseline_rate
    pooled = (baseline_rate + treatment_rate) / 2
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    numerator = z_alpha * math.sqrt(2 * pooled * (1 - pooled)) + z_power * math.sqrt(baseline_rate * (1 - baseline_rate) + treatment_rate * (1 - treatment_rate))
    return math.ceil((numerator / difference) ** 2)


def build_ab_test_plan(baseline_rate: float) -> dict:
    """Build an executable design; it is not an observed experiment result."""
    relative_lift = 0.10
    per_arm = two_proportion_sample_size(baseline_rate, relative_lift)
    return {
        "status": "design_only",
        "baseline_rate": baseline_rate,
        "treatment_rate_assumption": baseline_rate * (1 + relative_lift),
        "minimum_detectable_relative_lift": relative_lift,
        "minimum_detectable_absolute_lift": baseline_rate * relative_lift,
        "alpha": 0.05,
        "power": 0.8,
        "sample_size_status": "illustrative_only_not_itt_powered",
        "per_arm_sample_size": None,
        "total_sample_size": None,
        "illustrative_per_arm_sample_size": per_arm,
        "illustrative_total_sample_size": per_arm * 2,
        "randomization_unit": "客户；先将符合资格的客户按 1:1 随机分组",
        "treatment": "处理组内按模型分数排序，触达前 10% 客户",
        "control": "对照组内随机触达 10% 客户",
        "primary_metric": "优惠点击率",
        "outcome_unit": "每名随机分组客户在固定观察期内是否至少点击一次",
        "baseline_source": "当前历史曝光样本中客户级至少一次点击率；该分母不等于意向处理分析的全部随机分组客户",
        "baseline_period": "2023-11-01 至 2023-11-15 的历史样本；正式实验固定观察 15 天或按实际周期重算",
        "sample_size_limitation": "历史样本不含完整的未触达合格客户池和策略触达覆盖率，因此当前只能计算条件性示例数；正式 ITT 功效计算须使用同期合格客户的 ITT 基线及实际分组、触达方案重算。",
        "guardrail_metrics": ["曝光覆盖率", "重复触达率", "投诉/退订率"],
        "stop_rule": "达到预设样本量和最短观察周期后统一检验；禁止中途按结果停止",
        "causal_boundary": "当前没有随机实验数据，以上是待执行方案，不是增量效果结论。",
    }

