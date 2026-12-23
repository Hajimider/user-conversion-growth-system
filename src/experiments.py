from __future__ import annotations

import math
from statistics import NormalDist


def two_proportion_sample_size(
    baseline_rate: float, relative_lift: float, alpha: float = 0.05, power: float = 0.8,
) -> int:
    """等比例分组、双侧两样本比例检验的正态近似样本量，按每组向上取整。"""
    if not 0 < baseline_rate < 1 or relative_lift <= 0 or not 0 < alpha < 1 or not 0.5 < power < 1:
        raise ValueError("基准购买率、相对 MDE、显著性水平与检验功效必须在有效范围内")
    treatment_rate = baseline_rate * (1 + relative_lift)
    if treatment_rate >= 1:
        raise ValueError("目标购买率必须小于 1")
    pooled = (baseline_rate + treatment_rate) / 2
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    null_variance = 2 * pooled * (1 - pooled)
    alt_variance = baseline_rate * (1 - baseline_rate) + treatment_rate * (1 - treatment_rate)
    return math.ceil(((z_alpha * math.sqrt(null_variance) + z_power * math.sqrt(alt_variance))
                      / (treatment_rate - baseline_rate)) ** 2)


def build_ab_test_plan(
    baseline_rate: float,
    *,
    test_rows: int,
    prediction_days: int = 7,
    relative_lift: float = 0.10,
    alpha: float = 0.05,
    power: float = 0.8,
) -> dict:
    """以历史测试集快照购买率作为正式试验功效的规划输入。"""
    per_arm = (
        two_proportion_sample_size(baseline_rate, relative_lift, alpha, power)
        if 0 < baseline_rate < 1 and baseline_rate * (1 + relative_lift) < 1 else None
    )
    return {
        "status": "design_only",
        "sample_size_status": "historical_planning_estimate" if per_arm else "baseline_not_estimable",
        "baseline_rate": baseline_rate,
        "baseline_source": f"历史测试集 {test_rows:,} 条快照的实际未来 {prediction_days} 天购买率",
        "test_snapshot_count": test_rows,
        "prediction_days": prediction_days,
        "treatment_rate_assumption": baseline_rate * (1 + relative_lift) if per_arm else None,
        "minimum_detectable_relative_lift": relative_lift,
        "minimum_detectable_absolute_lift": baseline_rate * relative_lift,
        "alpha": alpha,
        "power": power,
        "per_arm_sample_size": per_arm,
        "total_sample_size": 2 * per_arm if per_arm else None,
        "randomization_unit": "同一客户只入组一次，按 1:1 随机分组",
        "treatment": "按模型分数排序触达组内前 10% 客户",
        "control": "随机触达组内 10% 客户，保持渠道、优惠和触达频次一致",
        "primary_metric": f"意向处理（ITT）{prediction_days} 天购买率，分母为组内所有随机入组客户",
        "outcome_unit": f"自随机入组起 {prediction_days} 天内是否至少购买一次",
        "sample_size_limitation": "历史快照可能重复覆盖同一客户。上线前用近期去重合格客户的 ITT 购买率复核样本量；MDE 指组级相对提升，已触达人群提升不能直接代入。",
        "guardrail_metrics": ["触达率", "重复触达率", "投诉或退订率"],
        "stop_rule": f"达到预设样本量且最后一批客户观察满 {prediction_days} 天后统一检验",
    }
