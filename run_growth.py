from __future__ import annotations

import json

from src.growth import build_growth_report


def render_progress(step: int, total: int, label: str) -> None:
    width = 28
    completed = int(width * step / total)
    bar = '#' * completed + '-' * (width - completed)
    print(f'\r[{bar}] {step:>2}/{total} {label:<28}', end='', flush=True)


if __name__ == '__main__':
    try:
        report = build_growth_report(progress_callback=render_progress)
    finally:
        print(flush=True)
    print(json.dumps({'状态': '完成', '用户数': report['users'], '事件数': report['rows'],
                      '评估窗口': len(report['recommendations']['holdout_windows']),
                      '结果目录': 'reports/evaluation/growth'}, ensure_ascii=False, indent=2))
