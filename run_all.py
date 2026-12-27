"""按顺序运行全部学习步骤。

运行：
    .venv/bin/python lab/run_all.py          # 全部
    .venv/bin/python lab/run_all.py 1 2 5    # 只跑指定步骤

每个步骤都会打印讲解并生成 lab/out/ 下的图片。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODULES = {
    1: "step01_stress_gd",
    2: "step02_sgd_unbiased",
    3: "step03_multi_criteria",
    4: "step04_weight_schedule",
    5: "step05_soft_knn_lovasz",
    6: "step06_crossing_surrogate",
    7: "step07_safe_update",
    8: "step08_full_framework",
    9: "step09_compare_official",
    10: "step10_pqm_sgd2",
    11: "step11_guardrail_sgd2",
    12: "step12_mvp_data_protocol",
    13: "step13_soft_rank_trustworthiness",
    14: "step14_soft_rank_continuity",
    15: "step15_gradient_norm_schedule",
    16: "step16_pareto_scan",
    17: "step17_proxy_audit_safe_update",
    18: "step18_metric_gaming_audit",
    19: "step19_mvp_report",
}


def main():
    args = sys.argv[1:]
    if args:
        steps = [int(a) for a in args]
    else:
        steps = sorted(MODULES)

    for s in steps:
        if s not in MODULES:
            print(f"未知步骤：{s}（可选 1-19）")
            continue
        print(f"\n\n{'#' * 78}\n# 运行 Step {s}\n{'#' * 78}")
        module = __import__(MODULES[s])
        module.main()


if __name__ == "__main__":
    main()
