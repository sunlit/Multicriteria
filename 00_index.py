"""学习路线索引：每一步对应精读讲义的哪一节、跑哪个文件。

运行：.venv/bin/python lab/00_index.py
"""

STEPS = [
    ("step01_stress_gd.py", "Step 1", "§1.2 / §3.3 / §5.1 / 例 A",
     "layout 是参数；手算 stress 与梯度；一步 GD；二维全批量 GD"),
    ("step02_sgd_unbiased.py", "Step 2", "§3.1① / §5.2 / 例 B / §5.3",
     "mini-batch 梯度的无偏性；方差 ∝ 1/m；GD vs SGD；lr 与 m 的耦合"),
    ("step03_multi_criteria.py", "Step 3", "§3.3 / §4 准则表",
     "ST / IL / VR / ANR / AR 五个可微准则；单准则效果；加权和；量纲差异"),
    ("step04_weight_schedule.py", "Step 4", "§3.1④ / §5.2 / Q3",
     "固定权重 vs 阶段式权重；smooth-step；梯度量纲；对称局部极小的负结果"),
    ("step05_soft_knn_lovasz.py", "Step 5", "§4.3 / §5.3 / 例 C / Q2",
     "软 k-NN 门槛 K̂=τ-d；Lovász hinge；端点一致性；子图采样；NP 优化"),
    ("step06_crossing_surrogate.py", "Step 6", "§4.4 / 深挖 3 / Q8",
     "精确相交 0/1 不可导；软方向代理；在线训练的 MLP 交叉传感器"),
    ("step07_safe_update.py", "Step 7", "§4.10 / Algorithm 2 / Q9",
     "逐节点试挪、变差就撤销；平面性保证；O(n) 质量评估的代价"),
    ("step08_full_framework.py", "Step 8", "§3.3 Algorithm 1 / §5.4",
     "Criterion + SGD2 + 采样器 + 退火；网格/树联合优化；全量 O(n²) vs 采样 O(m)"),
    ("step09_compare_official.py", "Step 9", "§3.2 / §9",
     "与官方 criteria.py 逐项数值对拍；跑通官方 GD2；论文→代码→lab 对照表"),
    ("step10_pqm_sgd2.py", "Step 10", "PQM 论文（指标与代理）+ (SGD)² §3.3",
     "不可微 Jaccard + Lovász 软 kNN 代理；与 PCA / MDS / Isomap / t-SNE 对比"),
    ("step11_guardrail_sgd2.py", "Step 11", "PQM 论文（指标与代理）+ (SGD)² §3.3",
     "true-neighbor recall + neighborhood hit 双 MLP 代理；guardrail 取舍与忠实度审计"),
    ("step12_mvp_data_protocol.py", "Step 12", "B8 MVP 地基",
     "4 个数据集、SN-Stress、真实 T/C 评估与 PCA/MDS/Isomap/t-SNE 基线"),
    ("step13_soft_rank_trustworthiness.py", "Step 13", "B8 MVP：软秩 T 代理",
     "软秩收敛手算、软 kNN Trustworthiness 代理、T-only 优化过程可视化"),
    ("step14_soft_rank_continuity.py", "Step 14", "B8 MVP：软秩 C 代理 + 联合优化",
     "Continuity 手算、软秩 C 代理、T/C/T+C 同起点对比与等权失衡诊断"),
    ("step15_gradient_norm_schedule.py", "Step 15", "B8 MVP：梯度归一化与调度",
     "两种代理梯度分别求导、cosine 诊断、归一化/调度对比与多种子稳健性"),
    ("step16_pareto_scan.py", "Step 16", "B8 MVP：三目标 Pareto 扫描",
     "SN-Stress 纳入联合目标、10 组权重扫描、Pareto 前沿与 sklearn 基线对比"),
    ("step17_proxy_audit_safe_update.py", "Step 17", "B8 MVP：代理忠实度与 safe update",
     "代理 loss 与真实指标的秩相关审计、检查点回滚机制与压力测试"),
    ("step18_metric_gaming_audit.py", "Step 18", "B8 MVP：metric-gaming 审计",
     "轨迹背离、区域打乱攻击、缩放攻击，直观展示指标虚高与实际背离"),
    ("step19_mvp_report.py", "Step 19", "B8 MVP：汇总报告",
     "4 数据集跨数据集验证、综合分对比、HTML 报告生成"),
]


def main():
    print("=" * 78)
    print("(SGD)² 代码学习路线：从 3 个点手算，到 2025 个点的完整框架")
    print("=" * 78)
    print("\n环境（已在本工作区创建）：")
    print("  cd /Users/sunlit/Trae_CN/Multicriteria")
    print("  .venv/bin/python src/lab/00_index.py")
    print("\n一步步跑（建议按顺序）：")
    print("  cd src")
    print("  ../.venv/bin/python lab/step01_stress_gd.py")
    print("  ...")
    print("\n一次跑完：")
    print("  ../.venv/bin/python lab/run_all.py")
    print("\n" + "=" * 78)
    print("十九个步骤（文件都在 src/lab/，输出图在 src/lab/out/）")
    print("=" * 78)
    for fn, tag, sec, desc in STEPS:
        print(f"{tag} · {fn}")
        print(f"    讲义：{sec}")
        print(f"    内容：{desc}")
        print()
    print("输出图片都在 src/lab/out/。")
    print("手算讲义（HTML，MathJax 公式）：")
    print("  src/lab/notes/01_stress_hand_calculation.html")
    print("  src/lab/notes/02_sgd_unbiased.html")
    print("  src/lab/notes/03_multi_criteria.html")
    print("论文源码在 src/repo/（sgd 分支），真实图在 src/repo/input_graphs/。")
    print("\n学习建议：每一步先跑一遍，改一个参数再跑，观察输出怎么变。")
    print("例如：把 m 从 32 改成 4；把 lr 从 0.5 改成 5；把权重 0 改成 3。")


if __name__ == "__main__":
    main()
