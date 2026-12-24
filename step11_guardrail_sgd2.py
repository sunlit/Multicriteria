"""Step 11 —— Guardrail-SGD²（组合二）：双 MLP 代理 + 真实指标审计

组合二把第二篇论文的"MLP 指标代理"直接接进 (SGD)² 的布局优化：

    L = stress(高维距离) + 0.05·IL + 0.5·VR
        - 0.1 · Q_θ1(x_i, y_i)      # true-neighbor recall（局部秩/连续性）
        - 0.5 · Q_θ2(x_i, y_i)      # neighborhood hit（标签纯度）

两个目标都不可微：
- true-neighbor recall 需要 top-k 集合交；
- neighborhood hit 需要 kNN 计数与标签比较。

所以各训练一个 MLP 代理 Q_θ(x_i, y_i) 回归局部指标。与 Step 10 的
Lovász 软 kNN 不同，这里复现第二篇论文的"回归代理"路线。

关键审计：
- 代理只用于提供梯度，最终分数全部用真实 PQM 重新计算；
- 打印每个代理的 train/val MAE 与在最终布局上的 Pearson 相关；
- 对比"代理分变化"与"真实指标变化"，看代理是否真的把指标推向正确方向。

运行：.venv/bin/python lab/step11_guardrail_sgd2.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import dr_benchmark, pqm, pqm_opt, viz


def fidelity(model, X, Y, target, labels, k):
    """返回代理预测、真实局部指标、Pearson r、MAE。"""
    feat = pqm.surrogate_features(X, Y)
    with torch.no_grad():
        pred = model(feat).numpy()
    true = pqm.local_targets(X, Y, target, labels=labels, k=k)
    r = float(np.corrcoef(pred, true)[0, 1])
    mae = float(np.abs(pred - true).mean())
    return pred, true, r, mae


def plot_fidelity(panels, name):
    fig, axes = plt.subplots(1, len(panels), figsize=(10.5, 4.0))
    axes = np.atleast_1d(axes)
    for ax, (title, pred, true, r, mae) in zip(axes, panels):
        ax.scatter(true, pred, s=16, alpha=0.75, edgecolors="white",
                   linewidths=0.3, color="#2f6fed")
        lo = float(min(true.min(), pred.min()))
        hi = float(max(true.max(), pred.max()))
        ax.plot([lo, hi], [lo, hi], "--", color="#e5484d", lw=1.2)
        ax.set_xlabel("真实局部指标")
        ax.set_ylabel("代理预测")
        ax.set_title(f"{title}\nPearson r={r:.3f}, MAE={mae:.3f}", fontsize=10)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(viz.OUT_DIR, name)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    viz.section("Step 11 · Guardrail-SGD²：双 MLP 代理与真实指标审计")
    b = dr_benchmark.make_benchmark()
    print(f"数据：n={len(b.X)}, D={b.X.shape[1]}；kNN 图 m={b.gd.m}, k={b.k}")

    # ------------------------------------------------------------------
    # 11.1 训练两个不可微指标的 MLP 代理
    # ------------------------------------------------------------------
    viz.section("11.1 训练 MLP 指标代理 Q_θ(x_i, y_i)")
    layouts = dr_benchmark.surrogate_layouts(b)
    model_c, info_c = pqm.train_surrogate(
        b.X, layouts, "true_recall", labels=b.labels, k=b.k, epochs=400)
    model_n, info_n = pqm.train_surrogate(
        b.X, layouts, "neighborhood_hit", labels=b.labels, k=b.k, epochs=400)
    for info in (info_c, info_n):
        print(f"  {info['target']:<18} train MAE={info['train_mae']:.4f}  "
              f"val MAE={info['val_mae']:.4f}  预测标准差={info['pred_std']:.4f}")

    # ------------------------------------------------------------------
    # 11.2 三种 SGD² 布局
    # ------------------------------------------------------------------
    viz.section("11.2 优化：baseline / Step 10 Lovász / Step 11 guardrail")
    D, W = pqm_opt.high_dim_stress(b.X)
    A = pqm_opt.knn_adjacency(b.X, b.k)
    k_per_node = torch.full((b.gd.n,), float(b.k))
    init = b.embeddings["PCA"]

    base, _ = pqm_opt.optimize_layout(b.gd, D, W, init, seed=0)
    lovasz, _ = pqm_opt.optimize_layout(
        b.gd, D, W, init,
        extra_terms=[(lambda pos: pqm_opt.lovasz_knn_loss(pos, A, k_per_node), 2.0)],
        seed=0,
    )
    guard, _ = pqm_opt.optimize_layout(
        b.gd, D, W, init,
        extra_terms=[
            (lambda pos: pqm.surrogate_mean(model_c, b.X, pos), -0.1),
            (lambda pos: pqm.surrogate_mean(model_n, b.X, pos), -0.5),
        ],
        seed=0,
    )

    base_np = base.numpy()
    lovasz_np = lovasz.numpy()
    guard_np = guard.numpy()

    # ------------------------------------------------------------------
    # 11.3 真实 PQM 对比（代理不参与评分）
    # ------------------------------------------------------------------
    viz.section("11.3 与标准 DR 的对比（全部用真实 PQM）")
    embeddings = dict(b.embeddings)
    embeddings["SGD² baseline（stress only）"] = base_np
    embeddings["PQM-Lovász（Step 10）"] = lovasz_np
    embeddings["Guardrail-MLP（Step 11）"] = guard_np
    rows = dr_benchmark.evaluate_embeddings(b, embeddings)
    print(dr_benchmark.format_table(rows))

    # ------------------------------------------------------------------
    # 11.4 代理忠实度审计
    # ------------------------------------------------------------------
    viz.section("11.4 审计：代理分变化 vs 真实指标变化")
    audit = []
    for title, model, target, metric in (
        ("true_neighbor_recall", model_c, "true_recall", "true_neighbor_recall"),
        ("neighborhood_hit", model_n, "neighborhood_hit", "neighborhood_hit"),
    ):
        s_base = float(pqm.surrogate_mean(model, b.X, base))
        s_guard = float(pqm.surrogate_mean(model, b.X, guard))
        m_base = pqm.evaluate_pqm(b.X, base_np, b.labels, b.k)[metric]
        m_guard = pqm.evaluate_pqm(b.X, guard_np, b.labels, b.k)[metric]
        audit.append((title, s_guard - s_base, m_guard - m_base))
        print(f"  {title:<22} Δ代理={s_guard - s_base:+.4f}   "
              f"Δ真实={m_guard - m_base:+.4f}")

    panels = []
    for title, model, target in (
        ("true-neighbor recall", model_c, "true_recall"),
        ("neighborhood hit", model_n, "neighborhood_hit"),
    ):
        pred, true, r, mae = fidelity(model, b.X, guard_np, target, b.labels, b.k)
        panels.append((title, pred, true, r, mae))
    fpath = plot_fidelity(panels, "step11_surrogate_fidelity.png")
    print(f"\n代理忠实度图：{fpath}")

    # ------------------------------------------------------------------
    # 11.5 布局对比图
    # ------------------------------------------------------------------
    lpath = viz.plot_embedding_grid(
        embeddings, b.labels, "step11_guardrail_layouts.png", ncols=4,
        figsize=(14.0, 7.2),
        title="Step 11：标准 DR vs SGD² baseline vs 两种代理组合",
        edges=b.gd.edge_index, max_edges=260,
        subtitles={
            name: (f"J={m['jaccard']:.3f}  T={m['trustworthiness']:.3f}  "
                   f"NH={m['neighborhood_hit']:.3f}")
            for name, m in rows.items()
        },
        footer="浅灰线 = 高维 kNN 边；线越短、越集中在同类点之间，局部结构越好",
    )
    hpath = viz.plot_metric_heatmap(
        rows, "step11_metric_heatmap.png",
        metrics=["jaccard", "trustworthiness", "continuity",
                 "true_neighbor_recall", "neighborhood_hit",
                 "scale_normalized_stress"],
        higher_better=pqm.PQM_HIGHER_BETTER,
        title="Step 11：真实 PQM 排名（绿=最好，红=最差；格内为真实值）",
    )
    print(f"布局对比图：{lpath}")
    print(f"指标排名热力图：{hpath}")

    print("\n[11.5] 读法")
    print("  · Guardrail-MLP 把 neighborhood hit 推高（标签纯度更好），")
    print("    但 Jaccard / trustworthiness 可能下降，这是 guardrail 的取舍；")
    print("  · 代理与真实指标的 Pearson r 不高时，不能拿代理分当最终结论；")
    print("  · 真实评估里 t-SNE 仍在局部秩指标上最强，Step 10 在 Jaccard 上更均衡。")
    print("  · 浅灰线是高维 kNN 边：线越短、越集中在同类点之间，局部结构越好。")


if __name__ == "__main__":
    main()
