"""Step 10 —— PQM-SGD²（组合一）：不可微 Jaccard + Lovász 软 kNN 代理

前九步都在优化"图布局准则"。这一步开始把第二篇论文（PQM）的投影质量
指标拉进优化目标，并与第一篇论文的 (SGD)² 优化器结合。

组合一：
    L = stress(高维距离) + 0.05·IL + 0.5·VR
        + λ · LovászHinge(soft-kNN(Y), kNN(X))

- kNN(X) 是高维空间的 k 近邻集合，Jaccard 是 PQM 论文里的不可微指标：
  集合交并、top-k 排序，梯度不存在。
- 这里用第一篇论文的软 kNN + Lovász hinge 作为可微代理，把"当前低维
  kNN 与高维 kNN 的重合程度"变成可反传的分数。
- 与 PCA / MDS / Isomap / t-SNE / Spectral Embedding 在同一份高维数据
  上比较，并用真实（不可微）PQM 独立评估。

运行：.venv/bin/python lab/step10_pqm_sgd2.py
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import dr_benchmark, pqm, pqm_opt, viz


def main():
    viz.section("Step 10 · PQM-SGD²：不可微 Jaccard 的 Lovász 代理")
    b = dr_benchmark.make_benchmark()
    print(f"数据：n={len(b.X)}, D={b.X.shape[1]}, 类别数={len(set(b.labels))}；"
          f"kNN 图 n={b.gd.n}, m={b.gd.m}, k={b.k}")

    D, W = pqm_opt.high_dim_stress(b.X)
    A = pqm_opt.knn_adjacency(b.X, b.k)
    k_per_node = torch.full((b.gd.n,), float(b.k))
    init = b.embeddings["PCA"]

    print("\n[10.1] λ 扫描：Lovász 代理权重 vs 真实 PQM")
    print(f"{'λ':>6}  {'Jaccard↑':>10}  {'Trust↑':>9}  {'TrueRecall↑':>13}  "
          f"{'Stress↓':>9}")
    layouts = {}
    sweep = []
    for lam in (0.0, 0.5, 1.0, 2.0, 3.0):
        Y, _ = pqm_opt.optimize_layout(
            b.gd, D, W, init,
            extra_terms=[(lambda pos: pqm_opt.lovasz_knn_loss(
                pos, A, k_per_node), lam)],
            seed=0,
        )
        m = pqm.evaluate_pqm(b.X, Y.numpy(), b.labels, b.k)
        layouts[lam] = Y.numpy()
        sweep.append((lam, m))
        print(f"{lam:>6.1f}  {m['jaccard']:>10.4f}  {m['trustworthiness']:>9.4f}  "
              f"{m['true_neighbor_recall']:>13.4f}  "
              f"{m['scale_normalized_stress']:>9.4f}")

    final_lam = 2.0
    base = layouts[0.0]
    pqm_layout = layouts[final_lam]

    # ------------------------------------------------------------------
    # 10.2 与标准 DR 对比
    # ------------------------------------------------------------------
    viz.section("10.2 与标准 DR 技术的对比（真实 PQM 评估）")
    embeddings = dict(b.embeddings)
    embeddings["SGD² baseline（stress only）"] = base
    embeddings[f"PQM-Lovász（λ={final_lam:g}）"] = pqm_layout
    rows = dr_benchmark.evaluate_embeddings(b, embeddings)
    print(dr_benchmark.format_table(rows))

    print("\n[10.3] 读法")
    print("  · 软 kNN + Lovász 把不可微 Jaccard 变成可反传的分数；")
    print("  · λ 越大，低维 kNN 越贴近高维 kNN，但 stress 会变差；")
    print("  · t-SNE 在局部秩指标上仍最强，PQM-SGD² 的卖点是可解释的权衡。")
    print("  · 看 Jaccard（局部 kNN 重合）、Trust/Continuity（秩保持）、")
    print("    NH（标签纯度）、Stress（全局距离，越低越好）；浅灰线是高维 kNN 边，")
    print("    边越短越集中，说明高维邻居在低维仍然相邻。")

    subtitles = {
        name: (f"J={m['jaccard']:.3f}  T={m['trustworthiness']:.3f}  "
               f"NH={m['neighborhood_hit']:.3f}")
        for name, m in rows.items()
    }
    path = viz.plot_embedding_grid(
        embeddings, b.labels, "step10_pqm_layouts.png", ncols=4,
        figsize=(14.0, 7.2),
        title="Step 10：标准 DR vs SGD² baseline vs PQM-Lovász",
        edges=b.gd.edge_index, max_edges=260,
        subtitles=subtitles,
        footer="浅灰线 = 高维 kNN 边；线越短、越集中在同类点之间，局部结构越好",
    )
    hpath = viz.plot_metric_heatmap(
        rows, "step10_metric_heatmap.png",
        metrics=["jaccard", "trustworthiness", "continuity",
                 "true_neighbor_recall", "neighborhood_hit",
                 "scale_normalized_stress"],
        higher_better=pqm.PQM_HIGHER_BETTER,
        title="Step 10：真实 PQM 排名（绿=最好，红=最差；格内为真实值）",
    )
    print(f"\n布局对比图：{path}")
    print(f"指标排名热力图：{hpath}")
    print("图中每个点按真实类别着色，浅灰线是高维 kNN 边；"
          "PQM-Lovász 把同类点的 kNN 结构拉得更近，但整体形状仍受 stress 约束。")


if __name__ == "__main__":
    main()
