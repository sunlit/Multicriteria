"""Step 12 —— MVP 地基：4 数据集、SN-Stress 与统一评估协议

本步只做三件事，不训练新模型：

1. 统一加载 2 个合成数据 + 2 个真实数据；
2. 用 PCA / MDS / Isomap / t-SNE 建立基线表；
3. 验证 SN-Stress 的尺度不变性，以及 torch/numpy 两个实现一致。

这一步对应 B8 MVP 的“评估协议 + baseline 全跑通”。只有这里的口径稳定，
后面的软秩 T/C 代理和联合优化才有意义。

运行：.venv/bin/python lab/step12_mvp_data_protocol.py
"""

import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, dr_benchmark, mvp_metrics, pqm, viz


BASELINE_METHODS = ["PCA", "MDS", "Isomap", "t-SNE"]


def plot_dataset_overview(data, path):
    """每个数据集用 PCA 投影到二维，颜色仅用于看数据结构。"""
    fig, axes = plt.subplots(1, len(data), figsize=(4.0 * len(data), 3.6))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, data):
        Y = PCA(n_components=2, random_state=0).fit_transform(ds.X)
        uniq = list(dict.fromkeys(ds.labels.tolist()))
        colors = {v: viz.PALETTE[i % len(viz.PALETTE)]
                  for i, v in enumerate(uniq)}
        ax.scatter(Y[:, 0], Y[:, 1], s=12, alpha=0.8,
                   c=[colors[v] for v in ds.labels],
                   edgecolors="white", linewidths=0.25)
        ax.set_title(f"{ds.name}\nn={ds.n}, d={ds.d}, k={ds.k}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
    fig.suptitle("Step 12：4 个 MVP 数据集的 PCA 概览", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def load_baselines(ds, seed=0):
    """复用已有的 sklearn DR 基线，只保留 MVP 需要的 4 个。"""
    all_emb = dr_benchmark.standard_embeddings(ds.X, ds.k, seed=seed)
    return {name: all_emb[name] for name in BASELINE_METHODS}


def main():
    viz.section("Step 12 · MVP 数据协议与标准 DR 基线")
    data = datasets.default_datasets(seed=0)
    print("数据集：")
    for ds in data:
        print(f"  {ds.name:<12} n={ds.n:<4} d={ds.d:<3} k={ds.k:<3} "
              f"类别数={len(set(ds.labels.tolist()))}  {ds.note}")

    viz.section("12.1 标准 DR 基线（真实指标）")
    rows_all = []
    for ds in data:
        embeddings = load_baselines(ds, seed=0)
        rows = {}
        for name, Y in embeddings.items():
            rows[name] = mvp_metrics.evaluate_mvp(
                ds.X, Y, ds.k, labels=ds.labels)
            rows_all.append({
                "dataset": ds.name, "n": ds.n, "d": ds.d, "k": ds.k,
                "method": name,
                **{m: rows[name][m] for m in mvp_metrics.MVP_ALL},
            })
        print(f"\n{ds.name}  (n={ds.n}, d={ds.d}, k={ds.k})")
        print(dr_benchmark.format_table(rows))

    # ------------------------------------------------------------------
    # 12.2 尺度与实现自检
    # ------------------------------------------------------------------
    viz.section("12.2 SN-Stress 自检")
    ds = data[0]
    Y = load_baselines(ds, seed=0)["PCA"]
    err_scale = mvp_metrics.scale_invariance_error(ds.X, Y, ds.k)
    print(f"  缩放/平移不变性误差：{err_scale:.3e}  (应接近 0)")
    assert err_scale < 1e-5

    D = mvp_metrics.high_dim_distance_torch(ds.X)
    pos = torch.as_tensor(Y, dtype=torch.float32)
    torch_value = float(mvp_metrics.scale_normalized_stress_torch(pos, D))
    numpy_value = pqm.scale_normalized_stress(ds.X, Y)
    print(f"  torch SN-Stress = {torch_value:.6f}")
    print(f"  numpy SN-Stress = {numpy_value:.6f}")
    print(f"  差值 = {abs(torch_value - numpy_value):.3e}")
    assert abs(torch_value - numpy_value) < 1e-4

    pos_train = pos.clone().requires_grad_(True)
    torch_loss = mvp_metrics.scale_normalized_stress_torch(pos_train, D)
    torch_loss.backward()
    grad_norm = float(pos_train.grad.norm())
    print(f"  SN-Stress 对坐标的梯度范数 = {grad_norm:.6f}")
    assert np.isfinite(grad_norm) and grad_norm > 0

    # ------------------------------------------------------------------
    # 12.3 输出
    # ------------------------------------------------------------------
    viz.section("12.3 输出文件")
    os.makedirs(viz.OUT_DIR, exist_ok=True)
    overview = plot_dataset_overview(
        data, os.path.join(viz.OUT_DIR, "step12_dataset_overview.png"))
    csv_path = os.path.join(viz.OUT_DIR, "step12_baseline_metrics.csv")
    fields = ["dataset", "n", "d", "k", "method"] + mvp_metrics.MVP_ALL
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_all)
    print(f"  数据集概览：{overview}")
    print(f"  基线指标 CSV：{csv_path}")

    print("\n[Step 12 验收]")
    print("  · 4 个数据集可复现加载；")
    print("  · SN-Stress 对整体缩放/平移不敏感；")
    print("  · torch 与 numpy 实现一致；")
    print("  · baseline 表包含 T/C 主指标与 Jaccard/TrueRecall/NH guardrail。")
    print("下一步：Step 13 实现软秩 Trustworthiness 代理。")


if __name__ == "__main__":
    main()
