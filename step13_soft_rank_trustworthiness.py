"""Step 13 —— 软秩 Trustworthiness 代理

本步做两件事：

1. 用 5 个点的手算例子验证：温度 τ→0 时，软秩收敛到硬秩；
2. 在 Iris 上只优化 T 代理，观察代理 loss、真实 T 和 SN-Stress 的
   变化，理解“局部指标提升”与“全局应力”之间的取舍。

运行：../../.venv/bin/python step13_soft_rank_trustworthiness.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, mvp_metrics, pqm, viz


def _draw_high_dim_graph(ax, X, NX, anchor, k):
    """画高维 kNN 图；锚点红色，高维邻居绿色，其余灰色。"""
    n = len(X)
    ax.scatter(X[:, 0], X[:, 1], s=110, c="#dfe5ee",
               edgecolors="white", linewidths=1.2, zorder=2)
    for i in range(n):
        for j in np.where(NX[i])[0]:
            if i < j:
                ax.plot([X[i, 0], X[j, 0]], [X[i, 1], X[j, 1]],
                        color="#9aa8bb", lw=1.2, zorder=1)
    neigh = np.where(NX[anchor])[0]
    for j in neigh:
        ax.plot([X[anchor, 0], X[j, 0]], [X[anchor, 1], X[j, 1]],
                color="#0f9d8a", lw=2.4, zorder=3)
    ax.scatter(X[neigh, 0], X[neigh, 1], s=130, c="#0f9d8a",
               edgecolors="white", linewidths=1.2, zorder=4)
    ax.scatter([X[anchor, 0]], [X[anchor, 1]], s=170, c="#e5484d",
               edgecolors="white", linewidths=1.4, zorder=5)
    for i, (x, y) in enumerate(X):
        ax.text(x, y - 0.28, f"P{i}", ha="center", va="top", fontsize=9,
                color="#223047")
    ax.set_title(f"高维空间与 k={k} 近邻\n红色=P0，绿色=P0 的高维邻居",
                 fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_low_dim(ax, Y, NX, anchor, k):
    """画低维初始位置；用线连接锚点，标出低维距离。"""
    n = len(Y)
    neigh = set(np.where(NX[anchor])[0].tolist())
    colors = ["#0f9d8a" if i in neigh else "#9aa8bb" for i in range(n)]
    colors[anchor] = "#e5484d"
    ax.scatter(Y[:, 0], Y[:, 1], s=130, c=colors,
               edgecolors="white", linewidths=1.2, zorder=3)
    for i in range(n):
        if i == anchor:
            continue
        ax.plot([Y[anchor, 0], Y[i, 0]], [Y[anchor, 1], Y[i, 1]],
                color="#cbd5e1", lw=1.0, ls="--", zorder=1)
        d = np.linalg.norm(Y[i] - Y[anchor])
        ax.text((Y[anchor, 0] + Y[i, 0]) / 2,
                (Y[anchor, 1] + Y[i, 1]) / 2,
                f"{d:.2f}", fontsize=8, color="#64748b",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    for i, (x, y) in enumerate(Y):
        ax.text(x, y + 0.12, f"P{i}", ha="center", va="bottom", fontsize=9,
                color="#223047", zorder=5)
    ax.set_title("低维初始位置\n虚线数字=到 P0 的低维距离", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def hand_example():
    """5 个点：P0 的高维邻居是 P1/P2，但低维最近的是 P3。"""
    X = np.array([
        [0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 1.0], [4.0, 4.0],
    ], dtype=np.float32)
    Y0 = np.array([
        [0.0, 0.0], [2.5, 0.5], [0.4, 2.2], [0.2, 0.9], [4.0, 3.5],
    ], dtype=np.float32)
    k = 2
    targets = mvp_metrics.high_dim_targets(X, k)
    _, NX, rank_X, _ = targets
    anchor = 0
    taus = [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02]

    pos = torch.as_tensor(Y0)
    soft_by_tau = {}
    with torch.no_grad():
        for tau in taus:
            r, _ = mvp_metrics.soft_rank_matrix(pos, tau, anchors=[anchor])
            soft_by_tau[tau] = r[0].numpy()

    hard_x = rank_X[anchor].numpy()
    # 低维硬秩：用于验证“软秩是否收敛到低维硬秩”
    D_low = np.linalg.norm(Y0[:, None, :] - Y0[None, :, :], axis=2)
    D_low = D_low + np.eye(len(Y0)) * 1e9
    low_order = np.argsort(D_low, axis=1)
    hard_y = np.empty(len(Y0), dtype=np.float32)
    hard_y[low_order[anchor]] = np.arange(1, len(Y0) + 1)
    hard_y[anchor] = len(Y0) + 1
    neigh = np.where(NX[anchor])[0]

    print("\n[手算例子] P0 的高维秩、低维硬秩与软秩")
    print(f"{'j':>3} {'高维秩':>6} {'低维硬秩':>8} {'τ=0.1 软秩':>11} "
          f"{'τ=0.02 软秩':>12} {'是否高维邻居':>12}")
    for j in range(len(X)):
        if j == anchor:
            continue
        print(f"{j:>3} {hard_x[j]:>8.1f} {hard_y[j]:>10.1f} "
              f"{soft_by_tau[0.1][j]:>13.3f} "
              f"{soft_by_tau[0.02][j]:>12.3f} "
              f"{'是' if NX[anchor, j] else '否':>12}")

    # 验收：τ 很小时，软秩应该逼近“低维硬秩”
    for j in range(len(X)):
        if j == anchor:
            continue
        err = abs(soft_by_tau[0.02][j] - hard_y[j])
        assert err < 0.2, (j, err, soft_by_tau[0.02][j], hard_y[j])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    _draw_high_dim_graph(axes[0], X, NX, anchor, k)
    _draw_low_dim(axes[1], Y0, NX, anchor, k)

    ax = axes[2]
    cmap = plt.get_cmap("tab10")
    for idx, j in enumerate([j for j in range(len(X)) if j != anchor]):
        ys = [soft_by_tau[t][j] for t in taus]
        ax.plot(taus, ys, marker="o", ms=4, lw=1.8, color=cmap(idx),
                label=f"P{j}（低维硬秩 {hard_y[j]:.0f}，{'高维邻居' if NX[anchor, j] else '非高维邻居'}）")
        ax.axhline(hard_y[j], color=cmap(idx), lw=0.9, ls=":", alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("温度 τ（对数轴）")
    ax.set_ylabel("P0 对 Pj 的软秩")
    ax.set_title("τ 越小，软秩越接近低维硬秩\n虚线=低维硬秩", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    ax.text(0.02, 0.02,
            "P3：低维秩=1，但高维非邻居\n→ 是 T 代理的主要惩罚对象",
            transform=ax.transAxes, fontsize=8, color="#b42318",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff1f0", ec="#f4b4ae"))

    fig.suptitle("Step 13：软秩手算例子（P0 的低维最近点 P3 并不是高维邻居）",
                 fontsize=12)
    fig.tight_layout()
    path = os.path.join(viz.OUT_DIR, "step13_soft_rank_hand_example.png")
    os.makedirs(viz.OUT_DIR, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"  手算图：{path}")
    return path


def optimize_trustworthiness(seed=0, steps=500):
    """只优化 T 代理，记录真实 T、代理 loss 与 SN-Stress。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ds = datasets.load_iris_data()
    k = ds.k
    targets = mvp_metrics.high_dim_targets(ds.X, k)

    # 随机初始化，故意让 T 有较大提升空间
    pos = torch.nn.Parameter(
        torch.as_tensor(rng.normal(scale=0.8, size=(ds.n, 2)), dtype=torch.float32)
    )
    optimizer = torch.optim.Adam([pos], lr=0.08)
    snapshots = {}
    history = {"step": [], "proxy": [], "true_t": [], "stress": []}
    snapshot_steps = [0, 100, 200, 350, 500]

    for step in range(steps + 1):
        tau_k = max(0.15, 0.6 * (0.985 ** step))
        loss = mvp_metrics.soft_trustworthiness_loss(
            pos, targets, k, tau_k=tau_k)

        if step % 5 == 0 or step == steps:
            Y = pos.detach().numpy()
            true_t = pqm.global_trustworthiness(ds.X, Y, k)
            stress = pqm.scale_normalized_stress(ds.X, Y)
            history["step"].append(step)
            history["proxy"].append(float(loss.detach()))
            history["true_t"].append(true_t)
            history["stress"].append(stress)

        if step in snapshot_steps:
            Y = pos.detach().numpy()
            snapshots[step] = (
                Y.copy(),
                float(loss.detach()),
                pqm.global_trustworthiness(ds.X, Y, k),
                pqm.scale_normalized_stress(ds.X, Y),
            )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([pos], 10.0)
        optimizer.step()

    # ---------------- 可视化 ----------------
    fig = plt.figure(figsize=(16.5, 8.2))
    gs = GridSpec(2, 5, figure=fig, height_ratios=[1.15, 1.0], hspace=0.35)
    uniq = list(dict.fromkeys(ds.labels.tolist()))
    colors = {v: viz.PALETTE[i % len(viz.PALETTE)] for i, v in enumerate(uniq)}

    for idx, step in enumerate(snapshot_steps):
        ax = fig.add_subplot(gs[0, idx])
        Y, loss_v, t_v, s_v = snapshots[step]
        ax.scatter(Y[:, 0], Y[:, 1], s=14,
                   c=[colors[v] for v in ds.labels],
                   alpha=0.85, edgecolors="white", linewidths=0.25)
        ax.set_title(f"iter {step}\n真实 T={t_v:.3f}  S={s_v:.3f}",
                     fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        if step == snapshot_steps[0]:
            ax.text(0.5, -0.12, "随机初始布局", transform=ax.transAxes,
                    ha="center", fontsize=9, color="#64748b")
        if step == snapshot_steps[-1]:
            ax.text(0.5, -0.12, "T 代理优化后", transform=ax.transAxes,
                    ha="center", fontsize=9, color="#0f9d8a")

    ax1 = fig.add_subplot(gs[1, 0:2])
    ax1.plot(history["step"], history["proxy"], color="#e5484d", lw=2)
    ax1.set_title("代理 T loss（越低越好）", fontsize=10)
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("proxy loss")
    ax1.grid(alpha=0.25)
    ax1.text(0.98, 0.95,
             f"{history['proxy'][0]:.0f} → {history['proxy'][-1]:.0f}",
             transform=ax1.transAxes, ha="right", va="top", fontsize=9,
             color="#b42318")
    for s in snapshot_steps:
        ax1.axvline(s, color="#cbd5e1", lw=0.8, ls="--")

    ax2 = fig.add_subplot(gs[1, 2:4])
    ax2.plot(history["step"], history["true_t"], color="#0f9d8a", lw=2,
             label="真实 Trustworthiness")
    ax2.set_title("真实 T（越高越好；不是代理分）", fontsize=10)
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("true T")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, frameon=False, loc="lower right")
    ax2.text(0.02, 0.95,
             f"{history['true_t'][0]:.3f} → {history['true_t'][-1]:.3f}",
             transform=ax2.transAxes, ha="left", va="top", fontsize=9,
             color="#0f766e")

    ax3 = fig.add_subplot(gs[1, 4])
    ax3.plot(history["step"], history["stress"], color="#b7791f", lw=2)
    ax3.set_title("SN-Stress（可能变差）", fontsize=10)
    ax3.set_xlabel("iteration")
    ax3.set_ylabel("stress")
    ax3.grid(alpha=0.25)
    ax3.text(0.98, 0.95,
             f"{history['stress'][0]:.3f} → {history['stress'][-1]:.3f}",
             transform=ax3.transAxes, ha="right", va="top", fontsize=9,
             color="#92400e")

    for s in snapshot_steps:
        for a in (ax2, ax3):
            a.axvline(s, color="#cbd5e1", lw=0.8, ls="--")

    fig.text(0.5, 0.01,
             "读法：T 代理推动局部邻居保持；真实 T 上升不等于全局形状变好，必须同时看 SN-Stress。",
             ha="center", fontsize=9, color="#475569")
    fig.suptitle("Step 13：只优化 Trustworthiness 代理的过程（Iris, k=10）",
                 fontsize=12)
    path = os.path.join(viz.OUT_DIR, "step13_t_optimization_process.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)

    print("\n[优化结果]")
    print(f"  初始：T={history['true_t'][0]:.4f}, "
          f"S={history['stress'][0]:.4f}, proxy={history['proxy'][0]:.4f}")
    print(f"  结束：T={history['true_t'][-1]:.4f}, "
          f"S={history['stress'][-1]:.4f}, proxy={history['proxy'][-1]:.4f}")
    print(f"  过程图：{path}")
    return path, history


def main():
    viz.section("Step 13 · 软秩 Trustworthiness 代理")
    hand_path = hand_example()
    process_path, history = optimize_trustworthiness()
    print("\n[Step 13 验收]")
    print("  · 小温度下软秩逼近硬秩；")
    print("  · T 代理 loss 下降；")
    print("  · 真实 T 与 SN-Stress 同时记录，能看出局部/全局取舍。")
    print(f"  手算图：{hand_path}")
    print(f"  过程图：{process_path}")
    print("下一步：Step 14 实现软秩 Continuity 代理。")


if __name__ == "__main__":
    main()
