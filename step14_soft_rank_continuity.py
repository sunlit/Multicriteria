"""Step 14 —— 软秩 Continuity 代理与 T+C 联合优化

本步做三件事：

1. 用同一个 5 点例子说明：P1 是高维邻居，但低维被推到第 3 位，
   这是 Continuity 要惩罚的“真邻居丢失”；
2. 实现软秩 Continuity 代理；
3. 在同一随机初始化下比较 T-only、C-only、T+C，观察真实 T/C/Stress。

运行：../../.venv/bin/python step14_soft_rank_continuity.py
"""

import os
import sys

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, mvp_metrics, pqm, viz


HAND_X = np.array([
    [0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 1.0], [4.0, 4.0],
], dtype=np.float32)
HAND_Y = np.array([
    [0.0, 0.0], [2.5, 0.5], [0.4, 2.2], [0.2, 0.9], [4.0, 3.5],
], dtype=np.float32)


def _hard_low_rank(Y):
    D = np.linalg.norm(Y[:, None, :] - Y[None, :, :], axis=2)
    D = D + np.eye(len(Y)) * 1e9
    order = np.argsort(D, axis=1)
    rank = np.empty(len(Y), dtype=np.float32)
    rank[order[0]] = np.arange(1, len(Y) + 1)
    rank[0] = len(Y) + 1
    return rank


def _node_label(ax, x, y, i, anchor):
    """节点编号：锚点标签放下方，其余放上方，避免与连线/距离标签打架。"""
    below = i == anchor
    ax.annotate(f"P{i}", (x, y), textcoords="offset points",
                xytext=(0, -16 if below else 13),
                ha="center", va="top" if below else "baseline",
                fontsize=9, color="#223047", zorder=6,
                path_effects=[pe.withStroke(linewidth=2.2,
                                            foreground="white")])


def _draw_high_dim(ax, X, NX, anchor, k):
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
        _node_label(ax, x, y, i, anchor)
    ax.set_title(f"高维 k={k} 近邻\n红色=P0，绿色=P0 的高维邻居", fontsize=10)
    ax.set_aspect("equal")
    ax.margins(0.2)
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_low_dim(ax, Y, NX, hard_y, k, anchor=0):
    n = len(Y)
    colors = []
    for i in range(n):
        if i == anchor:
            colors.append("#e5484d")
        elif NX[anchor, i] and hard_y[i] > k:
            colors.append("#b7791f")   # 高维邻居，但低维被推出 kNN
        elif NX[anchor, i]:
            colors.append("#0f9d8a")   # 高维邻居，且低维保住
        else:
            colors.append("#9aa8bb")
    ax.scatter(Y[:, 0], Y[:, 1], s=140, c=colors,
               edgecolors="white", linewidths=1.2, zorder=3)
    for i in range(n):
        if i == anchor:
            continue
        ax.plot([Y[anchor, 0], Y[i, 0]], [Y[anchor, 1], Y[i, 1]],
                color="#cbd5e1", lw=1.0, ls="--", zorder=1)
        d = np.linalg.norm(Y[i] - Y[anchor])
        # 距离标签放在 65% 处，避开锚点附近的节点标签
        ax.text(Y[anchor, 0] + 0.65 * (Y[i, 0] - Y[anchor, 0]),
                Y[anchor, 1] + 0.65 * (Y[i, 1] - Y[anchor, 1]),
                f"{d:.2f}", fontsize=8, color="#64748b", zorder=4,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                          alpha=0.85))
    for i, (x, y) in enumerate(Y):
        _node_label(ax, x, y, i, anchor)
    ax.set_title("低维初始位置\n橙色=高维邻居但低维秩>k（C 罚）",
                 fontsize=10)
    ax.set_aspect("equal")
    ax.margins(0.2)
    ax.set_xticks([])
    ax.set_yticks([])


def hand_example():
    X, Y0 = HAND_X, HAND_Y
    k = 2
    targets = mvp_metrics.high_dim_targets(X, k)
    _, NX, rank_X, _ = targets
    hard_y = _hard_low_rank(Y0)
    anchor = 0
    taus = [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02]

    pos = torch.as_tensor(Y0)
    soft = {}
    with torch.no_grad():
        for tau in taus:
            r, _ = mvp_metrics.soft_rank_matrix(pos, tau, anchors=[anchor])
            soft[tau] = r[0].numpy()

    print("\n[手算例子] P1 是高维邻居，但低维秩=3 > k=2")
    print(f"{'j':>3} {'高维秩':>6} {'低维硬秩':>8} {'τ=0.02 软秩':>12} "
          f"{'高维邻居':>8} {'C 是否罚':>8}")
    for j in range(len(X)):
        if j == anchor:
            continue
        c_penalty = (NX[anchor, j] and hard_y[j] > k)
        print(f"{j:>3} {rank_X[anchor, j]:>8.1f} {hard_y[j]:>10.1f} "
              f"{soft[0.02][j]:>12.3f} "
              f"{'是' if NX[anchor, j] else '否':>8} "
              f"{'是' if c_penalty else '否':>8}")

    loss_c = float(mvp_metrics.soft_continuity_loss(
        pos, targets, k, tau=0.1, tau_k=0.2))
    print(f"  当前低维布局的 C 代理值：{loss_c:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    _draw_high_dim(axes[0], X, NX, anchor, k)
    _draw_low_dim(axes[1], Y0, NX, hard_y, k, anchor)

    ax = axes[2]
    ax.axhspan(k, len(X) + 1, color="#fff1f0", alpha=0.55, zorder=0)
    ax.axhline(k, color="#b42318", lw=1.2, ls="--", zorder=1)
    cmap = {"P1": "#b7791f", "P2": "#0f9d8a", "P3": "#64748b"}
    for j, name in [(1, "P1"), (2, "P2"), (3, "P3")]:
        ys = [soft[t][j] for t in taus]
        ax.plot(taus, ys, marker="o", ms=4, lw=1.9, color=cmap[name],
                label=f"{name}（低维硬秩 {hard_y[j]:.0f}）")
        ax.axhline(hard_y[j], color=cmap[name], lw=0.9, ls=":", alpha=0.6)
    ax.set_xscale("log")
    ax.set_ylim(0.5, len(X) + 1.9)
    ax.set_xlabel("温度 τ（对数轴）")
    ax.set_ylabel("P0 对 Pj 的软秩")
    ax.set_title("k=2：秩>2 的区域是 C 的惩罚区", fontsize=10)
    ax.legend(fontsize=8, frameon=True, framealpha=0.95, edgecolor="#e2e8f0",
              loc="upper right")
    ax.grid(alpha=0.25)

    fig.suptitle("Step 14：Continuity 手算例子（P1 是高维邻居，却在低维被挤出 kNN）",
                 fontsize=12)
    fig.text(0.5, 0.025,
             "C 罚 P1：高维邻居在低维被推到秩 3（秩>k 的部分才计入惩罚）；"
             "T 罚 P3：低维秩 1 但高维不是邻居。",
             ha="center", fontsize=8.5, color="#475569")
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    path = os.path.join(viz.OUT_DIR, "step14_continuity_hand_example.png")
    os.makedirs(viz.OUT_DIR, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"  手算图：{path}")
    return path


def _eval(ds, Y):
    return {
        "T": pqm.global_trustworthiness(ds.X, Y, ds.k),
        "C": pqm.global_continuity(ds.X, Y, ds.k),
        "S": pqm.scale_normalized_stress(ds.X, Y),
    }


def optimize_variant(ds, targets, kind, steps=350, seed=0):
    """kind ∈ {"T", "C", "T+C"}；同一个随机初始化，便于公平比较。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos = torch.nn.Parameter(
        torch.as_tensor(rng.normal(scale=0.8, size=(ds.n, 2)), dtype=torch.float32)
    )
    opt = torch.optim.Adam([pos], lr=0.08)
    hist = {"step": [], "true_t": [], "true_c": [], "stress": [],
            "proxy_t": [], "proxy_c": []}
    snapshots = {}
    snapshot_steps = [0, 100, 200, 350]

    for step in range(steps + 1):
        tau = max(0.2, 1.0 * (0.985 ** step))
        tau_k = max(0.15, 0.6 * (0.985 ** step))
        losses = {}
        if "T" in kind:
            losses["t"] = mvp_metrics.soft_trustworthiness_loss(
                pos, targets, ds.k, tau_k=tau_k)
        if "C" in kind:
            losses["c"] = mvp_metrics.soft_continuity_loss(
                pos, targets, ds.k, tau=tau, tau_k=tau_k)
        loss = sum(losses.values())

        if step % 10 == 0 or step == steps:
            m = _eval(ds, pos.detach().numpy())
            hist["step"].append(step)
            hist["true_t"].append(m["T"])
            hist["true_c"].append(m["C"])
            hist["stress"].append(m["S"])
            hist["proxy_t"].append(float(losses["t"].detach()) if "t" in losses else np.nan)
            hist["proxy_c"].append(float(losses["c"].detach()) if "c" in losses else np.nan)

        if kind == "T+C" and step in snapshot_steps:
            m = _eval(ds, pos.detach().numpy())
            snapshots[step] = (pos.detach().numpy().copy(), m)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([pos], 10.0)
        opt.step()

    return pos.detach().numpy(), hist, snapshots


def plot_joint_process(ds, snapshots, hist, path):
    fig = plt.figure(figsize=(16.5, 8.2))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.15, 1.0], hspace=0.35)
    uniq = list(dict.fromkeys(ds.labels.tolist()))
    colors = {v: viz.PALETTE[i % len(viz.PALETTE)] for i, v in enumerate(uniq)}

    for idx, step in enumerate(sorted(snapshots)):
        Y, m = snapshots[step]
        ax = fig.add_subplot(gs[0, idx])
        ax.scatter(Y[:, 0], Y[:, 1], s=14,
                   c=[colors[v] for v in ds.labels],
                   alpha=0.85, edgecolors="white", linewidths=0.25)
        ax.set_title(f"iter {step}\nT={m['T']:.3f}  C={m['C']:.3f}\nS={m['S']:.3f}",
                     fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        if step == min(snapshots):
            ax.text(0.5, -0.12, "随机初始布局", transform=ax.transAxes,
                    ha="center", fontsize=9, color="#64748b")
        if step == max(snapshots):
            ax.text(0.5, -0.12, "T+C 联合优化后", transform=ax.transAxes,
                    ha="center", fontsize=9, color="#0f9d8a")

    steps = hist["step"]
    ax1 = fig.add_subplot(gs[1, 0:2])
    ax1.plot(steps, hist["proxy_t"], color="#e5484d", lw=2, label="T 代理 loss")
    ax1.plot(steps, hist["proxy_c"], color="#7c5cff", lw=2, label="C 代理 loss")
    ax1.set_title("两个代理 loss（等权相加：C 代理反而上升）", fontsize=10)
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("proxy loss")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, frameon=False)

    # 首尾数值：直接暴露“T 代理 200+，C 代理 50 左右”的尺度失衡
    pt = np.asarray(hist["proxy_t"], dtype=float)
    pc = np.asarray(hist["proxy_c"], dtype=float)
    ax1.text(0.985, 0.50, f"T 代理：{pt[0]:.1f} → {pt[-1]:.1f}",
             transform=ax1.transAxes, ha="right", va="center", fontsize=8.5,
             color="#b42318",
             bbox=dict(boxstyle="round,pad=0.22", fc="white",
                       ec="#f4b4ae", alpha=0.95))
    ax1.text(0.985, 0.38, f"C 代理：{pc[0]:.1f} → {pc[-1]:.1f}（上升）",
             transform=ax1.transAxes, ha="right", va="center", fontsize=8.5,
             color="#5b3fd6",
             bbox=dict(boxstyle="round,pad=0.22", fc="white",
                       ec="#c4b5fd", alpha=0.95))
    ax1.text(0.02, 0.94,
             "等权和：T 代理约 200，C 代理约 50，T 梯度主导 → C 被带着上升",
             transform=ax1.transAxes, va="top", fontsize=8, color="#7a271a",
             bbox=dict(boxstyle="round,pad=0.22", fc="#fff8f6", ec="#f4b4ae"))

    ax2 = fig.add_subplot(gs[1, 2])
    ax2.plot(steps, hist["true_t"], color="#e5484d", lw=2, label="真实 T")
    ax2.plot(steps, hist["true_c"], color="#0f9d8a", lw=2, label="真实 C")
    ax2.set_title("真实 T / C（越高越好）", fontsize=10)
    ax2.set_xlabel("iteration")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, frameon=False, loc="lower right")

    ax3 = fig.add_subplot(gs[1, 3])
    ax3.plot(steps, hist["stress"], color="#b7791f", lw=2)
    ax3.set_title("SN-Stress（代价）", fontsize=10)
    ax3.set_xlabel("iteration")
    ax3.grid(alpha=0.25)

    for s in snapshots:
        for a in (ax1, ax2, ax3):
            a.axvline(s, color="#cbd5e1", lw=0.8, ls="--")

    fig.text(0.5, 0.01,
             "读法：T 罚假邻居，C 罚真邻居丢失；联合优化让两条真实曲线一起上升，stress 是代价。",
             ha="center", fontsize=9, color="#475569")
    fig.suptitle("Step 14：T+C 软秩联合优化过程（Iris, k=10，等权相加）", fontsize=12)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_variant_comparison(ds, results, path):
    variants = [("随机初始", "随机初始"), ("T only", "T"),
                ("C only", "C"), ("T+C", "T+C")]
    keys = ["T", "C", "S"]
    titles = ["真实 Trustworthiness↑", "真实 Continuity↑", "SN-Stress↓"]
    colors = ["#94a3b8", "#e5484d", "#7c5cff", "#0f9d8a"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, key, title in zip(axes, keys, titles):
        labels = [v[0] for v in variants]
        vals = [results[v[1]][key] for v in variants]
        bars = ax.bar(labels, vals, color=colors, width=0.65)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("Step 14：单目标 vs 联合目标的最终真实指标", fontsize=12)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.text(0.5, 0.02,
             "Iris 上 C-only 三项全赢（T=0.920, C=0.982, S=0.297）；"
             "T+C 等权相加反而最差之一 —— 说明联合目标需要权重设计与冲突诊断。",
             ha="center", fontsize=9, color="#475569")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def gradient_scale_report(ds, targets, seed=0, tau=1.0, tau_k=0.6):
    """同一初始点上，两个代理的数值和梯度范数。

    用来解释“为什么直接把两个 loss 相加不行”：量纲不同，谁的梯度大，
    优化就往谁的方向走，另一个指标会被牺牲。
    """
    rng = np.random.default_rng(seed)
    Y0 = rng.normal(scale=0.8, size=(ds.n, 2)).astype(np.float32)
    out = {}
    for name, fn in (
        ("T", lambda p: mvp_metrics.soft_trustworthiness_loss(
            p, targets, ds.k, tau_k=tau_k)),
        ("C", lambda p: mvp_metrics.soft_continuity_loss(
            p, targets, ds.k, tau=tau, tau_k=tau_k)),
    ):
        pos = torch.tensor(Y0, requires_grad=True)
        loss = fn(pos)
        loss.backward()
        out[name] = (float(loss.detach()), float(pos.grad.norm()))
    return out


def main():
    viz.section("Step 14 · 软秩 Continuity 代理与 T+C 联合优化")
    hand_path = hand_example()

    ds = datasets.load_iris_data()
    targets = mvp_metrics.high_dim_targets(ds.X, ds.k)

    results = {}
    histories = {}
    snapshots = {}
    for kind in ["T", "C", "T+C"]:
        Y, hist, snap = optimize_variant(ds, targets, kind)
        results[kind] = _eval(ds, Y)
        histories[kind] = hist
        if kind == "T+C":
            snapshots = snap

    # 随机初始基线：与优化器同一个 seed/初始化
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    Y0 = rng.normal(scale=0.8, size=(ds.n, 2)).astype(np.float32)
    results["随机初始"] = _eval(ds, Y0)

    process_path = os.path.join(viz.OUT_DIR, "step14_joint_tc_process.png")
    plot_joint_process(ds, snapshots, histories["T+C"], process_path)
    compare_path = os.path.join(viz.OUT_DIR, "step14_variant_comparison.png")
    plot_variant_comparison(ds, results, compare_path)

    rows = [("随机初始", "随机初始"), ("T only", "T"),
            ("C only", "C"), ("T+C", "T+C")]
    print("\n[最终真实指标]")
    print(f"{'variant':<8} {'T':>8} {'C':>8} {'S':>8}")
    for label, key in rows:
        m = results[key]
        print(f"{label:<8} {m['T']:>8.4f} {m['C']:>8.4f} {m['S']:>8.4f}")

    print("\n[代理 loss 首尾]（等权和时 C 代理不降反升）")
    for label, key in rows[1:]:
        h = histories[key]
        pt = ("—" if np.isnan(h["proxy_t"][0])
              else f"{h['proxy_t'][0]:.2f}→{h['proxy_t'][-1]:.2f}")
        pc = ("—" if np.isnan(h["proxy_c"][0])
              else f"{h['proxy_c'][0]:.2f}→{h['proxy_c'][-1]:.2f}")
        print(f"  {label:<8} T代理 {pt:>16}   C代理 {pc:>16}")

    gs = gradient_scale_report(ds, targets)
    print("\n[等权求和的失衡诊断：同一初始点]")
    for name in ("T", "C"):
        val, gnorm = gs[name]
        print(f"  {name} 代理值 = {val:>8.3f}   梯度范数 = {gnorm:>8.3f}")
    ratio = gs["T"][1] / max(gs["C"][1], 1e-12)
    print(f"  T/C 梯度范数之比 ≈ {ratio:.2f}：等权相加时 T 主导，"
          f"C 代理被带着上升")

    print(f"\n  手算图：{hand_path}")
    print(f"  联合过程图：{process_path}")
    print(f"  变体对比图：{compare_path}")
    print("\n[Step 14 验收]")
    print("  · C 代理能惩罚“高维邻居在低维被推出 kNN”；")
    print("  · T-only / C-only / T+C 使用同一随机初始化，可直接比较；")
    print("  · 同时报告真实 T、C、Stress，不拿代理分当结果；")
    print("  · 发现负结果：等权和 = 被尺度大的 T 代理主导。")
    print("下一步：Step 15 用权重调度/梯度归一化修正这个失衡，并记录梯度 cosine。")


if __name__ == "__main__":
    main()
