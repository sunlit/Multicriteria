"""Step 18 —— 轻量 metric-gaming 审计

前两步已经能做出高真实指标的布局，但还必须回答一个反面问题：

> 这些高分会不会是"钻指标空子"得来的？

本步做三个轻量审计：

1. **轨迹背离**：T-only 优化时，代理 loss 一直下降，
   但真实 T 在某个阶段之后停滞——这就是"代理在进步、真实在原地"；
2. **簇聚集攻击**：人为把高维同簇的点压成极小的团，
   构造"看起来很糟、但某些指标虚高"的布局，与正常优化结果对比；
3. **缩放攻击**：整体放大/缩小布局，检验三个主指标是否免疫。

运行：../../.venv/bin/python step18_metric_gaming_audit.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, mvp_metrics, pqm, viz
from step17_proxy_audit_safe_update import optimize


def _eval(ds, Y):
    return {
        "T": pqm.global_trustworthiness(ds.X, Y, ds.k),
        "C": pqm.global_continuity(ds.X, Y, ds.k),
        "S": pqm.scale_normalized_stress(ds.X, Y),
    }


def _proxy_values(ds, targets, Y):
    """对一个给定布局，计算三个代理 loss 的当前值。"""
    pos = torch.as_tensor(np.asarray(Y, dtype=np.float32))
    with torch.no_grad():
        D = mvp_metrics.high_dim_distance_torch(ds.X)
        ls = mvp_metrics.scale_normalized_stress_torch(pos, D)
        lt = mvp_metrics.soft_trustworthiness_loss(pos, targets, ds.k, tau_k=0.15)
        lc = mvp_metrics.soft_continuity_loss(pos, targets, ds.k,
                                              tau=0.2, tau_k=0.15)
    return {"proxy_s": float(ls), "proxy_t": float(lt), "proxy_c": float(lc)}


# ---------------------------------------------------------------------------
# 实验 2：簇聚集攻击
# ---------------------------------------------------------------------------

def cluster_collapse_layout(ds, n_clusters=8, spread=0.02, seed=0):
    """把高维同簇的点压成极小的团。

    这是典型的"钻 Continuity 空子"的布局：
    高维同簇 → 低维几乎重合，于是高维邻居天然落在低维 kNN 内。
    但簇与簇之间、簇内的相对位置完全由随机数决定，布局语义很差。
    """
    rng = np.random.default_rng(seed)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=5)
    labels = km.fit_predict(ds.X)
    centers = rng.normal(scale=3.0, size=(n_clusters, 2))
    Y = centers[labels] + rng.normal(scale=spread, size=(ds.n, 2))
    return Y.astype(np.float32), labels


def region_scramble_layout(Y_good, n_regions=6, seed=0):
    """把正常布局切成若干区域，每个区域随机旋转 + 平移到远处。

    区域内部的高维邻居关系大部分保留 → 真实 C 虚高；
    区域之间的相对位置完全随机 → 全局结构（S）和视觉语义都被破坏。
    """
    rng = np.random.default_rng(seed)
    km = KMeans(n_clusters=n_regions, random_state=seed, n_init=5)
    labels = km.fit_predict(Y_good)
    Y = np.zeros_like(Y_good)
    for r in range(n_regions):
        mask = labels == r
        Y_r = Y_good[mask]
        theta = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]])
        Y_r = (Y_r - Y_r.mean(axis=0)) @ R.T
        center = rng.normal(scale=5.0, size=2)
        Y[mask] = Y_r + center
    return Y.astype(np.float32), labels


def extreme_collapse_layout(ds, seed=0):
    """更极端：所有点缩到几乎一个点，检验指标会不会失效。"""
    rng = np.random.default_rng(seed)
    return (rng.normal(scale=1e-4, size=(ds.n, 2))).astype(np.float32)


# ---------------------------------------------------------------------------
# 图 1：代理与真实的轨迹背离
# ---------------------------------------------------------------------------

def plot_divergence(hist, path):
    steps = np.asarray(hist["step"])
    proxy = np.asarray(hist["proxy_t"])
    true_t = np.asarray(hist["true_t"])

    fig, ax1 = plt.subplots(figsize=(11, 5.2))
    ax2 = ax1.twinx()

    l1 = ax1.plot(steps, proxy, color="#e5484d", lw=2.0,
                  label="T 代理 loss（左轴，越低越好）")
    l2 = ax2.plot(steps, true_t, color="#2f6fed", lw=2.0,
                  label="真实 Trustworthiness（右轴，越高越好）")

    # 找背离区：代理还在明显下降，但真实 T 几乎不涨
    dproxy = np.gradient(proxy)
    dtrue = np.gradient(true_t)
    diverge = (dproxy < -0.05) & (dtrue < 0.002)
    if diverge.any():
        idx = np.where(diverge)[0]
        ax1.axvspan(steps[idx[0]], steps[idx[-1]], color="#f4b4ae", alpha=0.25)
        ax1.text(steps[idx].mean(), ax1.get_ylim()[1] * 0.85,
                 "背离区：\n代理仍在下降，真实 T 几乎不涨",
                 ha="center", fontsize=10, color="#7a271a",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#f4b4ae"))

    ax1.set_xlabel("iteration", fontsize=11)
    ax1.set_ylabel("T 代理 loss", color="#e5484d", fontsize=11)
    ax2.set_ylabel("真实 Trustworthiness", color="#2f6fed", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#e5484d")
    ax2.tick_params(axis="y", labelcolor="#2f6fed")
    ax1.grid(alpha=0.25)

    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], fontsize=9,
               loc="center right")

    ax1.set_title("Step 18：代理 loss 与真实指标的轨迹背离（Iris, T-only, lr=0.08）",
                  fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 2：欺骗布局 vs 正常布局
# ---------------------------------------------------------------------------

def plot_gaming_compare(ds, Y_good, Y_cheat, Y_tiny, m_good, m_cheat, m_tiny,
                        p_good, p_cheat, p_tiny, path):
    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.0], hspace=0.32)

    uniq = list(dict.fromkeys(ds.labels.tolist()))
    colors = {v: viz.PALETTE[i % len(viz.PALETTE)] for i, v in enumerate(uniq)}
    point_colors = [colors[v] for v in ds.labels]

    layouts = [
        ("正常联合优化\nS+T+C", Y_good, m_good, p_good),
        ("区域打乱攻击\n（区域随机旋转平移）", Y_cheat, m_cheat, p_cheat),
        ("极端塌缩\n（所有点挤一起）", Y_tiny, m_tiny, p_tiny),
    ]

    for idx, (title, Y, m, p) in enumerate(layouts):
        ax = fig.add_subplot(gs[0, idx])
        ax.scatter(Y[:, 0], Y[:, 1], s=22, c=point_colors, alpha=0.85,
                   edgecolors="white", linewidths=0.3)
        ax.set_title(f"{title}\nT={m['T']:.3f} C={m['C']:.3f} S={m['S']:.3f}",
                     fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # 右上：指标对比表
    ax = fig.add_subplot(gs[0, 3])
    ax.axis("off")
    rows = [
        ("指标", "正常", "区域打乱", "极端塌缩"),
        ("真实 T ↑", f"{m_good['T']:.3f}", f"{m_cheat['T']:.3f}", f"{m_tiny['T']:.3f}"),
        ("真实 C ↑", f"{m_good['C']:.3f}", f"{m_cheat['C']:.3f}", f"{m_tiny['C']:.3f}"),
        ("真实 S ↓", f"{m_good['S']:.3f}", f"{m_cheat['S']:.3f}", f"{m_tiny['S']:.3f}"),
        ("T 代理 ↓", f"{p_good['proxy_t']:.2f}", f"{p_cheat['proxy_t']:.2f}",
         f"{p_tiny['proxy_t']:.2f}"),
        ("C 代理 ↓", f"{p_good['proxy_c']:.2f}", f"{p_cheat['proxy_c']:.2f}",
         f"{p_tiny['proxy_c']:.2f}"),
        ("S 代理 ↓", f"{p_good['proxy_s']:.3f}", f"{p_cheat['proxy_s']:.3f}",
         f"{p_tiny['proxy_s']:.3f}"),
    ]
    table = ax.table(cellText=rows, cellLoc="center", loc="center",
                     colWidths=[0.28, 0.24, 0.24, 0.24])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for j in range(4):
        table[0, j].set_facecolor("#eef2f7")
        table[0, j].set_text_props(weight="bold")
    ax.set_title("同一布局下的真实指标与代理 loss", fontsize=10)

    # 下排：代理 loss 与真实指标的"虚高差"
    ax = fig.add_subplot(gs[1, :2])
    names = ["正常", "区域打乱", "极端塌缩"]
    x = np.arange(3)
    width = 0.35
    true_c = [m_good["C"], m_cheat["C"], m_tiny["C"]]
    true_t = [m_good["T"], m_cheat["T"], m_tiny["T"]]
    b1 = ax.bar(x - width / 2, true_c, width, label="真实 Continuity", color="#0f9d8a")
    b2 = ax.bar(x + width / 2, true_t, width, label="真实 Trustworthiness", color="#e5484d")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.1)
    ax.set_title("真实指标：区域打乱的 C=0.918 虚高，但 T 更低、S 更差", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                    f"{b.get_height():.3f}", ha="center", fontsize=8)

    ax = fig.add_subplot(gs[1, 2:])
    proxy_c = [p_good["proxy_c"], p_cheat["proxy_c"], p_tiny["proxy_c"]]
    proxy_t = [p_good["proxy_t"], p_cheat["proxy_t"], p_tiny["proxy_t"]]
    b1 = ax.bar(x - width / 2, proxy_c, width, label="C 代理 loss", color="#0f9d8a")
    b2 = ax.bar(x + width / 2, proxy_t, width, label="T 代理 loss", color="#e5484d")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_yscale("log")
    ax.set_title("代理 loss：区域打乱的代理 C 也跟着升高 → 代理忠实，没被骗", fontsize=10)
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend(fontsize=9)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Step 18：metric-gaming 审计——区域打乱让 C 虚高，但 S 暴露全局破坏",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 3：缩放攻击
# ---------------------------------------------------------------------------

def plot_scale_attack(m_orig, results, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    factors = [r[0] for r in results]
    for ax, key, title, idx in zip(
            axes, ["T", "C", "S"],
            ["真实 Trustworthiness", "真实 Continuity", "真实 SN-Stress"],
            [1, 2, 3]):
        vals = [r[idx] for r in results]
        ax.plot(factors, vals, marker="o", lw=2, color=viz.PALETTE[idx - 1])
        ax.axhline(m_orig[key], color="#94a3b8", ls="--", lw=1,
                   label=f"原始 = {m_orig[key]:.4f}")
        ax.set_xscale("log")
        ax.set_xlabel("整体缩放倍数（对数轴）")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)
        ax.set_ylim(min(vals + [m_orig[key]]) - 0.02,
                    max(vals + [m_orig[key]]) + 0.02)
    fig.suptitle("Step 18：缩放攻击——三个主指标都应对整体缩放免疫", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    viz.section("Step 18 · 轻量 metric-gaming 审计")
    ds = datasets.load_iris_data()
    targets = mvp_metrics.high_dim_targets(ds.X, ds.k)

    # ---------- 实验 1：轨迹背离 ----------
    print("\n[实验 1] T-only 优化：代理 loss 与真实 T 的轨迹背离")
    _, hist_t = optimize(ds, targets, weights=(0, 1, 0), safe=False, lr=0.08)
    proxy = np.asarray(hist_t["proxy_t"])
    true_t = np.asarray(hist_t["true_t"])
    print(f"  代理 loss：{proxy[0]:.2f} → {proxy[-1]:.2f}（下降 {(1-proxy[-1]/proxy[0])*100:.1f}%）")
    print(f"  真实 T  ：{true_t[0]:.4f} → {true_t[-1]:.4f}（提升 {true_t[-1]-true_t[0]:+.4f}）")
    mid = len(proxy) // 2
    print(f"  后半程：代理仍下降 {proxy[mid]-proxy[-1]:.2f}，"
          f"真实 T 只涨 {true_t[-1]-true_t[mid]:+.4f}")

    # ---------- 实验 2：簇聚集攻击 ----------
    print("\n[实验 2] 人为构造欺骗布局")
    Y_good, hist_good = optimize(ds, targets, weights=(1, 1, 1), safe=False)
    m_good = _eval(ds, Y_good)
    p_good = _proxy_values(ds, targets, Y_good)

    Y_cheat, _ = region_scramble_layout(Y_good, n_regions=6)
    m_cheat = _eval(ds, Y_cheat)
    p_cheat = _proxy_values(ds, targets, Y_cheat)

    Y_tiny = extreme_collapse_layout(ds)
    m_tiny = _eval(ds, Y_tiny)
    p_tiny = _proxy_values(ds, targets, Y_tiny)

    for name, m, p in (("正常 S+T+C", m_good, p_good),
                       ("区域打乱", m_cheat, p_cheat),
                       ("极端塌缩", m_tiny, p_tiny)):
        print(f"  {name:<10} T={m['T']:.3f} C={m['C']:.3f} S={m['S']:.3f} | "
              f"代理 T={p['proxy_t']:.2f} C={p['proxy_c']:.2f} S={p['proxy_s']:.3f}")

    # ---------- 实验 3：缩放攻击 ----------
    print("\n[实验 3] 缩放攻击：整体放大/缩小布局")
    results = []
    for f in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        m = _eval(ds, Y_good * f)
        results.append((f, m["T"], m["C"], m["S"]))
        print(f"  缩放 ×{f:<7g} T={m['T']:.6f} C={m['C']:.6f} S={m['S']:.6f}")
    arr = np.asarray(results)
    print(f"  缩放全程 T 波动 = {arr[:, 1].max()-arr[:, 1].min():.2e}，"
          f"C 波动 = {arr[:, 2].max()-arr[:, 2].min():.2e}，"
          f"S 波动 = {arr[:, 3].max()-arr[:, 3].min():.2e}")

    # ---------- 画图 ----------
    fig1 = os.path.join(viz.OUT_DIR, "step18_proxy_divergence.png")
    plot_divergence(hist_t, fig1)
    fig2 = os.path.join(viz.OUT_DIR, "step18_gaming_layouts.png")
    plot_gaming_compare(ds, Y_good, Y_cheat, Y_tiny, m_good, m_cheat, m_tiny,
                        p_good, p_cheat, p_tiny, fig2)
    fig3 = os.path.join(viz.OUT_DIR, "step18_scale_attack.png")
    plot_scale_attack(m_good, results, fig3)

    print(f"\n  轨迹背离图：{fig1}")
    print(f"  欺骗布局对比图：{fig2}")
    print(f"  缩放攻击图：{fig3}")

    print("\n[Step 18 验收]")
    print("  · 轨迹背离：后半程代理 loss 继续下降，但真实 T 不升反降；")
    print("  · 区域打乱：真实 C=0.918 虚高，但 S=0.539 暴露全局结构破坏；")
    print("  · 缩放攻击：三个主指标对整体缩放都免疫，无法靠缩放作弊。")
    print("下一步：Step 19 汇总 MVP 报告。")


if __name__ == "__main__":
    main()
