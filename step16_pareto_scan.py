"""Step 16 —— SN-Stress 纳入联合目标与 Pareto 扫描

Step 15 的结论：梯度归一化让 T+C 联合优化在邻域指标上稳定优于单指标，
但 SN-Stress 完全不在目标里，所以联合解的 stress 比 C-only 更差。

本步把 SN-Stress 也放进联合目标，扫描不同的权重组合，
回答三个问题：

1. 三目标联合优化能否在 T/C/Stress 上同时接近各自的最优值？
2. Pareto 前沿长什么样？哪些权重组合是非支配的？
3. 联合优化能否支配 sklearn 基线（PCA/MDS/Isomap/t-SNE）？

做法：

- 每步分别求 g_S、g_T、g_C，各自归一化后按权重合成；
- 扫描 10 组权重（三个单指标、三个两两组合、等权三目标、三个偏置组合）；
- 把每个权重组合的最终 (T, C, S) 与基线放在同一 Pareto 空间里；
- 画出 T–C 平面（颜色=S）、权重热力图和代表性轨迹。

运行：../../.venv/bin/python step16_pareto_scan.py
"""

import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA
from sklearn.manifold import MDS, Isomap, TSNE

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, mvp_metrics, pqm, viz


# 权重扫描：(标签, λ_S, λ_T, λ_C, 颜色)
SCAN = [
    ("S only", 1, 0, 0, "#b7791f"),
    ("T only", 0, 1, 0, "#e5484d"),
    ("C only", 0, 0, 1, "#0f9d8a"),
    ("S+T", 1, 1, 0, "#d6409f"),
    ("S+C", 1, 0, 1, "#2aa6d8"),
    ("T+C", 0, 1, 1, "#2f6fed"),
    ("S+T+C", 1, 1, 1, "#7c5cff"),
    ("2S+T+C", 2, 1, 1, "#8a5a2b"),
    ("S+2T+C", 1, 2, 1, "#c2185b"),
    ("S+T+2C", 1, 1, 2, "#4c9f38"),
]


# ---------------------------------------------------------------------------
# 三目标优化器
# ---------------------------------------------------------------------------

def optimize3(ds, targets, weights, steps=350, seed=0, eval_every=10):
    """weights = (λ_S, λ_T, λ_C)；每步分别求三个梯度，归一化后加权合成。"""
    w_s, w_t, w_c = weights
    need_s, need_t, need_c = w_s > 0, w_t > 0, w_c > 0

    rng = np.random.default_rng(seed)
    pos = torch.nn.Parameter(torch.as_tensor(
        rng.normal(scale=0.8, size=(ds.n, 2)).astype(np.float32)))
    opt = torch.optim.Adam([pos], lr=0.08)
    D = mvp_metrics.high_dim_distance_torch(ds.X)

    hist = {"step": [], "true_t": [], "true_c": [], "stress": [],
            "proxy_s": [], "proxy_t": [], "proxy_c": []}

    for step in range(steps + 1):
        tau = max(0.2, 1.0 * (0.985 ** step))
        tau_k = max(0.15, 0.6 * (0.985 ** step))

        ls = mvp_metrics.scale_normalized_stress_torch(pos, D) if need_s else None
        lt = (mvp_metrics.soft_trustworthiness_loss(
            pos, targets, ds.k, tau_k=tau_k) if need_t else None)
        lc = (mvp_metrics.soft_continuity_loss(
            pos, targets, ds.k, tau=tau, tau_k=tau_k) if need_c else None)

        # 分别求梯度，归一化后加权
        grads = []
        for loss, w in ((ls, w_s), (lt, w_t), (lc, w_c)):
            if loss is not None:
                g = torch.autograd.grad(loss, pos, retain_graph=True)[0]
                grads.append(w * g / g.norm().clamp_min(1e-8))
        grad = sum(grads)

        if step % eval_every == 0 or step == steps:
            m = _eval(ds, pos.detach().numpy())
            hist["step"].append(step)
            hist["true_t"].append(m["T"])
            hist["true_c"].append(m["C"])
            hist["stress"].append(m["S"])
            hist["proxy_s"].append(float(ls.detach()) if ls is not None else np.nan)
            hist["proxy_t"].append(float(lt.detach()) if lt is not None else np.nan)
            hist["proxy_c"].append(float(lc.detach()) if lc is not None else np.nan)

        pos.grad = grad.detach()
        torch.nn.utils.clip_grad_norm_([pos], 10.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    return pos.detach().numpy(), hist


def _eval(ds, Y):
    return {
        "T": pqm.global_trustworthiness(ds.X, Y, ds.k),
        "C": pqm.global_continuity(ds.X, Y, ds.k),
        "S": pqm.scale_normalized_stress(ds.X, Y),
    }


# ---------------------------------------------------------------------------
# Pareto 前沿计算
# ---------------------------------------------------------------------------

def is_pareto_optimal(points):
    """points: list of (T, C, S)；返回每个点是否非支配。

    T/C 越高越好，S 越低越好。点 A 支配点 B 当且仅当：
    A.T >= B.T, A.C >= B.C, A.S <= B.S，且至少一个严格不等。
    """
    n = len(points)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ti, ci, si = points[i]
            tj, cj, sj = points[j]
            if tj >= ti and cj >= ci and sj <= si and (tj > ti or cj > ci or sj < si):
                dominated[i] = True
                break
    return ~dominated


# ---------------------------------------------------------------------------
# 基线方法
# ---------------------------------------------------------------------------

def run_baselines(ds, seed=0):
    """sklearn 基线：PCA、MDS、Isomap、t-SNE。"""
    X = ds.X
    out = {}
    out["PCA"] = PCA(n_components=2, random_state=seed).fit_transform(X)
    out["MDS"] = MDS(n_components=2, random_state=seed,
                     n_init=1, max_iter=100).fit_transform(X)
    out["Isomap"] = Isomap(n_neighbors=ds.k, n_components=2).fit_transform(X)
    out["t-SNE"] = TSNE(n_components=2, random_state=seed,
                        perplexity=30, n_iter=500).fit_transform(X)
    return {name: _eval(ds, Y) for name, Y in out.items()}


# ---------------------------------------------------------------------------
# 图 1：T–C 平面（颜色=S），标出非支配点和基线
# ---------------------------------------------------------------------------

def plot_pareto_tc(results, baselines, path):
    fig = plt.figure(figsize=(16, 7))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.2, 1])
    ax = fig.add_subplot(gs[0])
    ax_zoom = fig.add_subplot(gs[1])

    # 收集所有点
    points = []
    labels = []
    colors = []
    markers = []
    for label, _, _, _, color in SCAN:
        m = results[label]["metrics"]
        points.append((m["T"], m["C"], m["S"]))
        labels.append(label)
        colors.append(color)
        markers.append("o")
    for name, m in baselines.items():
        points.append((m["T"], m["C"], m["S"]))
        labels.append(name)
        colors.append("#64748b")
        markers.append("s")

    pareto = is_pareto_optimal(points)

    # 左图：全局视图，用编号
    handles = []
    for i, (label, color, marker) in enumerate(zip(labels, colors, markers), start=1):
        t, c, s = points[i - 1]
        edge = "#1f2430" if pareto[i - 1] else "none"
        lw = 2.0 if pareto[i - 1] else 0.5
        size = 200 if pareto[i - 1] else 120
        for a in (ax, ax_zoom):
            a.scatter([t], [c], s=size, color=color, marker=marker,
                      edgecolors=edge if pareto[i - 1] else "#94a3b8",
                      linewidths=lw, zorder=3, alpha=0.9)
            a.annotate(str(i), (t, c), ha="center", va="center",
                       fontsize=8, fontweight="bold", color="white", zorder=4)
        star = " ★" if pareto[i - 1] else ""
        handles.append(plt.Line2D(
            [], [], marker=marker, linestyle="", markersize=8, color=color,
            markeredgecolor="#1f2430" if pareto[i - 1] else "#94a3b8",
            markeredgewidth=1.5 if pareto[i - 1] else 0.5,
            label=f"{i}{star} {label}: T={t:.3f}, C={c:.3f}, S={s:.3f}"))

    # 左图：全局
    ax.set_xlabel("真实 Trustworthiness ↑", fontsize=11)
    ax.set_ylabel("真实 Continuity ↑", fontsize=11)
    ax.set_title("全局视图", fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_xlim(0.54, 1.01)
    ax.set_ylim(0.50, 1.01)

    # 右图：放大右上角（T>0.95, C>0.95）
    ax_zoom.set_xlabel("真实 Trustworthiness ↑", fontsize=11)
    ax_zoom.set_ylabel("真实 Continuity ↑", fontsize=11)
    ax_zoom.set_title("放大：T>0.95, C>0.95（★=非支配）", fontsize=11)
    ax_zoom.grid(alpha=0.25)
    ax_zoom.set_xlim(0.955, 0.995)
    ax_zoom.set_ylim(0.955, 1.0)

    # 图例放在图底部
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8,
               frameon=True, framealpha=0.95, edgecolor="#e2e8f0",
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle("Step 16：T–C 平面的 Pareto 前沿（★=非支配，方形=基线，颜色=S 见 CSV）",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0.15, 1, 0.96])
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 2：权重–指标热力图
# ---------------------------------------------------------------------------

def plot_weight_heatmap(results, path):
    labels = [s[0] for s in SCAN]
    weights = np.array([[s[1], s[2], s[3]] for s in SCAN])  # (n, 3)
    metrics = np.array([[results[l]["metrics"]["T"],
                         results[l]["metrics"]["C"],
                         results[l]["metrics"]["S"]] for l in labels])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 左：权重
    ax = axes[0]
    im = ax.imshow(weights, cmap="Blues", aspect="auto", vmin=0, vmax=2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["λ_S", "λ_T", "λ_C"], fontsize=11)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(3):
            ax.text(j, i, f"{weights[i, j]:.0f}", ha="center", va="center",
                    fontsize=10, color="white" if weights[i, j] > 1 else "black")
    ax.set_title("权重组合", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    # 右：指标（T/C 越高越好，S 越低越好；用排名着色）
    ax = axes[1]
    # 转成排名（越小越好）
    ranks = np.zeros_like(metrics)
    for j in range(3):
        if j == 2:  # S：越低越好
            order = np.argsort(metrics[:, j])
        else:  # T/C：越高越好
            order = np.argsort(-metrics[:, j])
        for rank, idx in enumerate(order, start=1):
            ranks[idx, j] = rank
    im = ax.imshow(ranks, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=len(labels))
    ax.set_xticks(range(3))
    ax.set_xticklabels(["T ↑", "C ↑", "S ↓"], fontsize=11)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(3):
            ax.text(j, i, f"{metrics[i, j]:.3f}", ha="center", va="center",
                    fontsize=8, color="#1f2430")
    ax.set_title("真实指标（颜色=排名，绿=最好）", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="排名")

    fig.suptitle("Step 16：权重组合与真实指标对照（Iris, k=10）", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 3：代表性权重的三条真实指标轨迹
# ---------------------------------------------------------------------------

def plot_representative_curves(results, path):
    # 选 4 个代表性权重
    selected = ["S only", "T+C", "S+T+C", "2S+T+C"]
    colors = {s[0]: s[4] for s in SCAN}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    keys = [("true_t", "真实 Trustworthiness↑"),
            ("true_c", "真实 Continuity↑"),
            ("stress", "SN-Stress↓")]

    for ax, (key, title) in zip(axes, keys):
        for label in selected:
            h = results[label]["hist"]
            ax.plot(h["step"], h[key], lw=1.9, color=colors[label],
                    label=f"{label}（{h[key][-1]:.3f}）")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="best", frameon=True, framealpha=0.95,
                  edgecolor="#e2e8f0")

    fig.suptitle("Step 16：代表性权重的真实指标轨迹（Iris, k=10，图例括号内为终值）",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    viz.section("Step 16 · SN-Stress 纳入联合目标与 Pareto 扫描")
    ds = datasets.load_iris_data()
    targets = mvp_metrics.high_dim_targets(ds.X, ds.k)

    print("\n设计：每步分别求 g_S、g_T、g_C，归一化后按权重合成；")
    print("扫描 10 组权重，与 sklearn 基线放在同一 Pareto 空间。")

    # 扫描权重
    results = {}
    for label, w_s, w_t, w_c, _ in SCAN:
        print(f"\n运行 {label}（λ_S={w_s}, λ_T={w_t}, λ_C={w_c}）...", end=" ", flush=True)
        Y, hist = optimize3(ds, targets, (w_s, w_t, w_c), steps=350, seed=0)
        m = _eval(ds, Y)
        results[label] = {"Y": Y, "hist": hist, "metrics": m}
        print(f"T={m['T']:.3f}, C={m['C']:.3f}, S={m['S']:.3f}")

    # 基线
    print("\n运行 sklearn 基线...")
    baselines = run_baselines(ds)
    for name, m in baselines.items():
        print(f"  {name}: T={m['T']:.3f}, C={m['C']:.3f}, S={m['S']:.3f}")

    # 汇总表格
    print("\n[权重扫描结果]")
    print(f"  {'变体':<12} {'λ_S':>4} {'λ_T':>4} {'λ_C':>4} {'T':>8} {'C':>8} {'S':>8}")
    for label, w_s, w_t, w_c, _ in SCAN:
        m = results[label]["metrics"]
        print(f"  {label:<12} {w_s:>4} {w_t:>4} {w_c:>4} "
              f"{m['T']:>8.4f} {m['C']:>8.4f} {m['S']:>8.4f}")

    print("\n[基线]")
    print(f"  {'方法':<12} {'T':>8} {'C':>8} {'S':>8}")
    for name, m in baselines.items():
        print(f"  {name:<12} {m['T']:>8.4f} {m['C']:>8.4f} {m['S']:>8.4f}")

    # Pareto 分析
    all_points = []
    all_labels = []
    for label, *_ in SCAN:
        m = results[label]["metrics"]
        all_points.append((m["T"], m["C"], m["S"]))
        all_labels.append(label)
    for name, m in baselines.items():
        all_points.append((m["T"], m["C"], m["S"]))
        all_labels.append(name)
    pareto = is_pareto_optimal(all_points)

    print("\n[Pareto 分析]")
    print("  非支配点（粗体）：")
    for i, label in enumerate(all_labels):
        if pareto[i]:
            t, c, s = all_points[i]
            print(f"    **{label}**: T={t:.4f}, C={c:.4f}, S={s:.4f}")
    print("  被支配点：")
    for i, label in enumerate(all_labels):
        if not pareto[i]:
            print(f"    {label}")

    # 保存 CSV
    csv_path = os.path.join(viz.OUT_DIR, "step16_pareto_scan.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "lambda_S", "lambda_T", "lambda_C",
                         "T", "C", "S", "is_pareto"])
        for label, w_s, w_t, w_c, _ in SCAN:
            m = results[label]["metrics"]
            writer.writerow([label, w_s, w_t, w_c,
                             f"{m['T']:.6f}", f"{m['C']:.6f}", f"{m['S']:.6f}",
                             pareto[all_labels.index(label)]])
        for name, m in baselines.items():
            writer.writerow([name, "", "", "",
                             f"{m['T']:.6f}", f"{m['C']:.6f}", f"{m['S']:.6f}",
                             pareto[all_labels.index(name)]])

    # 画图
    pareto_path = os.path.join(viz.OUT_DIR, "step16_pareto_tc.png")
    plot_pareto_tc(results, baselines, pareto_path)
    heatmap_path = os.path.join(viz.OUT_DIR, "step16_weight_heatmap.png")
    plot_weight_heatmap(results, heatmap_path)
    curves_path = os.path.join(viz.OUT_DIR, "step16_representative_curves.png")
    plot_representative_curves(results, curves_path)

    print(f"\n  Pareto 图：{pareto_path}")
    print(f"  热力图：{heatmap_path}")
    print(f"  轨迹图：{curves_path}")
    print(f"  CSV：{csv_path}")

    print("\n[Step 16 验收]")
    print("  · SN-Stress 纳入联合目标，三目标梯度归一化合成；")
    print("  · 扫描 10 组权重，计算 Pareto 前沿；")
    print("  · 与 sklearn 基线放在同一 Pareto 空间比较。")
    print("下一步：Step 17 审计代理忠实度与 safe update。")


if __name__ == "__main__":
    main()
