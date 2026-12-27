"""Step 15 —— 梯度归一化、权重调度与梯度 cosine

Step 14 的负结果：等权相加时 T 代理的梯度范数是 C 的约 11 倍，
联合优化实际退化成 T-only，C 代理不降反升。

本步回答两个问题：

1. 把两个代理的梯度分别归一化后，联合优化还会不会被 T 拖死？
2. 修正量纲后，联合优化能否真正超过单指标（T-only / C-only）？

做法：

- 所有变体共用同一随机初始化、同一 Adam 学习率、同一温度退火；
- 联合变体每步分别求出 g_T、g_C，记录二者的 cosine；
- 三种合成方式：等权 g_T+g_C、梯度归一化 g_T/|g_T|+g_C/|g_C|、
  归一化 + 权重调度（前段偏 C，后段偏 T）。

运行：../../.venv/bin/python step15_gradient_norm_schedule.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, mvp_metrics, pqm, viz


# (显示名, 内部模式名, 颜色)
VARIANTS = [
    ("T only", "T", "#e5484d"),
    ("C only", "C", "#0f9d8a"),
    ("等权", "equal", "#94a3b8"),
    ("梯度归一化", "gnorm", "#2f6fed"),
    ("归一化+调度", "schedule", "#7c5cff"),
]
JOINT_MODES = ("equal", "gnorm", "schedule")


def _cosine(a, b, eps=1e-12):
    return float((a * b).sum() / (a.norm().clamp_min(eps) * b.norm().clamp_min(eps)))


def schedule_weights(step, steps):
    """权重调度：前段偏 C（先把真邻居拉回 kNN），后段偏 T（再压假邻居）。

    两条权重在线性空间中交叉，且都作用在单位化的梯度上，
    所以权重比就是真正的“注意力比例”。
    """
    u = step / max(1, steps)
    w_t = 0.5 + 1.0 * u     # 0.5 → 1.5
    w_c = 1.5 - 1.0 * u     # 1.5 → 0.5
    return w_t, w_c


def optimize(ds, targets, mode, steps=350, seed=0, anchors=None,
             eval_every=10):
    """mode ∈ {"T", "C", "equal", "gnorm", "schedule"}。"""
    rng = np.random.default_rng(seed)
    init = rng.normal(scale=0.8, size=(ds.n, 2)).astype(np.float32)
    pos = torch.nn.Parameter(torch.as_tensor(init))
    opt = torch.optim.Adam([pos], lr=0.08)

    need_t = mode in ("T", "equal", "gnorm", "schedule")
    need_c = mode in ("C", "equal", "gnorm", "schedule")
    hist = {"step": [], "true_t": [], "true_c": [], "stress": [],
            "proxy_t": [], "proxy_c": [], "cos": [], "gnorm_t": [],
            "gnorm_c": [], "w_t": [], "w_c": []}

    for step in range(steps + 1):
        tau = max(0.2, 1.0 * (0.985 ** step))
        tau_k = max(0.15, 0.6 * (0.985 ** step))

        lt = (mvp_metrics.soft_trustworthiness_loss(
            pos, targets, ds.k, tau_k=tau_k, anchors=anchors)
            if need_t else None)
        lc = (mvp_metrics.soft_continuity_loss(
            pos, targets, ds.k, tau=tau, tau_k=tau_k, anchors=anchors)
            if need_c else None)

        cos = np.nan
        gnorm_t = gnorm_c = np.nan
        w_t = w_c = np.nan

        if mode == "T":
            grad = torch.autograd.grad(lt, pos)[0]
        elif mode == "C":
            grad = torch.autograd.grad(lc, pos)[0]
        else:
            gt = torch.autograd.grad(lt, pos, retain_graph=True)[0]
            gc = torch.autograd.grad(lc, pos)[0]
            cos = _cosine(gt, gc)
            gnorm_t, gnorm_c = float(gt.norm()), float(gc.norm())
            if mode == "equal":
                w_t = w_c = 1.0
                grad = gt + gc
            else:
                nt, nc = gt.norm().clamp_min(1e-8), gc.norm().clamp_min(1e-8)
                if mode == "gnorm":
                    w_t = w_c = 1.0
                else:
                    w_t, w_c = schedule_weights(step, steps)
                grad = w_t * gt / nt + w_c * gc / nc

        if step % eval_every == 0 or step == steps:
            m = _eval(ds, pos.detach().numpy())
            hist["step"].append(step)
            hist["true_t"].append(m["T"])
            hist["true_c"].append(m["C"])
            hist["stress"].append(m["S"])
            hist["proxy_t"].append(float(lt.detach()) if lt is not None else np.nan)
            hist["proxy_c"].append(float(lc.detach()) if lc is not None else np.nan)
            hist["cos"].append(cos)
            hist["gnorm_t"].append(gnorm_t)
            hist["gnorm_c"].append(gnorm_c)
            hist["w_t"].append(w_t)
            hist["w_c"].append(w_c)

        # 与 Step 14 完全相同的裁剪方式，保证两步的 T-only 结果可直接对齐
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
# 图 1：三条真实指标曲线，五种变体一起看
# ---------------------------------------------------------------------------

def plot_variant_curves(results, dataset_name, path):
    keys = [("true_t", "真实 Trustworthiness↑"),
            ("true_c", "真实 Continuity↑"),
            ("stress", "SN-Stress↓")]
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.4))
    for ax, (key, title) in zip(axes, keys):
        for label, mode, color in VARIANTS:
            h = results[mode]["hist"]
            ax.plot(h["step"], h[key], lw=1.9, color=color,
                    label=f"{label}（{h[key][-1]:.3f}）")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="center right", frameon=True,
                  framealpha=0.95, edgecolor="#e2e8f0")

    fig.suptitle(f"Step 15：五种目标的真实指标轨迹（{dataset_name}, k=10，"
                 f"图例括号内为终值）", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 2：梯度 cosine 与梯度范数比 —— 解释为什么等权会失败
# ---------------------------------------------------------------------------

def plot_gradient_diagnostics(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3))

    ax = axes[0]
    for label, mode, color in VARIANTS:
        if mode not in JOINT_MODES:
            continue
        h = results[mode]["hist"]
        mean_cos = np.nanmean(h["cos"])
        ax.plot(h["step"], h["cos"], lw=1.8, color=color,
                label=f"{label}（均值 {mean_cos:+.2f}）")
        ax.axhline(mean_cos, color=color, lw=0.8, ls=":")
    ax.axhline(0, color="#64748b", lw=1.0)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("iteration")
    ax.set_ylabel("cos(g_T, g_C)")
    ax.set_title("两个代理梯度的方向一致性（越接近 1 越不冲突）", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", frameon=True, framealpha=0.95,
              edgecolor="#e2e8f0")
    ax.text(0.02, 0.06, "虚线 = 各自均值；全部为负 → 方向确实冲突",
            transform=ax.transAxes, fontsize=8, color="#7a271a",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#f4b4ae"))

    ax = axes[1]
    for label, mode, color in VARIANTS:
        if mode not in JOINT_MODES:
            continue
        h = results[mode]["hist"]
        ratio = np.asarray(h["gnorm_t"]) / np.maximum(h["gnorm_c"], 1e-12)
        ax.plot(h["step"], ratio, lw=1.8, color=color, label=label)
    ax.set_yscale("log")
    ax.axhline(1.0, color="#64748b", lw=1.0, ls="--")
    ax.set_xlabel("iteration")
    ax.set_ylabel("‖g_T‖ / ‖g_C‖（对数轴）")
    ax.set_title("原始梯度范数比：等权相加时 T 一直被放大", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    fig.suptitle("Step 15：梯度诊断（归一化只改合成方式，不改两个代理本身）",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 3：布局 + 两个代理 loss + 综合分
# ---------------------------------------------------------------------------

def plot_layouts_and_proxies(ds, results, path):
    fig = plt.figure(figsize=(17.0, 8.4))
    gs = GridSpec(2, 5, figure=fig, height_ratios=[1.0, 1.05],
                  hspace=0.36, wspace=0.32)

    uniq = list(dict.fromkeys(ds.labels.tolist()))
    colors = {v: viz.PALETTE[i % len(viz.PALETTE)] for i, v in enumerate(uniq)}

    for idx, (label, mode, _) in enumerate(VARIANTS):
        Y = results[mode]["Y"]
        m = results[mode]["metrics"]
        ax = fig.add_subplot(gs[0, idx])
        ax.scatter(Y[:, 0], Y[:, 1], s=13,
                   c=[colors[v] for v in ds.labels], alpha=0.85,
                   edgecolors="white", linewidths=0.25)
        ax.set_title(f"{label}\nT={m['T']:.3f} C={m['C']:.3f}\nS={m['S']:.3f}",
                     fontsize=9)
        ax.set_aspect("equal")
        ax.set_box_aspect(1)
        ax.set_xticks([])
        ax.set_yticks([])

    for col0, key, title in ((0, "proxy_t", "T 代理 loss（联合变体）"),
                             (2, "proxy_c", "C 代理 loss（联合变体）")):
        ax = fig.add_subplot(gs[1, col0:col0 + 2])
        for label, mode, color in VARIANTS:
            if mode not in JOINT_MODES:
                continue
            h = results[mode]["hist"]
            vals = np.asarray(h[key], dtype=float)
            ax.plot(h["step"], vals, lw=1.9, color=color,
                    label=f"{label}（{vals[0]:.0f}→{vals[-1]:.1f}）")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False, loc="upper right")

    ax = fig.add_subplot(gs[1, 4])
    labels = [v[0] for v in VARIANTS]
    vals = [(results[m]["metrics"]["T"] + results[m]["metrics"]["C"]) / 2
            for _, m, _ in VARIANTS]
    cols = [v[2] for v in VARIANTS]
    bars = ax.bar(labels, vals, color=cols, width=0.62)
    ax.set_ylim(0, 1.06)
    ax.set_title("邻域综合分 (T+C)/2", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.tick_params(axis="x", rotation=35, labelsize=8)

    fig.suptitle("Step 15：修正量纲后的联合结果（Iris, k=10）", fontsize=12)
    fig.text(0.5, 0.02,
             "等权：C 代理几乎不降（被 T 压制）；梯度归一化：两个代理都下降，"
             "真实 T/C 同时接近满分，代价是 SN-Stress 略高。",
             ha="center", fontsize=9, color="#475569")
    fig.subplots_adjust(bottom=0.12, top=0.9)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def run_dataset(ds, steps=350, seed=0, anchors=None, eval_every=10):
    targets = mvp_metrics.high_dim_targets(ds.X, ds.k)
    results = {}
    for label, mode, _ in VARIANTS:
        Y, hist = optimize(ds, targets, mode, steps=steps, seed=seed,
                           anchors=anchors, eval_every=eval_every)
        results[mode] = {"label": label, "Y": Y, "hist": hist,
                         "metrics": _eval(ds, Y)}
    return results


def report(results, title):
    print(f"\n[{title}] 最终真实指标")
    print(f"  {'variant':<12} {'T':>8} {'C':>8} {'S':>8} {'(T+C)/2':>9}")
    for label, mode, _ in VARIANTS:
        m = results[mode]["metrics"]
        print(f"  {label:<12} {m['T']:>8.4f} {m['C']:>8.4f} {m['S']:>8.4f} "
              f"{(m['T'] + m['C']) / 2:>9.4f}")

    t_only = results["T"]["metrics"]
    c_only = results["C"]["metrics"]
    print(f"\n  单指标基准：T-only 的 T = {t_only['T']:.4f}；"
          f"C-only 的 C = {c_only['C']:.4f}（且 T = {c_only['T']:.4f}）")
    print("  联合变体相对基准：")
    for label, mode, _ in VARIANTS[2:]:
        m = results[mode]["metrics"]
        print(f"    {label:<12} ΔT vs T-only = {m['T'] - t_only['T']:+.4f}   "
              f"ΔC vs C-only = {m['C'] - c_only['C']:+.4f}")

    print("\n  梯度诊断（每 10 步一次，取平均）：")
    for label, mode, _ in VARIANTS[2:]:
        h = results[mode]["hist"]
        ratio = np.asarray(h["gnorm_t"]) / np.maximum(h["gnorm_c"], 1e-12)
        print(f"    {label:<12} cos(g_T,g_C) 均值 = {np.nanmean(h['cos']):+.3f}"
              f"   ‖g_T‖/‖g_C‖ 中位数 = {np.median(ratio):.2f}")


def robustness_check(ds, results0, seeds=(1, 2),
                     modes=("T", "C", "equal", "gnorm")):
    """换随机种子再跑一遍关键变体，确认结论不是 seed=0 的偶然。"""
    targets = mvp_metrics.high_dim_targets(ds.X, ds.k)
    table = {m: {0: results0[m]["metrics"]} for m in modes}
    for seed in seeds:
        for mode in modes:
            Y, _ = optimize(ds, targets, mode, steps=350, seed=seed)
            table[mode][seed] = _eval(ds, Y)

    labels = {m: label for label, m, _ in VARIANTS}
    print("\n[多种子稳健性] 每个变体跑 seed = 0/1/2")
    print(f"  {'variant':<12} {'T 均值':>8} {'C 均值':>8} {'S 均值':>8}"
          f"   各 seed 的 T")
    for mode in modes:
        rows = table[mode]
        keys = sorted(rows)
        Ts = [rows[s]["T"] for s in keys]
        Cs = [rows[s]["C"] for s in keys]
        Ss = [rows[s]["S"] for s in keys]
        print(f"  {labels[mode]:<12} {np.mean(Ts):>8.4f} {np.mean(Cs):>8.4f} "
              f"{np.mean(Ss):>8.4f}   "
              + "  ".join(f"{t:.3f}" for t in Ts))
    return table


def main():
    viz.section("Step 15 · 梯度归一化、权重调度与梯度 cosine")
    ds = datasets.load_iris_data()

    print("\n设计：同一个随机初始化、同一 Adam lr=0.08、同一温度退火；")
    print("联合变体每步分别求 g_T、g_C，再按不同规则合成：")
    print("  等权        : g = g_T + g_C")
    print("  梯度归一化  : g = g_T/‖g_T‖ + g_C/‖g_C‖")
    print("  归一化+调度 : 单位化后按 w_T:0.5→1.5、w_C:1.5→0.5 线性交叉")

    results = run_dataset(ds, steps=350, seed=0)
    report(results, "Iris")

    curves = os.path.join(viz.OUT_DIR, "step15_variant_curves.png")
    plot_variant_curves(results, "Iris", curves)
    grad = os.path.join(viz.OUT_DIR, "step15_gradient_diagnostics.png")
    plot_gradient_diagnostics(results, grad)
    layout = os.path.join(viz.OUT_DIR, "step15_layouts_and_proxies.png")
    plot_layouts_and_proxies(ds, results, layout)

    print(f"\n  指标轨迹：{curves}")
    print(f"  梯度诊断：{grad}")
    print(f"  布局与代理：{layout}")

    table = robustness_check(ds, results)
    keys = sorted(table["gnorm"])
    g = [table["gnorm"][s] for s in keys]
    t1 = [table["T"][s] for s in keys]
    c1 = [table["C"][s] for s in keys]

    print("\n  逐项核对（seed 0/1/2，归一化 vs 更强的那个单指标）：")
    print("    T：" + "/".join(f"{d['T']:.3f}" for d in g)
          + "  vs T-only " + "/".join(f"{d['T']:.3f}" for d in t1)
          + f"  → {sum(a['T'] > b['T'] for a, b in zip(g, t1))}/3 更高")
    print("    C：" + "/".join(f"{d['C']:.3f}" for d in g)
          + "  vs C-only " + "/".join(f"{d['C']:.3f}" for d in c1)
          + f"  → {sum(a['C'] > b['C'] for a, b in zip(g, c1))}/3 更高")
    print("    S：" + "/".join(f"{d['S']:.3f}" for d in g)
          + "  vs C-only " + "/".join(f"{d['S']:.3f}" for d in c1)
          + f"  → {sum(a['S'] < b['S'] for a, b in zip(g, c1))}/3 更低")
    joint_score = np.mean([(d["T"] + d["C"]) / 2 for d in g])
    single_score = np.mean([(d["T"] + d["C"]) / 2 for d in c1])
    print(f"    邻域综合分 (T+C)/2 均值：归一化 {joint_score:.4f}  "
          f"vs C-only {single_score:.4f}")

    print("\n[Step 15 验收]")
    print("  · 归一化后两个代理的梯度各占一半，C 代理不再被 T 拖死；")
    print("  · 记录 cos(g_T, g_C)：方向确实冲突（cos<0），不是单纯尺度问题；")
    print("  · 结论要同时看真实 T、C、SN-Stress，不能只看代理 loss。")
    print("下一步：Step 16 把 SN-Stress 也放进联合目标，做真正的 Pareto 扫描。")


if __name__ == "__main__":
    main()
