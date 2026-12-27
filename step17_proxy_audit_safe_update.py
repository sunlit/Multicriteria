"""Step 17 —— 代理忠实度审计与 safe update

前两步的风险：我们一直在优化"代理 loss"，但最终报告的是"真实指标"。
如果代理 loss 下降而真实指标不升反降，就是代理过拟合/不忠实。

本步做两件事：

1. 忠实度审计：在优化过程中同步记录代理 loss 与真实指标，
   用 Spearman 秩相关检验"代理下降是否对应真实改善"；
2. safe update：每隔若干步保存检查点，如果真实综合分变差，
   回滚到上一个检查点并降低学习率，防止代理把布局带偏。

对照实验（同一随机初始化、同一权重 S+T+C 等权）：

- baseline：不做任何防护；
- safe：开启检查点 + 回滚。

运行：../../.venv/bin/python step17_proxy_audit_safe_update.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, mvp_metrics, pqm, viz


WEIGHTS = (1.0, 1.0, 1.0)   # S+T+C 等权，与 Step 16 的平衡点一致


def _eval(ds, Y):
    return {
        "T": pqm.global_trustworthiness(ds.X, Y, ds.k),
        "C": pqm.global_continuity(ds.X, Y, ds.k),
        "S": pqm.scale_normalized_stress(ds.X, Y),
    }


def composite_score(m):
    """真实综合分：邻域越高越好，stress 越低越好。

    只用于 safe update 的"是否变差"判断，不参与梯度。
    """
    return 0.5 * (m["T"] + m["C"]) - 0.5 * m["S"]


def optimize(ds, targets, weights=WEIGHTS, steps=350, seed=0,
             eval_every=10, safe=False, safe_tol=0.001, lr_decay=0.7, lr=0.08):
    """三目标梯度归一化联合优化，可选 safe update。

    safe=True 时：
    - 每 eval_every 步记录检查点（坐标 + 优化器状态 + 真实指标）；
    - 若真实 T 或 C 下降超过 safe_tol，或综合分下降超过 safe_tol，
      则回滚到上一个检查点并 lr *= lr_decay；
    - 回滚只根据真实指标，不看代理 loss。
    """
    w_s, w_t, w_c = weights
    rng = np.random.default_rng(seed)
    pos = torch.nn.Parameter(torch.as_tensor(
        rng.normal(scale=0.8, size=(ds.n, 2)).astype(np.float32)))
    opt = torch.optim.Adam([pos], lr=lr)
    D = mvp_metrics.high_dim_distance_torch(ds.X)

    hist = {"step": [], "true_t": [], "true_c": [], "stress": [],
            "proxy_s": [], "proxy_t": [], "proxy_c": [],
            "score": [], "rollback": [], "lr": []}
    checkpoint = None
    n_rollback = 0

    for step in range(steps + 1):
        tau = max(0.2, 1.0 * (0.985 ** step))
        tau_k = max(0.15, 0.6 * (0.985 ** step))

        ls = mvp_metrics.scale_normalized_stress_torch(pos, D) if w_s > 0 else None
        lt = (mvp_metrics.soft_trustworthiness_loss(
            pos, targets, ds.k, tau_k=tau_k) if w_t > 0 else None)
        lc = (mvp_metrics.soft_continuity_loss(
            pos, targets, ds.k, tau=tau, tau_k=tau_k) if w_c > 0 else None)

        grads = []
        for loss, w in ((ls, w_s), (lt, w_t), (lc, w_c)):
            if loss is not None:
                g = torch.autograd.grad(loss, pos, retain_graph=True)[0]
                grads.append(w * g / g.norm().clamp_min(1e-8))
        grad = sum(grads)

        if step % eval_every == 0 or step == steps:
            m = _eval(ds, pos.detach().numpy())
            score = composite_score(m)
            rolled = False

            if safe:
                if checkpoint is not None:
                    # 回滚条件：T 或 C 下降超过 tol，或综合分下降超过 tol
                    t_drop = checkpoint["m"]["T"] - m["T"]
                    c_drop = checkpoint["m"]["C"] - m["C"]
                    s_drop = score - checkpoint["score"]
                    need_rollback = (t_drop > safe_tol or c_drop > safe_tol
                                     or s_drop < -safe_tol)
                else:
                    need_rollback = False

                if need_rollback:
                    # 回滚：恢复坐标与优化器状态，降低学习率
                    with torch.no_grad():
                        pos.copy_(checkpoint["pos"])
                    opt.load_state_dict(checkpoint["opt"])
                    for group in opt.param_groups:
                        group["lr"] *= lr_decay
                    n_rollback += 1
                    rolled = True
                    # 用回滚后的指标覆盖当前记录
                    m = _eval(ds, pos.detach().numpy())
                    score = composite_score(m)
                else:
                    # 保存检查点：坐标 + 优化器状态 + 真实指标 + 综合分
                    sd = opt.state_dict()
                    checkpoint = {
                        "pos": pos.detach().clone(),
                        "opt": {
                            "state": {i: {k: (v.clone() if torch.is_tensor(v) else v)
                                          for k, v in st.items()}
                                      for i, st in sd["state"].items()},
                            "param_groups": [dict(g) for g in sd["param_groups"]],
                        },
                        "m": dict(m),
                        "score": score,
                    }

            hist["step"].append(step)
            hist["true_t"].append(m["T"])
            hist["true_c"].append(m["C"])
            hist["stress"].append(m["S"])
            hist["proxy_s"].append(float(ls.detach()) if ls is not None else np.nan)
            hist["proxy_t"].append(float(lt.detach()) if lt is not None else np.nan)
            hist["proxy_c"].append(float(lc.detach()) if lc is not None else np.nan)
            hist["score"].append(score)
            hist["rollback"].append(rolled)
            hist["lr"].append(opt.param_groups[0]["lr"])

        pos.grad = grad.detach()
        torch.nn.utils.clip_grad_norm_([pos], 10.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    hist["n_rollback"] = n_rollback
    return pos.detach().numpy(), hist


# ---------------------------------------------------------------------------
# 忠实度审计
# ---------------------------------------------------------------------------

def fidelity_report(hist):
    """代理 loss 与真实指标的 Spearman 秩相关。

    期望符号：
    - proxy_t 越小越好、true_t 越大越好 → 负相关为"忠实"；
    - proxy_c 越小越好、true_c 越大越好 → 负相关为"忠实"；
    - proxy_s 与 stress 都是越小越好 → 正相关为"忠实"。
    """
    out = {}
    pairs = [("proxy_t", "true_t", -1, "T 代理 vs 真实 T"),
             ("proxy_c", "true_c", -1, "C 代理 vs 真实 C"),
             ("proxy_s", "stress", +1, "S 代理 vs 真实 S")]
    for pk, tk, sign, name in pairs:
        p = np.asarray(hist[pk], dtype=float)
        t = np.asarray(hist[tk], dtype=float)
        mask = np.isfinite(p) & np.isfinite(t)
        if mask.sum() < 3:
            out[name] = (np.nan, np.nan, False)
            continue
        rho, pval = spearmanr(p[mask], t[mask])
        out[name] = (rho, pval, np.sign(rho) == sign)
    return out


def plot_fidelity(hist, path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    specs = [("proxy_t", "true_t", "T 代理 loss", "真实 Trustworthiness"),
             ("proxy_c", "true_c", "C 代理 loss", "真实 Continuity"),
             ("proxy_s", "stress", "S 代理 loss（SN-Stress）", "真实 SN-Stress")]
    colors = viz.PALETTE
    for ax, (pk, tk, xl, yl), color in zip(axes, specs, colors):
        p = np.asarray(hist[pk], dtype=float)
        t = np.asarray(hist[tk], dtype=float)
        mask = np.isfinite(p) & np.isfinite(t)
        steps = np.asarray(hist["step"])[mask]
        sc = ax.scatter(p[mask], t[mask], c=steps, cmap="viridis",
                        s=42, edgecolors="white", linewidths=0.4)
        rho, _ = spearmanr(p[mask], t[mask])
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_title(f"Spearman ρ = {rho:+.3f}", fontsize=10)
        ax.grid(alpha=0.25)
        fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02, label="iteration")

    fig.suptitle("Step 17：代理忠实度——颜色表示迭代步，"
                 "T/C 期望负相关、S 期望正相关", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# safe update 对比图
# ---------------------------------------------------------------------------

def plot_safe_compare(hist_base, hist_safe, path):
    fig = plt.figure(figsize=(16, 8.6))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1], hspace=0.32)

    specs = [("true_t", "真实 Trustworthiness↑"),
             ("true_c", "真实 Continuity↑"),
             ("stress", "SN-Stress↓")]
    for col, (key, title) in enumerate(specs):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(hist_base["step"], hist_base[key], lw=1.9,
                color="#94a3b8", label=f"无防护（{hist_base[key][-1]:.3f}）")
        ax.plot(hist_safe["step"], hist_safe[key], lw=1.9,
                color="#2f6fed", label=f"safe update（{hist_safe[key][-1]:.3f}）")
        rb = np.asarray(hist_safe["rollback"], dtype=bool)
        if rb.any():
            ax.scatter(np.asarray(hist_safe["step"])[rb],
                       np.asarray(hist_safe[key])[rb],
                       marker="x", s=70, color="#e5484d", zorder=5,
                       label="回滚")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False, loc="best")

    # 左下：综合分
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(hist_base["step"], hist_base["score"], lw=1.9, color="#94a3b8",
            label=f"无防护（{hist_base['score'][-1]:.3f}）")
    ax.plot(hist_safe["step"], hist_safe["score"], lw=1.9, color="#2f6fed",
            label=f"safe update（{hist_safe['score'][-1]:.3f}）")
    ax.set_title("真实综合分 = (T+C)/2 − S/2（只用于回滚判断）", fontsize=10)
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    # 中下：学习率
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(hist_safe["step"], hist_safe["lr"], lw=1.9, color="#7c5cff")
    ax.set_yscale("log")
    ax.set_title(f"safe update 的学习率（每次回滚 ×0.7，共 {hist_safe['n_rollback']} 次）",
                 fontsize=10)
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.25)

    # 右下：代理 loss（safe 版）
    ax = fig.add_subplot(gs[1, 2])
    for key, color, name in (("proxy_s", "#b7791f", "S 代理"),
                             ("proxy_t", "#e5484d", "T 代理"),
                             ("proxy_c", "#0f9d8a", "C 代理")):
        ax.plot(hist_safe["step"], hist_safe[key], lw=1.6, color=color, label=name)
    ax.set_yscale("log")
    ax.set_title("safe update 下的代理 loss（对数轴）", fontsize=10)
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)

    fig.suptitle("Step 17：safe update 压力测试（Iris, T-only, lr=2.0, k=10）",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    viz.section("Step 17 · 代理忠实度审计与 safe update")
    ds = datasets.load_iris_data()
    targets = mvp_metrics.high_dim_targets(ds.X, ds.k)

    # ---------- 实验 1：正常学习率，审计代理忠实度 ----------
    print("\n[实验 1] 正常 lr=0.08，S+T+C 等权，审计代理忠实度")
    Y0, hist0 = optimize(ds, targets, safe=False, lr=0.08)
    print(f"  最终：T={hist0['true_t'][-1]:.4f} C={hist0['true_c'][-1]:.4f} "
          f"S={hist0['stress'][-1]:.4f}  综合分={hist0['score'][-1]:.4f}")
    rep0 = fidelity_report(hist0)
    for name, (rho, pval, ok) in rep0.items():
        print(f"  {name}: Spearman ρ = {rho:+.3f} (p={pval:.2e})  "
              f"{'符号符合预期' if ok else '符号异常'}")

    # ---------- 实验 2：压力测试，T-only + 极大步长 ----------
    # T 代理忠实度最弱（ρ=-0.578），最容易过拟合，用 lr=2.0 放大震荡
    print("\n[实验 2] 压力测试：T-only + lr=2.0（极大步长，强制震荡）")
    W_T = (0.0, 1.0, 0.0)
    Y_base, hist_base = optimize(ds, targets, weights=W_T, safe=False, lr=2.0)
    print(f"  无防护：T={hist_base['true_t'][-1]:.4f} C={hist_base['true_c'][-1]:.4f} "
          f"S={hist_base['stress'][-1]:.4f}  综合分={hist_base['score'][-1]:.4f}")
    Y_safe, hist_safe = optimize(ds, targets, weights=W_T, safe=True, lr=2.0,
                                 safe_tol=0.001)
    print(f"  safe  ：T={hist_safe['true_t'][-1]:.4f} C={hist_safe['true_c'][-1]:.4f} "
          f"S={hist_safe['stress'][-1]:.4f}  综合分={hist_safe['score'][-1]:.4f} "
          f"（回滚 {hist_safe['n_rollback']} 次）")

    rep_safe = fidelity_report(hist_safe)
    print("\n  压力测试下的忠实度（safe 版）：")
    for name, (rho, pval, ok) in rep_safe.items():
        print(f"    {name}: ρ = {rho:+.3f}  {'符合预期' if ok else '符号异常'}")

    fig1 = os.path.join(viz.OUT_DIR, "step17_proxy_fidelity.png")
    plot_fidelity(hist0, fig1)
    fig2 = os.path.join(viz.OUT_DIR, "step17_safe_update_compare.png")
    plot_safe_compare(hist_base, hist_safe, fig2)

    print(f"\n  忠实度散点图：{fig1}")
    print(f"  safe update 对比图（压力测试 T-only + lr=2.0）：{fig2}")

    print("\n[Step 17 验收]")
    print("  · 代理 loss 与真实指标的秩相关已量化；")
    print("  · safe update 只用真实指标判断回滚，不看代理 loss；")
    print("  · 回滚次数与学习率衰减都有记录，可复现。")
    print("下一步：Step 18 轻量 metric-gaming 审计。")


if __name__ == "__main__":
    main()
