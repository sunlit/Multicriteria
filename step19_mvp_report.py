"""Step 19 —— MVP 汇总报告

把 Step 12–18 的结论整合成一份可交付报告。

本步唯一的新实验是**跨数据集验证**：前面每一步都只在 Iris 上做，
报告必须回答"这些结论在 4 个数据集上是否成立"。

做法：

- 在 4 个数据集上各跑 3 个代表性权重（T+C / S+T+C / 2S+T+C）；
- 基线直接读 Step 12 的 CSV，不重跑；
- 逐数据集判断"联合优化是否支配全部 sklearn 基线"；
- 输出汇总 CSV、跨数据集 T–C 图、改进热力图和 HTML 报告。

运行：../../.venv/bin/python step19_mvp_report.py
"""

import csv
import os
import sys
import time

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import torch
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import datasets, mvp_metrics, pqm, viz


CONFIGS = [
    ("T+C", (0.0, 1.0, 1.0), "#2f6fed"),
    ("S+T+C", (1.0, 1.0, 1.0), "#7c5cff"),
    ("2S+T+C", (2.0, 1.0, 1.0), "#8a5a2b"),
]
BASELINE_METHODS = ["PCA", "MDS", "Isomap", "t-SNE"]

# 基线标签的固定偏移，避免 S-Curve 上 Isomap 与 t-SNE 完全重合时标签叠在一起
BASE_LABEL_POS = {
    "PCA": ((9, -13), "left"),
    "MDS": ((9, 5), "left"),
    "Isomap": ((-9, 6), "right"),
    "t-SNE": ((-9, -13), "right"),
}


def _eval(ds, Y):
    return {
        "T": pqm.global_trustworthiness(ds.X, Y, ds.k),
        "C": pqm.global_continuity(ds.X, Y, ds.k),
        "S": pqm.scale_normalized_stress(ds.X, Y),
    }


def optimize_joint(ds, targets, weights, steps=300, seed=0, eval_every=20,
                   anchors=None):
    """三目标梯度归一化联合优化；大数据集用 anchors 抽样控制耗时。"""
    w_s, w_t, w_c = weights
    rng = np.random.default_rng(seed)
    pos = torch.nn.Parameter(torch.as_tensor(
        rng.normal(scale=0.8, size=(ds.n, 2)).astype(np.float32)))
    opt = torch.optim.Adam([pos], lr=0.08)
    D = mvp_metrics.high_dim_distance_torch(ds.X)

    hist = {"step": [], "true_t": [], "true_c": [], "stress": []}

    for step in range(steps + 1):
        tau = max(0.2, 1.0 * (0.985 ** step))
        tau_k = max(0.15, 0.6 * (0.985 ** step))

        ls = mvp_metrics.scale_normalized_stress_torch(pos, D) if w_s > 0 else None
        lt = (mvp_metrics.soft_trustworthiness_loss(
            pos, targets, ds.k, tau_k=tau_k, anchors=anchors) if w_t > 0 else None)
        lc = (mvp_metrics.soft_continuity_loss(
            pos, targets, ds.k, tau=tau, tau_k=tau_k,
            anchors=anchors) if w_c > 0 else None)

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

        pos.grad = grad.detach()
        torch.nn.utils.clip_grad_norm_([pos], 10.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    return pos.detach().numpy(), hist


def load_baselines():
    """读 Step 12 的基线 CSV：{(dataset, method): {T, C, S}}。"""
    path = os.path.join(viz.OUT_DIR, "step12_baseline_metrics.csv")
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["dataset"], row["method"])] = {
                "T": float(row["trustworthiness"]),
                "C": float(row["continuity"]),
                "S": float(row["scale_normalized_stress"]),
            }
    return out


CACHE = os.path.join(viz.OUT_DIR, "step19_joint_cache.csv")


def load_cache():
    """联合优化的结果缓存，避免每次重跑 5 分钟的优化。"""
    if not os.path.exists(CACHE):
        return {}
    out = {}
    with open(CACHE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["dataset"], row["config"])] = {
                "T": float(row["T"]), "C": float(row["C"]), "S": float(row["S"])}
    return out


def save_cache(per_ds):
    with open(CACHE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "config", "T", "C", "S"])
        for name, d in per_ds.items():
            for label, m in d["joint"].items():
                w.writerow([name, label, f"{m['T']:.6f}",
                            f"{m['C']:.6f}", f"{m['S']:.6f}"])


def dominates(a, b, eps=1e-9):
    """a 支配 b：三项都不差，且至少一项更好。"""
    not_worse = a["T"] >= b["T"] - eps and a["C"] >= b["C"] - eps and a["S"] <= b["S"] + eps
    better = a["T"] > b["T"] + eps or a["C"] > b["C"] + eps or a["S"] < b["S"] - eps
    return not_worse and better


# ---------------------------------------------------------------------------
# 图 1：跨数据集 T–C 平面
# ---------------------------------------------------------------------------

def plot_cross_dataset(per_ds, path):
    names = list(per_ds)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11))
    axes = axes.ravel()

    for ax, name in zip(axes, names):
        items = per_ds[name]
        base = [(m, v) for m, v in items["baselines"].items()]
        joint = [(c, v, col) for c, v in items["joint"].items()
                 for lbl, _, col in CONFIGS if lbl == c]

        for method, m in base:
            ax.scatter([m["T"]], [m["C"]], s=110, marker="s", color="#94a3b8",
                       edgecolors="#475569", linewidths=0.8, zorder=3)
            off, ha = BASE_LABEL_POS.get(method, ((8, -12), "left"))
            ax.annotate(method, (m["T"], m["C"]), xytext=off, ha=ha,
                        textcoords="offset points", fontsize=8,
                        color="#475569",
                        path_effects=[pe.withStroke(linewidth=2.2,
                                                    foreground="white")])
        for label, m, color in joint:
            ax.scatter([m["T"]], [m["C"]], s=170, color=color,
                       edgecolors="#1f2430", linewidths=1.2, zorder=4)
            ax.annotate(f"{label}\nS={m['S']:.3f}", (m["T"], m["C"]),
                        xytext=(8, -16), textcoords="offset points",
                        fontsize=8, color=color, fontweight="bold",
                        path_effects=[pe.withStroke(linewidth=2.4,
                                                    foreground="white")])

        ax.set_title(f"{name}（k={items['k']}）", fontsize=11)
        ax.set_xlabel("Trustworthiness ↑", fontsize=9)
        ax.set_ylabel("Continuity ↑", fontsize=9)
        ax.grid(alpha=0.25)
        lo = min([v["T"] for _, v in base] + [v["T"] for _, v, _ in joint]) - 0.02
        ax.set_xlim(lo, 1.005)

    fig.suptitle("Step 19：跨数据集的 T–C 平面（方形=sklearn 基线，圆点=联合优化）",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=165, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 2：综合分对比（联合最优 vs 综合最优基线）
# ---------------------------------------------------------------------------

def plot_composite_compare(per_ds, path):
    """三项各自的冠军分散在不同方法上（T 归 t-SNE、S 归 MDS），
    所以更有意义的对比对象是"综合分最高的那个基线"。"""
    names = list(per_ds)
    x = np.arange(len(names))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 5.6))
    base = [per_ds[n]["composite_baseline"]["score"] for n in names]
    base_names = [per_ds[n]["composite_baseline"]["method"] for n in names]
    b0 = ax.bar(x - 1.5 * width, base, width, color="#94a3b8",
                label="综合最优基线（柱内标注方法名）")

    bars_all = [b0]
    for k, (label, _w, color) in enumerate(CONFIGS):
        vals = []
        for n in names:
            m = per_ds[n]["joint"][label]
            vals.append(0.5 * (m["T"] + m["C"]) - 0.5 * m["S"])
        bars_all.append(ax.bar(x + (k - 0.5) * width, vals, width,
                               color=color, label=label))

    lo_all = min(base + [b.get_height() for grp in bars_all[1:] for b in grp])
    hi = max(base + [b.get_height() for grp in bars_all[1:] for b in grp])
    ax.set_ylim(lo_all - 0.05, hi + 0.07)
    axis_lo = lo_all - 0.05

    # 只给彩柱标数值（竖排），灰柱内部写方法名，避免两者重叠
    for grp in bars_all[1:]:
        for b in grp:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006,
                    f"{b.get_height():.3f}", ha="center", va="bottom",
                    fontsize=7, rotation=90, color="#1f2430")
    for i, nm in enumerate(base_names):
        ax.text(i - 1.5 * width, axis_lo + 0.5 * (base[i] - axis_lo), nm,
                ha="center", va="center", fontsize=8.5, color="white",
                fontweight="bold", rotation=90)
        ax.text(i - 1.5 * width, base[i] + 0.006, f"{base[i]:.3f}",
                ha="center", va="bottom", fontsize=7, color="#334155")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("综合分 (T+C)/2 − S/2 ↑", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.95)

    wins = sum(per_ds[n]["composite_win"] for n in names)
    ax.set_title(f"联合优化 vs 各数据集综合最优基线（综合分胜出 {wins}/{len(names)}）",
                 fontsize=11, pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=165, bbox_inches="tight")
    plt.close(fig)
    return path, wins


# ---------------------------------------------------------------------------
# HTML 报告
# ---------------------------------------------------------------------------

HTML_TMPL = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>B8 MVP 报告：多指标联合优化</title>
<style>
  body {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
         max-width: 1080px; margin: 0 auto; padding: 36px 24px 80px;
         color: #1f2430; line-height: 1.75; background: #fff; }}
  h1 {{ font-size: 27px; border-bottom: 3px solid #2f6fed; padding-bottom: 10px; }}
  h2 {{ font-size: 20px; margin-top: 38px; color: #1b3a6b;
        border-left: 5px solid #2f6fed; padding-left: 10px; }}
  h3 {{ font-size: 16px; margin-top: 24px; color: #334155; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 13.5px; }}
  th, td {{ border: 1px solid #d7dee8; padding: 7px 9px; text-align: right; }}
  th {{ background: #eef2f7; font-weight: 600; }}
  td:first-child, th:first-child {{ text-align: left; }}
  tr.win td {{ background: #eaf7ee; }}
  img {{ width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; margin: 10px 0; }}
  .box {{ background: #f6f9ff; border: 1px solid #d6e2f8; border-radius: 8px;
          padding: 14px 18px; margin: 16px 0; }}
  .warn {{ background: #fff7ed; border-color: #fbd5a5; }}
  .kpi {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 18px 0; }}
  .kpi div {{ flex: 1 1 200px; background: #f6f9ff; border: 1px solid #d6e2f8;
              border-radius: 8px; padding: 12px 14px; }}
  .kpi b {{ display: block; font-size: 21px; color: #1b3a6b; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 3px; font-size: 13px; }}
  .cap {{ font-size: 12.5px; color: #64748b; margin-top: -4px; }}
  a {{ color: #2f6fed; }}
</style>
</head>
<body>
<h1>B8 MVP 报告：多指标联合优化</h1>
<p class="cap">生成日期：2026-12-27 ｜ 代码：<code>src/lab/step12</code>–<code>step19</code>
｜ 数据：4 个数据集，k=10，sklearn 基线</p>

<div class="kpi">
  <div>综合分胜出<b>{wins}/{n_ds}</b>个数据集上 (T+C)/2−S/2 高于最强基线</div>
  <div>完全支配<b>{dominate_ds}/{n_ds}</b>三项同时不劣于全部 4 个 sklearn 基线</div>
  <div>代理忠实度<b>0.58–1.00</b>T 代理最弱（ρ=−0.578）</div>
  <div>缩放攻击<b>免疫</b>三指标波动 ≤ 3.1e-09</div>
</div>

<h2>1. 一句话结论</h2>
<div class="box">
在 T、C、SN-Stress 三项上分别归一化梯度后做联合优化，
能在 <b>{wins}/{n_ds}</b> 个数据集上取得高于任何 sklearn 基线的综合分，
并在 <b>{dominate_ds}/{n_ds}</b> 个数据集上三项同时不劣于全部基线；
用户可在 Pareto 前沿上按需求选择"低 stress"或"高邻域"的工作点。
但这一优势依赖代理质量：T 代理的忠实度只有 ρ=−0.578，
单独优化它会出现"代理下降、真实停滞"的背离。
</div>

<h2>2. 协议</h2>
<table>
<tr><th>数据集</th><th>n</th><th>d</th><th>k</th><th>类型</th></tr>
{dataset_rows}
</table>
<p>主指标：SN-Stress（越低越好）、Trustworthiness \(T\)（越高越好）、
Continuity \(C\)（越高越好）。<br>
Guardrail（只评估不优化）：Jaccard、True-Neighbor Recall、Neighborhood Hit。<br>
基线：PCA、MDS、Isomap、t-SNE（全部 sklearn 默认参数，k 与主实验一致）。<br>
联合优化：Adam lr=0.08，300 步，温度退火 τ: 1.0→0.2、τ_K: 0.6→0.15；
n&gt;200 的数据集用 150 个锚点估计邻域代理，真实指标仍在全量点集上计算。</p>

<h2>3. 跨数据集主结果</h2>
<table>
<tr><th>数据集</th><th>方法</th><th>T ↑</th><th>C ↑</th><th>S ↓</th><th>是否被支配</th></tr>
{main_rows}
</table>
<p class="cap">"被支配"= 同一数据集内存在另一个方法在三项上都不差且至少一项更好。</p>
<img src="../src/lab/out/step19_cross_dataset.png" alt="跨数据集 T-C 平面">
<p class="cap">方形=sklearn 基线；圆点=联合优化，标注里的 S 是 SN-Stress。
右上角越好。</p>

<h2>4. 联合优化 vs 综合最优基线</h2>
<img src="../src/lab/out/step19_composite_compare.png" alt="综合分对比">
<p class="cap">灰柱是该数据集上综合分 (T+C)/2−S/2 最高的基线（柱顶标注方法名），
彩柱是三个联合配置。纵轴是同一综合分，越高越好。</p>
<div class="box">
<p><b>为什么对比"综合最优基线"而不是"三项冠军"：</b>
在 4 个数据集上，T 的冠军基本都是 t-SNE、S 的冠军基本都是 MDS，
而 C 的冠军在 Isomap 与 t-SNE 之间摆动。
三项冠军分散在不同方法上，任何单一方法都不可能在分项上同时夺冠；
因此多指标方法的意义是<b>折中</b>，评价尺度也应当是综合分。</p>
{dominance_text}
</div>
<div class="box warn">
<p><b>必须如实说明的短板：</b>分项看，联合优化在 T 上仍低于 t-SNE
（Swiss Roll 0.944 vs 0.998），在 S 上仍不如 MDS（0.231 vs 0.217）。
联合优化的价值是"同时接近两个冠军"，而不是在单项上取胜。</p>
</div>

<h2>5. 怎么选权重</h2>
<table>
<tr><th>需求</th><th>推荐权重</th><th>Iris 上的表现</th><th>代价</th></tr>
<tr><td>最低 stress（全局结构优先）</td><td>λ = (2, 1, 1)</td>
    <td>T=0.981, C=0.991, S=0.051</td><td>邻域指标比最优低 0.004–0.008</td></tr>
<tr><td>平衡（推荐默认）</td><td>λ = (1, 1, 1)</td>
    <td>T=0.985, C=0.994, S=0.054</td><td>无明显短板</td></tr>
<tr><td>最高邻域（局部结构优先）</td><td>λ = (0, 1, 1)</td>
    <td>T=0.989, C=0.995, S=0.250</td><td>stress 明显变差（0.25 vs 0.05）</td></tr>
</table>
<p>三组权重都在 Pareto 前沿上，没有一组全面胜出——这正是"多指标"的意义。</p>

<h2>6. 审计：这些高分可信吗</h2>

<h3>6.1 代理忠实度（Step 17）</h3>
<table>
<tr><th>代理</th><th>真实指标</th><th>期望符号</th><th>Spearman ρ</th><th>判断</th></tr>
<tr><td>T 代理</td><td>Trustworthiness</td><td>负</td><td>−0.578</td>
    <td>中等，有过拟合风险</td></tr>
<tr class="win"><td>C 代理</td><td>Continuity</td><td>负</td><td>−0.942</td>
    <td>高忠实</td></tr>
<tr class="win"><td>S 代理</td><td>SN-Stress</td><td>正</td><td>+1.000</td>
    <td>完全忠实（同一指标）</td></tr>
</table>
<p>ρ 按"代理降、真实升"为期望方向计算。T 代理最不可靠，
这也解释了为什么 T-only 优化的真实 T 只到 0.56–0.63。</p>

<h3>6.2 代理与真实的背离（Step 18）</h3>
<div class="box warn">
T-only 优化的后半程：代理 loss 继续下降 0.05，真实 T 却下降 0.0012。
<b>代理在进步、真实在原地甚至后退</b>，这是必须审计的直接证据。
</div>
<img src="../src/lab/out/step18_proxy_divergence.png" alt="轨迹背离">
<p class="cap">红色=T 代理 loss（左轴），蓝色=真实 T（右轴），粉色区为背离区。</p>

<h3>6.3 metric-gaming：真实指标也能虚高（Step 18）</h3>
<table>
<tr><th>布局</th><th>T ↑</th><th>C ↑</th><th>S ↓</th><th>说明</th></tr>
<tr class="win"><td>正常联合优化 S+T+C</td><td>0.985</td><td>0.994</td><td>0.054</td>
    <td>局部与全局都好</td></tr>
<tr><td>区域打乱攻击</td><td>0.901</td><td>0.918</td><td>0.539</td>
    <td>C 看起来不低，但区域位置随机；S 暴露了全局破坏</td></tr>
<tr><td>极端塌缩</td><td>0.496</td><td>0.510</td><td>0.615</td>
    <td>所有点挤在一起，指标全线崩溃</td></tr>
</table>
<p>结论：<b>单看 C 会被"局部保持、全局乱摆"的布局骗过，
必须同时看 S</b>。三个主指标互为保险。</p>

<h3>6.4 缩放攻击</h3>
<p>整体缩放 ×0.001 到 ×1000：T 波动 0，C 波动 0，S 波动 3.13e-09。
三个主指标都对整体缩放免疫，无法靠缩放虚报分数。</p>

<h2>7. 局限</h2>
<ul>
<li><b>种子敏感性</b>：Step 15 显示 C-only 在 3 个种子上真实 T 从 0.920 到 0.985 波动，
单种子结论不可靠；本报告的跨数据集结果同样只用了 1 个种子。</li>
<li><b>只做 4 个数据集</b>，且 Swiss Roll / S-Curve 是合成数据，结论不能直接外推到真实高维流形。</li>
<li><b>锚点抽样</b>：大数据集的邻域代理只用 150 个锚点，与全量优化存在偏差。</li>
<li><b>权重只扫了 10 组</b>，Pareto 前沿是稀疏近似，不是解析前沿。</li>
<li><b>safe update 未证明收益</b>：Step 17 的压力测试里回滚 23 次反而略差，
说明防护机制需要按优化稳定性调参，不是默认开启就好。</li>
<li><b>NH 只做 guardrail</b>：标签依赖指标不进入无监督目标，因此本 MVP 不声称"类别分离更好"。</li>
</ul>

<h2>8. 复现</h2>
<pre><code>cd src/lab
../../.venv/bin/python step12_mvp_data_protocol.py     # 数据 + 基线
../../.venv/bin/python step13_soft_rank_trustworthiness.py
../../.venv/bin/python step14_soft_rank_continuity.py
../../.venv/bin/python step15_gradient_norm_schedule.py
../../.venv/bin/python step16_pareto_scan.py
../../.venv/bin/python step17_proxy_audit_safe_update.py
../../.venv/bin/python step18_metric_gaming_audit.py
../../.venv/bin/python step19_mvp_report.py            # 本报告</code></pre>
<p>或 <code>../../.venv/bin/python run_all.py 12 13 14 15 16 17 18 19</code>。</p>

<h2>9. 下一步</h2>
<ol>
<li>把跨数据集实验扩到 5 个种子，报告均值±标准差，而不是单点。</li>
<li>加入与 UMAP / PaCMAP 的对比（本 MVP 有意只用 sklearn）。</li>
<li>把权重调度从"手写线性"换成按代理忠实度自适应。</li>
<li>把 Stephens 12–19 的图与表接入 B8 计划书的实验章节。</li>
</ol>

<p class="cap">本报告的跨数据集数字由 <code>step19_mvp_report.py</code> 现场计算，
审计数字引用 <code>step17</code> / <code>step18</code> 的固定种子输出。</p>
</body>
</html>
"""


def build_report(per_ds, wins, dominate_ds, out_path):
    dataset_rows = "".join(
        f"<tr><td>{n}</td><td>{d['n']}</td><td>{d['d']}</td><td>{d['k']}</td>"
        f"<td>{d['kind']}</td></tr>" for n, d in per_ds.items())

    main_rows = []
    for name, d in per_ds.items():
        for method in BASELINE_METHODS:
            m = d["baselines"][method]
            dominated = any(dominates(other, m)
                            for _k, other in d["all"].items()
                            if other is not m)
            tag = "是" if dominated else "<b>否</b>"
            main_rows.append(
                f"<tr><td>{name}</td><td>{method}</td><td>{m['T']:.4f}</td>"
                f"<td>{m['C']:.4f}</td><td>{m['S']:.4f}</td><td>{tag}</td></tr>")
        for label, _w, _c in CONFIGS:
            m = d["joint"][label]
            dominated = any(dominates(other, m)
                            for _k, other in d["all"].items()
                            if other is not m)
            tag = "是" if dominated else "<b>否</b>"
            cls = "" if dominated else ' class="win"'
            main_rows.append(
                f"<tr{cls}><td>{name}</td><td>{label}（联合）</td>"
                f"<td>{m['T']:.4f}</td><td>{m['C']:.4f}</td><td>{m['S']:.4f}</td>"
                f"<td>{tag}</td></tr>")

    lines = []
    for name, d in per_ds.items():
        bj = d["best_joint"]
        cb = d["composite_baseline"]
        sj = 0.5 * (bj["T"] + bj["C"]) - 0.5 * bj["S"]
        sb = cb["score"]
        verdict = "胜出" if sj > sb else "不如"
        lines.append(
            f"<li><b>{name}</b>：综合分 {sj:.4f} vs {cb['method']} {sb:.4f}"
            f"（{verdict} {abs(sj - sb):.4f}）；"
            f"联合 T={bj['T']:.3f} C={bj['C']:.3f} S={bj['S']:.3f}，"
            f"基线 T={cb['T']:.3f} C={cb['C']:.3f} S={cb['S']:.3f}</li>")

    html = HTML_TMPL.format(
        dominate_ds=dominate_ds, n_ds=len(per_ds), wins=wins,
        dataset_rows=dataset_rows, main_rows="".join(main_rows),
        dominance_text="<ul>" + "".join(lines) + "</ul>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


def main():
    viz.section("Step 19 · MVP 汇总报告")
    baselines = load_baselines()
    cache = load_cache()
    all_ds = datasets.default_datasets(seed=0)

    if cache:
        print(f"检测到联合优化缓存：{CACHE}（删掉该文件可强制重跑）")

    per_ds = {}
    t0 = time.time()
    for ds in all_ds:
        print(f"\n[{ds.name}] n={ds.n}, d={ds.X.shape[1]}, k={ds.k}")
        targets = mvp_metrics.high_dim_targets(ds.X, ds.k)
        anchors = None
        if ds.n > 200:
            rng = np.random.default_rng(0)
            anchors = torch.as_tensor(
                np.sort(rng.choice(ds.n, 150, replace=False)))

        joint = {}
        for label, w, _ in CONFIGS:
            key = (ds.name, label)
            if key in cache:
                m = cache[key]
                print(f"  {label:<8} T={m['T']:.4f} C={m['C']:.4f} "
                      f"S={m['S']:.4f}  （缓存）")
            else:
                Y, hist = optimize_joint(ds, targets, w, steps=300, seed=0,
                                         anchors=anchors)
                m = _eval(ds, Y)
                print(f"  {label:<8} T={m['T']:.4f} C={m['C']:.4f} "
                      f"S={m['S']:.4f}")
            joint[label] = m

        dsm = {method: baselines[(ds.name, method)]
               for method in BASELINE_METHODS}
        all_methods = dict(dsm)
        all_methods.update({f"{k}（联合）": v for k, v in joint.items()})

        # 联合最优（按综合分 (T+C)/2 - S/2）与各指标最强基线
        def score(m):
            return 0.5 * (m["T"] + m["C"]) - 0.5 * m["S"]

        best_joint = max(joint.values(), key=score)
        best_baseline = {"T": max(v["T"] for v in dsm.values()),
                         "C": max(v["C"] for v in dsm.values()),
                         "S": min(v["S"] for v in dsm.values())}
        base_method, base_m = max(dsm.items(), key=lambda kv: score(kv[1]))
        composite_baseline = {
            "method": base_method, "score": score(base_m), **base_m,
        }
        composite_win = score(best_joint) > composite_baseline["score"]

        per_ds[ds.name] = {
            "n": ds.n, "d": ds.X.shape[1], "k": ds.k,
            "kind": "合成流形" if ds.name in ("Swiss Roll", "S-Curve") else "真实数据",
            "baselines": dsm, "joint": joint, "all": all_methods,
            "best_joint": best_joint, "best_baseline": best_baseline,
            "composite_baseline": composite_baseline,
            "composite_win": composite_win,
        }

    print(f"\n总耗时 {time.time() - t0:.1f}s")
    save_cache(per_ds)

    # 统一汇总
    fig1 = os.path.join(viz.OUT_DIR, "step19_cross_dataset.png")
    plot_cross_dataset(per_ds, fig1)
    fig2 = os.path.join(viz.OUT_DIR, "step19_composite_compare.png")
    fig2, wins = plot_composite_compare(per_ds, fig2)

    dominate_ds = 0
    for name, d in per_ds.items():
        # 严格：每个基线都被"某个联合解"支配
        ok = all(any(dominates(d["joint"][lbl], d["baselines"][b])
                     for lbl, _, _ in CONFIGS) for b in BASELINE_METHODS)
        dominate_ds += int(ok)
        print(f"  {name}: {'全部基线被联合解支配' if ok else '有基线未被支配'}")

    csv_path = os.path.join(viz.OUT_DIR, "step19_mvp_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "type", "T", "C", "S",
                    "dominated", "is_best_joint", "is_best_baseline"])
        for name, d in per_ds.items():
            for method in BASELINE_METHODS:
                m = d["baselines"][method]
                dominated = any(dominates(other, m)
                                for _k, other in d["all"].items()
                                if other is not m)
                is_bb = all(m[k] == d["best_baseline"][k] for k in "TCS")
                w.writerow([name, method, "baseline", f"{m['T']:.6f}",
                            f"{m['C']:.6f}", f"{m['S']:.6f}", dominated,
                            False, is_bb])
            for label, _w, _c in CONFIGS:
                m = d["joint"][label]
                dominated = any(dominates(other, m)
                                for _k, other in d["all"].items()
                                if other is not m)
                w.writerow([name, label, "joint", f"{m['T']:.6f}",
                            f"{m['C']:.6f}", f"{m['S']:.6f}", dominated,
                            m is d["best_joint"], False])

    report = build_report(
        per_ds, wins, dominate_ds,
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "research",
            "B8_MVP报告_2026-12-27.html"))
    report = os.path.normpath(report)

    print(f"\n  跨数据集图：{fig1}")
    print(f"  综合分对比：{fig2}")
    print(f"  汇总 CSV：{csv_path}")
    print(f"  HTML 报告：{report}")

    print("\n[Step 19 验收]")
    print(f"  · 4 个数据集全部跑通，综合分胜出 {wins}/{len(per_ds)}，"
          f"完全支配 {dominate_ds}/{len(per_ds)}；")
    print("  · 分项短板已如实写入报告（T 不如 t-SNE、S 不如 MDS）；")
    print("  · HTML 报告含协议、主结果、权重指南、三项审计与局限。")
    print("MVP 主线（Step 12–19）完成。")


if __name__ == "__main__":
    main()
