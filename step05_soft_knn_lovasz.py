"""Step 5 —— 邻居保持（NP）：把 0/1 的 Jaccard 变成可导的斜坡

对应讲义：§4.3、§5.3 Lovász 扩展、例 C、Q2。

三部分：
1. 手算例 C：4 个距离 [1,2,4,8]、k=2，算门槛 τ 和软 k-NN 分数 K̂；
2. 端点一致性：当分数恰好是 ±1 时，Lovász hinge 与离散 Jaccard loss 对得上；
3. 在 20 个点、两个社区的图上真的优化 NP，并对比两种门槛：
   - 论文公式：每个节点用 (d_{π_k}+d_{π_{k+1}})/2
   - 官方代码：所有节点共用常数 1.5

运行：.venv/bin/python lab/step05_soft_knn_lovasz.py
"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria, metrics, viz


def jaccard_loss(scores, labels):
    pred = scores > 0
    gt = labels > 0.5
    inter = (pred & gt).sum().float()
    union = (pred | gt).sum().float()
    return 1.0 - inter / union.clamp_min(1.0)


def plot_hand_example_move(d, d2, tau, tau2, scores, scores2):
    """画例 C 的一维示意：第 3 个距离从 4 挪到 3.5，以及 τ、K̂ 的变化。"""
    import matplotlib.pyplot as plt

    os.makedirs(viz.OUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.4, 3.2))

    # 距离数轴
    ax.axhline(0, color="#9aa4b2", lw=1.8, zorder=1)
    ax.set_xlim(0.2, 9.0)
    ax.set_ylim(-0.78, 0.95)
    ax.set_xticks([1, 2, 4, 8])
    ax.set_yticks([])
    ax.set_xlabel("到查询点的距离 d", fontsize=10)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    # 未移动的第 1、2、4 个距离
    for idx, value in enumerate(d.tolist()):
        if idx == 2:
            continue
        color = "#2f6fed" if idx < 2 else "#6b7a8f"
        ax.scatter(value, 0, s=95, c=color, zorder=3,
                   edgecolors="white", linewidths=0.8)
        ax.annotate(f"$d_{idx + 1}$ = {value:g}", (value, 0),
                    xytext=(0, -20), textcoords="offset points",
                    ha="center", fontsize=10, color=color)

    # 第 3 个点：红色空心圈 = 初始 4，绿色实心点 = 终点 3.5
    ax.scatter(d[2].item(), 0, s=250, facecolors="none",
               edgecolors="#e5484d", linewidths=2.4, zorder=4)
    ax.scatter(d2[2].item(), 0, s=130, c="#0f9d8a", zorder=5,
               edgecolors="white", linewidths=1.0)

    # 初始位置与终点位置的标注
    ax.annotate("初始位置\n$d_3$ = 4.0", xy=(d[2].item(), 0),
                xytext=(d[2].item(), 0.52), ha="center", va="bottom",
                fontsize=10, color="#e5484d", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#e5484d",
                                lw=1.0, shrinkA=2, shrinkB=8))
    ax.annotate("终点位置\n$d_3$ = 3.5", xy=(d2[2].item(), 0),
                xytext=(d2[2].item(), -0.58), ha="center", va="top",
                fontsize=10, color="#0f9d8a", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#0f9d8a",
                                lw=1.0, shrinkA=2, shrinkB=8))

    # 挪动方向
    ax.annotate("", xy=(d2[2].item(), 0.20), xytext=(d[2].item(), 0.20),
                arrowprops=dict(arrowstyle="->", color="#7c5cff",
                                lw=2.0, shrinkA=2, shrinkB=2))
    ax.text((d[2].item() + d2[2].item()) / 2, 0.30, "挪动 0.5",
            ha="center", va="bottom", fontsize=9.5, color="#7c5cff")

    # τ 与 K̂ 的数值变化
    box = (
        "$\\tau=(d_2+d_3)/2$\n"
        f"初始：(2 + 4) / 2 = {tau.item():.2f}\n"
        f"终点：(2 + 3.5) / 2 = {tau2.item():.2f}\n"
        "$\\hat K_3=\\tau-d_3$\n"
        f"初始：3.00 - 4.00 = {scores[2].item():.2f}\n"
        f"终点：2.75 - 3.50 = {scores2[2].item():.2f}"
    )
    ax.text(8.85, 0.92, box, ha="right", va="top", fontsize=8.8,
            linespacing=1.45, bbox=dict(boxstyle="round,pad=0.5",
                                        facecolor="#f7f9ff",
                                        edgecolor="#cfd8ea", linewidth=0.9))

    ax.set_title("例 C：第 3 个点的距离 $d_3$ 从 4 挪到 3.5（k=2）", fontsize=12)
    fig.tight_layout()
    path = os.path.join(viz.OUT_DIR, "step05_hand_example_move.png")
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def hand_example_c():
    viz.section("5.1 例 C：软 k-NN 门槛怎么把'是/否'变成斜坡")
    d = torch.tensor([1.0, 2.0, 4.0, 8.0])
    k = 2
    tau = (d[k - 1] + d[k]) / 2          # 第 k 近与第 k+1 近的中点
    scores = tau - d
    print(f"距离 d = {d.tolist()}，k={k}")
    print(f"第 k 近 = {d[k-1].item()}，第 k+1 近 = {d[k].item()}，τ = {tau.item()}")
    print(f"K̂ = τ - d = {scores.tolist()}")
    print(f"二值化 K = {(scores > 0).int().tolist()}")

    d2 = torch.tensor([1.0, 2.0, 3.5, 8.0])
    tau2 = (d2[k - 1] + d2[k]) / 2
    scores2 = tau2 - d2
    print(f"\n把第 3 个点从 4 挪到 3.5：τ={tau2.item():.2f}，"
          f"第 3 项从 {scores[2].item():.2f} 变成 {scores2[2].item():.2f}")
    print("→ 分数连续地靠近 0，梯度知道'再推一点就能改变邻居关系'。")
    print(f"示意图：{plot_hand_example_move(d, d2, tau, tau2, scores, scores2)}")

    # Jaccard 的两个状态
    adj = torch.tensor([1, 0, 1, 0], dtype=torch.float32)
    for tag, s in [("K=[1,1,0,0]", torch.tensor([1., 1., -1., -1.])),
                   ("第3点挤进前2: K=[1,1,1,0]", torch.tensor([1., 1., 1., -1.]))]:
        pred = (s > 0).float()
        inter = (pred * adj).sum()
        union = ((pred + adj) > 0).float().sum()
        print(f"{tag}: 交集={inter.item():.0f}，并集={union.item():.0f}，"
              f"Jaccard={inter.item()/union.item():.3f}")


def endpoint_consistency():
    viz.section("5.2 端点一致性：分数是 ±1 时，Lovász hinge = 2 × Jaccard loss")
    scores = torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, -1.0])
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    lhl = criteria.lovasz_hinge(scores, labels)
    jl = jaccard_loss(scores, labels)
    print(f"Lovász hinge = {lhl.item():.4f}")
    print(f"离散 Jaccard loss = {jl.item():.4f}")
    print(f"比值 = {(lhl / jl).item():.4f}（误差 1→0 或 2，Lovász 扩展是 2 次齐次的）")

    # 分数连续变化时，LHL 分段线性；用 autograd 看次梯度
    s = torch.tensor([0.9, 0.4, -0.3, -1.2, 0.7, -0.8], requires_grad=True)
    loss = criteria.lovasz_hinge(s, labels)
    loss.backward()
    print(f"\n实值分数下 loss={loss.item():.4f}，梯度={s.grad.tolist()}")
    print("梯度是分段常数：排序换序点不可导，但处处有次梯度，backward() 能走。")


def constant_threshold_scores(pos, k_dist=1.5):
    n = pos.shape[0]
    dist = torch.cdist(pos, pos)
    scores = k_dist - dist
    scores.fill_diagonal_(1e9)
    return scores


def run_np(gd, mode, iters=700, lr=0.3, seed=0, grad_clamp=4.0):
    torch.manual_seed(seed)
    pos = graphs.init_pos(gd.n, seed=seed).requires_grad_(True)
    opt = torch.optim.SGD([pos], lr=lr, momentum=0.9)
    k = torch.tensor([gd.G.degree(gd.i2k[i]) for i in range(gd.n)], dtype=torch.float32)
    target = gd.adj + torch.eye(gd.n)
    hist = []

    for t in range(iters):
        if mode == "paper":
            scores, _ = criteria.soft_knn_scores(pos, k, gd.adj)
        else:
            scores = constant_threshold_scores(pos)
        loss = criteria.lovasz_hinge(scores, target)
        opt.zero_grad()
        loss.backward()
        pos.grad.clamp_(-grad_clamp, grad_clamp)
        opt.step()
        if t % 20 == 0:
            hist.append(metrics.np_quality(pos, gd.adj, k))
    return pos.detach(), hist, k


def main():
    hand_example_c()
    endpoint_consistency()

    # ------------------------------------------------------------------
    # 5.3 在图上优化 NP
    # ------------------------------------------------------------------
    viz.section("5.3 在 20 个点、两个社区的图上优化邻居保持")
    gd = graphs.make_graph_data(graphs.two_communities(10, p_in=0.45, p_out=0.03, seed=3))
    degrees = [gd.G.degree(gd.i2k[i]) for i in range(gd.n)]
    print(f"n={gd.n}, m={gd.m}, 度范围=[{min(degrees)}, {max(degrees)}]")

    # 先看一个具体节点的 K̂
    pos0 = graphs.init_pos(gd.n, seed=0)
    k0 = torch.tensor(degrees, dtype=torch.float32)
    scores0, _ = criteria.soft_knn_scores(pos0, k0, gd.adj)
    i = 0
    off = scores0[0].clone()
    off[i] = -1e9
    print(f"\n节点 0：度={degrees[0]}，τ≈{off.max().item():.3f}（对角线已排除）")
    order = torch.argsort(scores0[0], descending=True)[: degrees[0] + 3]
    print("  分数最高的几个邻居：", [(int(j), round(float(scores0[0, j]), 2)) for j in order])
    print(f"  真实邻居：{[int(j) for j in torch.nonzero(gd.adj[0]).flatten()]}")

    pos_paper, hist_paper, k = run_np(gd, "paper", seed=0)
    pos_const, hist_const, _ = run_np(gd, "constant", seed=0)

    print(f"\n论文 τ 门槛：NP Jaccard {hist_paper[0]:.3f} -> {hist_paper[-1]:.3f}")
    print(f"官方常数 1.5：NP Jaccard {hist_const[0]:.3f} -> {hist_const[-1]:.3f}")
    print("官方常量门槛依赖布局尺度；论文的 τ 按每个节点自适应，通常更稳。")

    viz.plot_curves(
        {"paper τ": hist_paper, "official constant 1.5": hist_const},
        "step05_np_curve.png", ylabel="NP Jaccard（越大越好）",
        title="两种软 k-NN 门槛的优化过程",
    )
    images = [
        (gd, pos0, "初始随机布局", None),
        (gd, pos_paper, f"paper τ（NP={hist_paper[-1]:.2f}）", None),
        (gd, pos_const, f"constant 1.5（NP={hist_const[-1]:.2f}）", None),
    ]
    print("\n对比图：", viz.plot_grid(
        images, "step05_np_layouts.png", ncols=3, figsize=(15.0, 5.0),
        node_labels=[str(i) for i in range(gd.n)],
        label_inside=True, node_size=150, label_fontsize=7.5,
    ))

    viz.section("把整条梯度链串起来")
    print("X --(cdist)--> d --(排序取 τ)--> K̂ --(1 - y·K̂)--> e "
          "--(排序 + Jaccard 边际)--> LHL")
    print("每一环都能（次）求导，PyTorch 的 backward() 会自动走完。")
    print("\n诚实三点：")
    print("① 分段线性，不是处处光滑；② 排序换序点不可导；③ 代理最优 ≠ Jaccard 最优。")


if __name__ == "__main__":
    main()
