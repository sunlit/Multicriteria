"""Step 6 —— 交叉数：不可导的 0/1 几何判断，怎么变成梯度？

对应讲义：§4.4、深挖 3、Q8。

"两条线段是否相交"是几何上的硬判断：结果只有 0/1，梯度为 0。
论文的解法是训练一个小 MLP 当"可微的交叉传感器"：输入 8 个坐标，
输出交叉概率；一边用它训练自己，一边把布局推向"预测不交叉"。

本步比较三条路：
1. stress only：基线；
2. stress + 软方向代理：直接用 orient 的乘积做 sigmoid（教学简化版）；
3. stress + MLP 传感器：复现论文的做法（在线训练，每步更新 2 次）。

运行：.venv/bin/python lab/step06_crossing_surrogate.py
"""

import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria, metrics, viz


# 与模块开头三条路的说明保持一致，供控制台和图例共用
MODE_LABELS = {
    "none": "stress only：基线",
    "soft": "stress + 软方向代理",
    "mlp": "stress + MLP 传感器",
}


class CrossingDetector(nn.Module):
    """官方 utils/CrossingDetector.py 的缩小版：8 -> 64 -> 64 -> 1。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 64), nn.LayerNorm(64), nn.LeakyReLU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.LeakyReLU(),
            nn.Linear(64, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).view(-1)


def endpoint_tensor(gd, pos):
    node_idx = graphs.edge_pairs_to_nodes(gd, gd.non_incident_edge_pairs)
    return pos[node_idx]  # [P, 4, 2]


def run(gd, mode, iters=800, lr=0.3, seed=0, w_cr=0.5, grad_clamp=4.0):
    torch.manual_seed(seed)
    pos = graphs.init_pos(gd.n, seed=seed).requires_grad_(True)
    opt = torch.optim.SGD([pos], lr=lr, momentum=0.9)

    detector = CrossingDetector()
    det_opt = torch.optim.Adam(detector.parameters(), lr=0.01)
    bce = nn.BCELoss()

    log = {"iter": [], "crossings": [], "stress": [], "cam": []}

    for t in range(iters):
        endpoints = endpoint_tensor(gd, pos)
        with torch.no_grad():
            labels = criteria.endpoints_crossing_labels(endpoints)

        loss = criteria.stress(pos, gd.D, gd.W, sample=None)

        if mode == "soft":
            loss = loss + w_cr * criteria.soft_crossing_loss(endpoints)

        elif mode == "mlp":
            # (a) 先训练传感器：输入 detach，别让判别器的梯度污染布局
            x = endpoints.detach().reshape(-1, 8)
            for _ in range(2):
                pred = detector(x)
                l_det = bce(pred.clamp(1e-6, 1 - 1e-6), labels)
                det_opt.zero_grad()
                l_det.backward()
                det_opt.step()
            # (b) 再把布局推向"传感器认为不交叉"
            pred = detector(endpoints.reshape(-1, 8))
            loss = loss + w_cr * bce(pred.clamp(1e-6, 1 - 1e-6), torch.zeros_like(pred))

        opt.zero_grad()
        loss.backward()
        pos.grad.clamp_(-grad_clamp, grad_clamp)
        opt.step()

        if t % 10 == 0 or t == iters - 1:
            log["iter"].append(t)
            log["crossings"].append(metrics.crossing_quality(pos, gd))
            log["stress"].append(metrics.stress_quality(pos, gd.D, gd.W))
            log["cam"].append(metrics.cam_quality(pos, gd))

    # 最终传感器的准确率（仅 MLP）
    acc = None
    if mode == "mlp":
        with torch.no_grad():
            ep = endpoint_tensor(gd, pos)
            labels = criteria.endpoints_crossing_labels(ep)
            pred = detector(ep.reshape(-1, 8)) > 0.5
            acc = float((pred.float() == labels).float().mean())
    return pos.detach(), log, acc


def main():
    viz.section("Step 6 · 交叉数的可微代理")
    gd = graphs.make_graph_data(graphs.complete_graph(5))
    print(f"K5: n={gd.n}, m={gd.m}, 非相邻边对={gd.non_incident_edge_pairs.shape[0]}")

    # ------------------------------------------------------------------
    # 6.1 为什么不能直接反传
    # ------------------------------------------------------------------
    pos = graphs.init_pos(gd.n, seed=0).requires_grad_(True)
    ep = endpoint_tensor(gd, pos)
    labels = criteria.endpoints_crossing_labels(ep)
    print(f"\n[6.1] 精确相交判断：{int(labels.sum())}/{len(labels)} 对边相交")
    print(f"      labels.requires_grad = {labels.requires_grad}  ← 0/1，不可导")
    soft = criteria.soft_crossing_loss(ep)
    g = torch.autograd.grad(soft, pos, retain_graph=True)[0]
    print(f"      软代理 loss={soft.item():.4f}，对坐标的梯度范数={g.norm().item():.4f}  ← 有梯度")

    # ------------------------------------------------------------------
    # 6.2 三条路对比
    # ------------------------------------------------------------------
    print("\n[6.2] 各跑 800 步（stress 权重 1，crossings 权重 0.5）")
    results = {}
    for mode in ("none", "soft", "mlp"):
        pos_r, log, acc = run(gd, mode, seed=0)
        results[mode] = (pos_r, log, acc)
        q = metrics.evaluate_all(gd, pos_r)
        extra = f"，MLP 准确率={acc:.3f}" if acc is not None else ""
        print(f"{MODE_LABELS[mode]}：交叉数={q['crossings']:.0f}  "
              f"stress={q['stress']:.4f}  "
              f"CAM质量={q['crossing_angle']:.3f}{extra}")

    viz.plot_curves(
        {MODE_LABELS[mode]: list(zip(log["iter"], log["crossings"]))
         for mode, (_, log, _) in results.items()},
        "step06_crossings.png", ylabel="精确交叉数（越低越好）",
        title="交叉数随迭代的变化",
    )
    viz.plot_curves(
        {MODE_LABELS[mode]: list(zip(log["iter"], log["stress"]))
         for mode, (_, log, _) in results.items()},
        "step06_stress.png", ylabel="stress",
        title="加入交叉项对 stress 的影响",
    )

    initial = graphs.init_pos(gd.n, seed=0)
    images = [(gd, initial, "初始随机布局", criteria.crossing_edge_pairs(initial, gd))]
    for mode, (pos_r, _, _) in results.items():
        images.append((gd, pos_r, MODE_LABELS[mode],
                       criteria.crossing_edge_pairs(pos_r, gd)))
    print("\n对比图：", viz.plot_grid(
        images, "step06_layouts.png", ncols=4, figsize=(14.0, 4.2),
        node_labels=[str(i) for i in range(gd.n)],
        label_inside=True, node_size=220, label_fontsize=9,
    ))

    viz.section("论文做法的关键细节")
    print("① 传感器是'在线'训练的：不是先用合成数据预训练，而是一边画一边学；")
    print("② 每轮只更新传感器 2 步（官方代码 range(2)），够跟上布局变化；")
    print("③ 布局 loss 用 BCE(pred, 0)，即'把预测推向不交叉'；")
    print("④ 交叉稀少时，官方用 Bentley–Ottmann 先找出真实交叉再采样，避免大海捞针。")
    print("\n代理的代价：传感器有自己的误差；交叉数下降 ≠ 预测概率下降一定可信。")


if __name__ == "__main__":
    main()
