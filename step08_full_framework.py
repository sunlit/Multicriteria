"""Step 8 —— 拼出完整框架：Criterion + SGD2 + 采样器 + 调度 + 退火

对应讲义：§3.3 Algorithm 1、§3.4 准则表、§5.4 运行时间。

到这一步，前面的零件已经齐了。本步把它们组装成一个和官方 gd2.py 同构的
小框架：

    Criterion(name, weight, sample_size, sampler, loss_fn)
    SGD2.optimize(criteria, iters, ...)

每个准则自己决定"吃什么样本"：点对 / 边 / 子图 / 点子集。
优化器只负责：加权求和 → backward → clamp → step → 学习率退火。

跑三组实验：
1. 6x10 网格：ST + IL + VR + NP 四项联合；
2. 63 节点二叉树：ST + NP；
3. 规模实验：16 → 1024 个点，测每步耗时，双对数图看斜率。

运行：.venv/bin/python lab/step08_full_framework.py
"""

import math
import os
import sys
import time
from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria, metrics, viz


# ---------------------------------------------------------------------------
# 8.1 统一接口：一个准则 = 采样器 + loss + 权重
# ---------------------------------------------------------------------------

@dataclass
class Criterion:
    name: str
    weight: object            # float 或 callable(t) -> float
    sample_size: int
    sampler: object           # (gd, m, rng) -> sample
    loss_fn: object           # (gd, pos, sample) -> tensor

    def current_weight(self, t):
        return self.weight(t) if callable(self.weight) else self.weight

    def loss(self, gd, pos, rng):
        sample = self.sampler(gd, self.sample_size, rng)
        return self.loss_fn(gd, pos, sample)


def smooth_step(t, t0, t1, w0, w1):
    if t <= t0:
        return w0
    if t >= t1:
        return w1
    x = (t - t0) / (t1 - t0)
    return w0 + (w1 - w0) * (3 * x ** 2 - 2 * x ** 3)


# ---- 采样器 ---------------------------------------------------------------

def sampler_pairs(gd, m, rng):
    return graphs.sample_pairs(gd, m, rng)


def sampler_edges(gd, m, rng):
    idx = graphs.sample_edge_indices(gd, m, rng)
    return gd.edge_index[torch.from_numpy(idx)]


def sampler_subgraph(gd, n_roots, rng, depth=2, neg_rate=0.5):
    """采 1-2 跳子图：NP 的 π_k 依赖 i 到所有点的距离，不能只抽点对。"""
    chosen = set()
    roots = rng.choice(gd.n, size=min(n_roots, gd.n), replace=False)
    for r in roots:
        tree = nx.bfs_tree(gd.G, gd.i2k[int(r)], depth_limit=depth)
        chosen.update(gd.k2i[v] for v in tree.nodes)
    n_neg = int(neg_rate * len(chosen))
    chosen.update(rng.integers(0, gd.n, size=n_neg).tolist())
    return sorted(chosen)


# ---- loss -----------------------------------------------------------------

def loss_stress(gd, pos, sample):
    return criteria.stress(pos, gd.D, gd.W, sample=sample)


def loss_il(gd, pos, sample):
    return criteria.ideal_edge_length(pos, gd.edge_index, sample=sample)


def loss_vr(gd, pos, sample):
    return criteria.vertex_resolution(pos, sample, target=1 / math.sqrt(gd.n))


def loss_np(gd, pos, idx):
    """在子图上算软 k-NN + Lovász hinge；k 用子图里的度。"""
    if len(idx) < 4:
        return pos.sum() * 0.0
    sub = pos[idx]
    adj = gd.adj[idx][:, idx]
    k = adj.sum(dim=1)
    scores, target = criteria.soft_knn_scores(sub, k, adj)
    return criteria.lovasz_hinge(scores, target)


# ---------------------------------------------------------------------------
# 8.2 优化器：Algorithm 1 的简化版
# ---------------------------------------------------------------------------

class SGD2:
    def __init__(self, gd, lr=0.5, momentum=0.9, grad_clamp=4.0, seed=0):
        self.gd = gd
        self.pos = graphs.init_pos(gd.n, seed=seed).requires_grad_(True)
        self.opt = torch.optim.SGD([self.pos], lr=lr, momentum=momentum)
        self.rng = np.random.default_rng(seed)
        self.grad_clamp = grad_clamp
        self.loss_curve = []

    def run(self, criteria_list, iters=1500, log_every=50,
            patience=200, factor=0.7, min_lr=1e-4):
        s = 0.5 ** (1 / 100)  # EMA：100 步前的权重减半
        ema = None
        best = float("inf")
        wait = 0
        history = {c.name: [] for c in criteria_list}
        history["total"] = []

        for t in range(iters):
            total = self.pos.sum() * 0.0
            for c in criteria_list:
                w = c.current_weight(t)
                if w == 0:
                    continue
                l = c.loss(self.gd, self.pos, self.rng)
                total = total + w * l
                if t % log_every == 0:
                    history[c.name].append(float(l.detach()))
            self.opt.zero_grad()
            total.backward()
            self.pos.grad.clamp_(-self.grad_clamp, self.grad_clamp)
            self.opt.step()

            ema = float(total.detach()) if ema is None else s * ema + (1 - s) * float(total.detach())
            if t % log_every == 0:
                history["total"].append(ema)
            if ema < best - 1e-6:
                best = ema
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    for g in self.opt.param_groups:
                        g["lr"] = max(g["lr"] * factor, min_lr)
                    wait = 0
        return self.pos.detach(), history, history["total"]


def main():
    viz.section("Step 8 · 组装完整框架")

    # ------------------------------------------------------------------
    # 8.3 6x10 网格：四项联合
    # ------------------------------------------------------------------
    print("[8.3] 6x10 网格：ST + IL + VR + NP")
    gd = graphs.make_graph_data(graphs.grid_graph(6, 10))
    crit = [
        Criterion("stress", 1.0, 32, sampler_pairs, loss_stress),
        Criterion("ideal_edge_length", 0.05, 32, sampler_edges, loss_il),
        Criterion("vertex_resolution", 0.5, 256, sampler_pairs, loss_vr),
        Criterion("neighborhood_preservation", 0.5, 8, sampler_subgraph, loss_np),
    ]
    model = SGD2(gd, lr=0.5, seed=0)
    t0 = time.perf_counter()
    pos, hist, total_hist = model.run(crit, iters=1500, log_every=25)
    print(f"  1500 步用时 {time.perf_counter()-t0:.1f}s，"
          f"最终 total EMA={total_hist[-1]:.4f}")
    q = metrics.evaluate_all(gd, pos)
    print("  " + metrics.format_metrics(q))
    print("  → stress/IL/NP 都不错；AR、ANR 没在这次的目标里，所以不保证。")

    viz.plot_curves(
        {name: h for name, h in hist.items() if name != "total"},
        "step08_grid_losses.png", ylabel="各自的 loss（未加权，量纲不同）",
        title="6x10 网格：四项联合优化", logy=True,
    )
    viz.plot_curves({"total EMA": total_hist}, "step08_grid_total.png",
                    ylabel="加权和（EMA）", title="总 loss 与学习率退火")
    print("  布局图：", viz.save_layout(gd, pos, "step08_grid_layout.png",
                                      f"四项联合（stress={q['stress']:.3f}）"))

    # ------------------------------------------------------------------
    # 8.4 63 节点二叉树：ST + NP
    # ------------------------------------------------------------------
    print("\n[8.4] 63 节点二叉树：ST + NP")
    gd_tree = graphs.make_graph_data(graphs.tree_graph(depth=5))
    crit_tree = [
        Criterion("stress", 1.0, 32, sampler_pairs, loss_stress),
        Criterion("neighborhood_preservation", 1.0, 8, sampler_subgraph, loss_np),
    ]
    model_tree = SGD2(gd_tree, lr=0.5, seed=1)
    pos_tree, hist_tree, total_tree = model_tree.run(crit_tree, iters=1200, log_every=25)
    q_tree = metrics.evaluate_all(gd_tree, pos_tree)
    print("  " + metrics.format_metrics(q_tree))
    print("  布局图：", viz.save_layout(gd_tree, pos_tree, "step08_tree_layout.png",
                                      f"树 ST+NP（NP={q_tree['neighborhood_preservation']:.3f}）"))

    # ------------------------------------------------------------------
    # 8.5 规模实验：全量 GD 每步 O(n²) vs SGD 每步 O(m)
    # ------------------------------------------------------------------
    print("\n[8.5] 规模实验：同一张网格，比较'全量一步'和'SGD 一步'")
    sizes = [8, 16, 32, 45]  # 64, 256, 1024, 2025 个点
    ns, t_full, t_sgd = [], [], []
    for side in sizes:
        g = graphs.make_graph_data(graphs.grid_graph(side, side), with_edge_pairs=False)
        pos = graphs.init_pos(g.n, seed=0).requires_grad_(True)
        rng = np.random.default_rng(0)

        # 全量：所有 n(n-1)/2 个点对
        t0 = time.perf_counter()
        for _ in range(5):
            loss = criteria.stress(pos, g.D, g.W, sample=None)
            pos.grad = torch.autograd.grad(loss, pos)[0]
        dt_full = (time.perf_counter() - t0) / 5

        # mini-batch：固定 m=32 个点对
        sample = graphs.sample_pairs(g, 32, rng)
        t0 = time.perf_counter()
        for _ in range(20):
            loss = criteria.stress(pos, g.D, g.W, sample=sample)
            pos.grad = torch.autograd.grad(loss, pos)[0]
        dt_sgd = (time.perf_counter() - t0) / 20

        ns.append(g.n)
        t_full.append(dt_full)
        t_sgd.append(dt_sgd)
        print(f"  n={g.n:<4} 全量 {dt_full*1000:8.3f} ms/步   "
              f"SGD(m=32) {dt_sgd*1000:6.3f} ms/步")

    slope_full = np.polyfit(np.log(ns), np.log(t_full), 1)[0]
    slope_sgd = np.polyfit(np.log(ns), np.log(t_sgd), 1)[0]
    print(f"  双对数斜率：全量 ≈ {slope_full:.2f}（随 n 明显上升，渐近 O(n²)）；"
          f"SGD ≈ {slope_sgd:.2f}（基本与 n 无关）")

    viz.plot_curves(
        {"全量 GD（所有点对）": [(n, t) for n, t in zip(ns, t_full)],
         "SGD（m=32）": [(n, t) for n, t in zip(ns, t_sgd)]},
        "step08_scaling.png", xlabel="n（节点数）", ylabel="秒 / 步",
        title="每步成本：全量 O(n²) vs 采样 O(m)", logy=True, logx=True,
    )
    print("  说明：论文 Fig. 10 画的是'收敛所需总时间'，它≈每步时间×迭代数；")
    print("  这里拆开看更清楚：采样把**单步成本与 n 解耦**，这是 scalable 的根源。")

    viz.section("框架和论文的对应关系")
    print("Algorithm 1                   本步代码")
    print("for t = 1..maxiter            SGD2.run 的 for 循环")
    print("for c in C with w_c(t)>0      for c in criteria_list")
    print("sample ← Sample(c, s_c)       c.sampler(gd, c.sample_size, rng)")
    print("l += w_c(t)·L_c(sample)       total += w * c.loss(...)")
    print("X ← X - η∇l                    optimizer.step()")
    print("safe update (可选)             Step 7 的 safe_update")
    print("\n可扩展性来自：每步只看常数个样本，而不是 O(n²) 个点对。")
    print("代价：梯度有噪声；用 EMA + patience + 学习率退火稳住（官方 s≈0.993）。")


if __name__ == "__main__":
    main()
