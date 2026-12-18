"""Step 7 —— Safe update：给优化器装一个"不退化"的保险丝

对应讲义：§4.10、Algorithm 2、Q9。

论文的 Algorithm 2：每个节点先试着挪到新位置，如果某个质量指标 Q 变差，
就撤销这个节点的移动。它可以保证"全程不出现交叉"或"边均匀性不退化"，
代价是每步要做 O(n) 次质量评估——大图上不实用。

本步在 4x4 网格（平面图）上做压力测试：
- 普通更新：学习率故意开大，布局会乱穿；
- safe update：以"交叉数"为 Q，任何会让交叉数增加的节点移动都被拒绝。

运行：.venv/bin/python lab/step07_safe_update.py
"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria, metrics, viz


def planar_grid_pos(gd, cols, jitter=0.05, seed=0):
    """把 4x4 网格按行列摆好（平面嵌入），加一点抖动。"""
    g = torch.Generator().manual_seed(seed)
    xy = []
    for i in range(gd.n):
        r, c = divmod(i, cols)
        xy.append([
            c + float(torch.randn(1, generator=g)) * jitter,
            -r + float(torch.randn(1, generator=g)) * jitter,
        ])
    return torch.tensor(xy)


def quality_crossings(pos, gd):
    """Q = -交叉数（越大越好）。"""
    return -criteria.count_crossings(pos, gd)


def safe_update(pos_prev, pos_new, quality_fn, verbose=False):
    """Algorithm 2 的逐节点版本。

    quality_fn 返回"越大越好"的分数；变差就撤销该节点的移动。
    """
    pos = pos_prev.clone()
    q0 = quality_fn(pos)
    accepted = 0
    with torch.no_grad():
        for u in range(pos.shape[0]):
            old = pos[u].clone()
            pos[u] = pos_new[u]
            q = quality_fn(pos)
            if q < q0:
                pos[u] = old
            else:
                q0 = q
                accepted += 1
    if verbose:
        print(f"    safe update: 接受 {accepted}/{pos.shape[0]} 个节点，Q={q0:.1f}")
    return pos


def run(gd, use_safe, q_fn, iters=40, lr=50.0, grad_clamp=4.0):
    pos = planar_grid_pos(gd, cols=4).requires_grad_(True)
    log = {"iter": [], "stress": [], "crossings": [], "time": []}
    t_total = 0.0

    for t in range(iters):
        t0 = time.perf_counter()
        grad = torch.autograd.grad(criteria.stress(pos, gd.D, gd.W), pos)[0]
        grad = grad.clamp(-grad_clamp, grad_clamp)
        candidate = pos.detach() - lr * grad
        if use_safe:
            pos = safe_update(pos.detach(), candidate, q_fn).requires_grad_(True)
        else:
            pos = candidate.requires_grad_(True)
        t_total += time.perf_counter() - t0

        log["iter"].append(t)
        log["stress"].append(metrics.stress_quality(pos.detach(), gd.D, gd.W))
        log["crossings"].append(metrics.crossing_quality(pos.detach(), gd))
        log["time"].append(t_total)
    return pos.detach(), log


def main():
    viz.section("Step 7 · Safe update 与平面性保证")
    gd = graphs.make_graph_data(graphs.grid_graph(4, 4))
    q_fn = lambda p: quality_crossings(p, gd)

    pos0 = planar_grid_pos(gd, cols=4)
    print(f"4x4 网格：n={gd.n}, m={gd.m}")
    print(f"初始布局：交叉数={metrics.crossing_quality(pos0, gd)}, "
          f"stress={metrics.stress_quality(pos0, gd.D, gd.W):.4f}")
    print("注意：初始布局是一个平面嵌入（交叉数 0）。")

    # ------------------------------------------------------------------
    # 7.1 普通更新 vs safe update
    # ------------------------------------------------------------------
    print("\n[7.1] 学习率故意开到 50（压力测试），跑 40 步")
    pos_plain, log_plain = run(gd, use_safe=False, q_fn=q_fn)
    pos_safe, log_safe = run(gd, use_safe=True, q_fn=q_fn)

    for name, pos_r, log in [("普通更新", pos_plain, log_plain),
                             ("safe update", pos_safe, log_safe)]:
        print(f"{name:<12} 最终交叉数={log['crossings'][-1]:>4}  "
              f"stress={log['stress'][-1]:.4f}  累计耗时={log['time'][-1]*1000:.0f} ms")

    print("\n普通更新会为了降低 stress 让边互相穿过；")
    print("safe update 逐节点检查，任何增加交叉的移动都被撤销，所以交叉数保持 0。")
    print("代价：40 步里 safe 版耗时明显更长（每步 O(n) 次交叉检测）。")

    viz.plot_curves(
        {"普通更新": list(zip(log_plain["iter"], log_plain["crossings"])),
         "safe update": list(zip(log_safe["iter"], log_safe["crossings"]))},
        "step07_crossings.png", ylabel="交叉数",
        title="Safe update 保证交叉数不增加",
    )
    viz.plot_curves(
        {"普通更新": list(zip(log_plain["iter"], log_plain["stress"])),
         "safe update": list(zip(log_safe["iter"], log_safe["stress"]))},
        "step07_stress.png", ylabel="stress",
        title="代价：safe update 的 stress 降得更慢",
    )
    viz.plot_curves(
        {"普通更新": list(zip(log_plain["time"], log_plain["stress"])),
         "safe update": list(zip(log_safe["time"], log_safe["stress"]))},
        "step07_time.png", xlabel="wall-clock (s)", ylabel="stress",
        title="按真实时间比较",
    )

    images = [
        (gd, pos0, "初始平面布局", None),
        (gd, pos_plain, f"普通更新（交叉={log_plain['crossings'][-1]}）",
         criteria.crossing_edge_pairs(pos_plain, gd)),
        (gd, pos_safe, f"safe update（交叉={log_safe['crossings'][-1]}）",
         criteria.crossing_edge_pairs(pos_safe, gd)),
    ]
    print("\n对比图：", viz.plot_grid(images, "step07_layouts.png", ncols=3))

    viz.section("Algorithm 2 的结构")
    print("SafeUpdate(X_prev, X_new; G, Q):")
    print("  X ← X_prev; q0 ← Q(X)")
    print("  for u in V:")
    print("      X[u] ← X_new[u]")
    print("      q ← Q(X)")
    print("      if q < q0:  X[u] ← X_prev[u]   # 变差就撤销")
    print("      else:       q0 ← q")
    print("  return X")
    print("\n关键：Q 可以换成任何你不想让它退化的指标（交叉数、边均匀性、Gabriel…）。")
    print("论文自己承认：每步 O(n) 次 Q 评估，大图上不可扩展。")
    print("对 B8 的启发：可以拿它当'guardrail 不退化'的原型，但别指望直接搬到大 n。")


if __name__ == "__main__":
    main()
