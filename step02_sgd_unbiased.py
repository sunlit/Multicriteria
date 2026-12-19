"""Step 2 —— SGD：抽一小批点对，为什么方向还是对的？

对应讲义：§3.1 ① 全量→随机、§5.2 无偏性推导、例 B、§5.3 样本量。

三个实验：
1. 枚举 3 个点对，验证 mini-batch 梯度估计的期望 = 全量梯度；
2. 蒙特卡洛：m 越大，估计方差越小（Var ∝ 1/m）；
3. 在 30 个点的环图上比较 GD 与 SGD：每次迭代更便宜，收敛曲线更吵。

运行：.venv/bin/python lab/step02_sgd_unbiased.py
"""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria, metrics, viz


# 例 A 三个点(0,2,5) 的单点梯度（求和形式）
PAIR_GRADS = np.array([
    [-2.0, 2.0, 0.0],    # AB
    [-1.5, 0.0, 1.5],    # AC
    [0.0, -4.0, 4.0],    # BC
])
TRUE_GRAD = PAIR_GRADS.sum(axis=0)  # (-3.5, -2, 5.5)


def estimator_batches(m, n_draws=4000, seed=0):
    """从 N=3 个点对里不放回抽 m 个，返回 (n_draws, 3) 的估计量。"""
    rng = np.random.default_rng(seed)
    N = len(PAIR_GRADS)
    out = np.zeros((n_draws, 3))
    for t in range(n_draws):
        idx = rng.choice(N, size=m, replace=False)
        out[t] = (N / m) * PAIR_GRADS[idx].sum(axis=0)
    return out


def main():
    viz.section("Step 2 · mini-batch 梯度是无偏的，但有方差")

    N = 3
    print("三个点对的单点梯度：")
    for name, g in zip(["AB", "AC", "BC"], PAIR_GRADS):
        print(f"  {name}: {g}")
    print(f"全量（求和）梯度：{TRUE_GRAD}")

    # ------------------------------------------------------------------
    # 2.1 枚举 m=1 的三种抽样
    # ------------------------------------------------------------------
    print("\n[2.1] m=1 时，估计量 ĝ = (N/m)·∇ℓ_p = 3·∇ℓ_p")
    outputs = N * PAIR_GRADS
    for name, g in zip(["抽到 AB", "抽到 AC", "抽到 BC"], outputs):
        print(f"  {name}: {g}")
    print(f"三者平均 = {outputs.mean(axis=0)}  == 全量梯度 ✓")
    assert np.allclose(outputs.mean(axis=0), TRUE_GRAD)

    print("\n注意两种写法别混：")
    print("  求和形式 L=Σℓ：估计量要乘 N/m 才无偏（上面的 3×）")
    print(f"  平均形式 L=(1/N)Σℓ：mini-batch 均值梯度 = {TRUE_GRAD / N}，也是无偏的")

    # ------------------------------------------------------------------
    # 2.2 方差随 m 下降
    # ------------------------------------------------------------------
    print("\n[2.2] 蒙特卡洛 4000 次，看估计量的方差")
    rows = []
    for m in (1, 2, 3):
        est = estimator_batches(m)
        mean = est.mean(axis=0)
        var = est.var(axis=0).mean()
        rows.append((m, mean, var))
        print(f"  m={m}: 均值={np.round(mean, 4)}  平均方差={var:.4f}")

    print("\n结论：均值都≈真实梯度（无偏）；m=1 方差最大，m=3 方差为 0（整批=全量）")
    assert np.allclose(rows[0][1], TRUE_GRAD, atol=0.2)
    assert rows[0][2] > rows[1][2] > 0.0
    assert abs(rows[2][2]) < 1e-12

    viz.plot_curves(
        {"Var(ĝ)": [(m, var) for m, _, var in rows]},
        "step02_variance.png", xlabel="m", ylabel="方差",
        title="不同 mini-batch 大小下单次梯度估计的方差",
    )

    # ------------------------------------------------------------------
    # 2.3 GD vs SGD：30 个点的环图
    # ------------------------------------------------------------------
    viz.section("2.3 GD vs SGD：同样的 stress，不同的每步成本")
    gd = graphs.make_graph_data(graphs.ring_graph(30))
    print(f"n={gd.n}, 全量点对数 N={gd.all_pairs.shape[0]}")

    pos_gd = graphs.init_pos(gd.n, seed=1).requires_grad_(True)
    pos_sgd = pos_gd.detach().clone().requires_grad_(True)
    opt_gd = torch.optim.SGD([pos_gd], lr=0.4, momentum=0.9)
    opt_sgd = torch.optim.SGD([pos_sgd], lr=0.4, momentum=0.9)
    rng = np.random.default_rng(42)

    m = 32
    hist_gd, hist_sgd = [], []
    time_gd, time_sgd = [], []
    t_gd = t_sgd = 0.0

    for it in range(400):
        # --- 全批量 ---
        t0 = time.perf_counter()
        opt_gd.zero_grad()
        loss = criteria.stress(pos_gd, gd.D, gd.W, sample=None)
        loss.backward()
        opt_gd.step()
        t_gd += time.perf_counter() - t0

        # --- mini-batch ---
        t0 = time.perf_counter()
        sample = graphs.sample_pairs(gd, m, rng)
        opt_sgd.zero_grad()
        loss = criteria.stress(pos_sgd, gd.D, gd.W, sample=sample)
        loss.backward()
        opt_sgd.step()
        t_sgd += time.perf_counter() - t0

        if it % 5 == 0:
            # 用同一个全量指标评估，保证两条曲线可比
            with torch.no_grad():
                hist_gd.append(float(criteria.stress(pos_gd, gd.D, gd.W, sample=None)))
                hist_sgd.append(float(criteria.stress(pos_sgd, gd.D, gd.W, sample=None)))
            time_gd.append(t_gd)
            time_sgd.append(t_sgd)

    print(f"GD  最终全量 stress = {hist_gd[-1]:.4f}，累计 {time_gd[-1]*1000:.0f} ms")
    print(f"SGD 最终全量 stress = {hist_sgd[-1]:.4f}，累计 {time_sgd[-1]*1000:.0f} ms")
    print(f"每次迭代：GD {time_gd[-1]/80*1000:.3f} ms，SGD {time_sgd[-1]/80*1000:.3f} ms")

    viz.plot_curves(
        {"GD（435 对/步）": hist_gd, "SGD（32 对/步）": hist_sgd},
        "step02_gd_vs_sgd.png", ylabel="全量 stress（评估用）",
        title="同样的迭代次数：SGD 更吵但每步更便宜",
    )
    viz.plot_curves(
        {"GD": list(zip(time_gd, hist_gd)), "SGD": list(zip(time_sgd, hist_sgd))},
        "step02_wallclock.png", xlabel="wall-clock (s)", ylabel="全量 stress",
        title="按真实时间比较",
    )

    # ------------------------------------------------------------------
    # 2.4 lr 与 m 的耦合（论文 §5.3 的结论）
    # ------------------------------------------------------------------
    print("\n[2.4] 大学习率会放大 mini-batch 的噪声：")
    for lr in (0.2, 1.5):
        for mm in (4, 32):
            p = graphs.init_pos(gd.n, seed=7).requires_grad_(True)
            opt = torch.optim.SGD([p], lr=lr, momentum=0.9)
            rr = np.random.default_rng(0)
            for _ in range(200):
                s = graphs.sample_pairs(gd, mm, rr)
                opt.zero_grad()
                criteria.stress(p, gd.D, gd.W, sample=s).backward()
                opt.step()
            q = float(criteria.stress(p, gd.D, gd.W, sample=None).detach())
            print(f"  lr={lr:<3} m={mm:<3} -> 全量 stress = {q:.4f}")
    print("本例里 lr=1.5、m=4 直接发散了；m=32 还能稳住。")
    print("结论：m 不是越大越好，但它必须和学习率一起调（论文 §5.3）。")

    viz.section("一句话总结")
    print("E[ĝ] = ∇L（无偏）；Var(ĝ) ≈ σ²/m；代价从 O(n²) 降到 O(m)。")


if __name__ == "__main__":
    main()
