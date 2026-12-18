"""Step 4 —— 冲突与权重调度：先搭骨架，后装修

对应讲义：§3.1 ④ 权重调度的动机、§5.2 smooth-step、Q3。

实验对象是 K6：完全图无论怎么画都必然有交叉，所以"交叉角"始终有信号。
三种跑法：
- fixed 0.1：论文默认量级的 CAM 权重，从头到尾不变；
- fixed 1.0：CAM 权重放大 10 倍，看会发生什么；
- staged：前 300 步只跑 stress，之后 stress 权重平滑降到 0.3、
  CAM 权重用 smooth-step 平滑升到 1.0。

本步会得到一个**诚实的负结果**：调度不是万灵药。K6 的 stress 最优解是一个
高度对称的布局，CAM 在这里的梯度几乎为 0，staged 跑法会卡在这个局部极小。
这正好对应论文 §6 承认的"权重靠手工调"。

运行：.venv/bin/python lab/step04_weight_schedule.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria, metrics, viz


def smoothstep(x):
    """f(x)=3x²-2x³，两端导数为 0。x 会被截断到 [0,1]。"""
    x = min(max(x, 0.0), 1.0)
    return 3 * x ** 2 - 2 * x ** 3


def cam_weight(t, t0=300, t1=700, w=1.0):
    if t <= t0:
        return 0.0
    return w * smoothstep((t - t0) / (t1 - t0))


def cam_loss(gd, pos, pair_idx):
    endpoints = pos[graphs.edge_pairs_to_nodes(gd, pair_idx)]  # [P,4,2]
    with torch.no_grad():
        labels = criteria.endpoints_crossing_labels(endpoints)
    return criteria.crossing_angle(endpoints, labels)


def gradient_stats(gd, pos, pair_idx):
    """返回 (余弦相似度, ||g_stress||, ||g_CAM||)。"""
    st = criteria.stress(pos, gd.D, gd.W, sample=None)
    cam = cam_loss(gd, pos, pair_idx)
    g_st = torch.autograd.grad(st, pos, retain_graph=True)[0]
    g_cam = torch.autograd.grad(cam, pos, retain_graph=False)[0]
    cos = torch.nn.functional.cosine_similarity(
        g_st.reshape(1, -1), g_cam.reshape(1, -1)).item()
    return cos, float(g_st.norm()), float(g_cam.norm())


def run(gd, st_schedule, cam_schedule, iters=800, lr=0.5, seed=0, grad_clamp=4.0):
    pos = graphs.init_pos(gd.n, seed=seed).requires_grad_(True)
    opt = torch.optim.SGD([pos], lr=lr, momentum=0.9)
    pair_idx = gd.non_incident_edge_pairs
    log = {"iter": [], "stress": [], "crossings": [], "cam_q": [], "w_cam": []}

    for t in range(iters):
        w_st = st_schedule(t)
        w_cam = cam_schedule(t)
        opt.zero_grad()
        loss = w_st * criteria.stress(pos, gd.D, gd.W, sample=None)
        if w_cam > 0:
            loss = loss + w_cam * cam_loss(gd, pos, pair_idx)
        loss.backward()
        pos.grad.clamp_(-grad_clamp, grad_clamp)
        opt.step()

        if t % 10 == 0 or t == iters - 1:
            log["iter"].append(t)
            log["stress"].append(metrics.stress_quality(pos, gd.D, gd.W))
            log["crossings"].append(metrics.crossing_quality(pos, gd))
            log["cam_q"].append(metrics.cam_quality(pos, gd))
            log["w_cam"].append(w_cam)
    return pos.detach(), log


def main():
    viz.section("Step 4 · 固定权重 vs 阶段式权重")
    gd = graphs.make_graph_data(graphs.complete_graph(6))
    pair_idx = gd.non_incident_edge_pairs
    print(f"K6: n={gd.n}, m={gd.m}, 非相邻边对={pair_idx.shape[0]}")

    # ------------------------------------------------------------------
    # 4.1 两个 loss 的梯度：方向和大小
    # ------------------------------------------------------------------
    pos = graphs.init_pos(gd.n, seed=0).requires_grad_(True)
    cos0, n_st0, n_cam0 = gradient_stats(gd, pos, pair_idx)
    with torch.no_grad():
        st0 = criteria.stress(pos, gd.D, gd.W).item()
        cam0 = cam_loss(gd, pos, pair_idx).item()
    print(f"\n[4.1] 初始随机布局：stress={st0:.3f}, CAM={cam0:.3f}")
    print(f"      ||g_stress||={n_st0:.3f}, ||g_CAM||={n_cam0:.3f}, "
          f"余弦={cos0:+.3f}")

    opt = torch.optim.SGD([pos], lr=0.5, momentum=0.9)
    for _ in range(250):
        opt.zero_grad()
        criteria.stress(pos, gd.D, gd.W).backward()
        pos.grad.clamp_(-4, 4)
        opt.step()

    pos2 = pos.detach().requires_grad_(True)
    cos1, n_st1, n_cam1 = gradient_stats(gd, pos2, pair_idx)
    with torch.no_grad():
        st1 = criteria.stress(pos2, gd.D, gd.W).item()
        cam1 = cam_loss(gd, pos2, pair_idx).item()
    print(f"      stress 先跑 250 步后：stress={st1:.4f}, CAM={cam1:.4f}")
    print(f"      ||g_stress||={n_st1:.2e}, ||g_CAM||={n_cam1:.2e}, "
          f"余弦={cos1:+.3f}")
    print("  → 冲突不一定是'方向相反'。这里更关键的是**量纲与阶段**：")
    print("    stress 收敛后两个梯度都接近 0，此时再加 CAM，它几乎推不动布局。")

    # ------------------------------------------------------------------
    # 4.2 三种权重策略
    # ------------------------------------------------------------------
    print("\n[4.2] 各跑 800 步：")
    runs = {}
    runs["fixed 0.1"] = run(gd, lambda t: 1.0, lambda t: 0.1, seed=0)
    runs["fixed 1.0"] = run(gd, lambda t: 1.0, lambda t: 1.0, seed=0)
    runs["staged"] = run(
        gd,
        lambda t: 1.0 if t < 300 else 1.0 - 0.7 * smoothstep((t - 300) / 400),
        lambda t: cam_weight(t, 300, 700, 1.0),
        seed=0,
    )

    print(f"{'策略':<12}{'stress':>10}{'交叉数':>8}{'CAM质量':>10}{'AR':>8}")
    for name, (pos_r, _) in runs.items():
        q = metrics.evaluate_all(gd, pos_r)
        print(f"{name:<12}{q['stress']:>10.4f}{q['crossings']:>8.0f}"
              f"{q['crossing_angle']:>10.4f}{q['aspect_ratio']:>8.3f}")
    print("（CAM质量 = 最差交叉角离 90° 的相对偏差，越小越好）")

    print("\n怎么读这张表：")
    print("  fixed 0.1：CAM 被 stress 完全压住，等于没加；")
    print("  fixed 1.0：CAM 后期梯度变大，把 stress 从 0.07 推到 56，交叉少了但布局坏了；")
    print("  staged  ：stress 保住了，但 K6 的对称最优让 CAM 梯度≈0，交叉角没改善。")
    print("  → 调度只能错开时间，不能创造梯度信号；权重仍需手工调（论文 §6 的局限）。")

    # ------------------------------------------------------------------
    # 4.3 可视化
    # ------------------------------------------------------------------
    viz.plot_curves(
        {"fixed 0.1": runs["fixed 0.1"][1]["w_cam"],
         "fixed 1.0": runs["fixed 1.0"][1]["w_cam"],
         "staged": runs["staged"][1]["w_cam"]},
        "step04_weights.png", ylabel="w_CAM(t)",
        title="三种权重策略",
    )
    viz.plot_curves(
        {name: list(zip(log["iter"], log["stress"]))
         for name, (_, log) in runs.items()},
        "step04_stress.png", ylabel="stress（全量）", title="stress 的收敛过程",
    )
    viz.plot_curves(
        {name: list(zip(log["iter"], log["cam_q"]))
         for name, (_, log) in runs.items()},
        "step04_cam.png", ylabel="CAM 质量（越小越好）",
        title="最差交叉角离 90° 的偏差",
    )

    initial = graphs.init_pos(gd.n, seed=0)
    images = [(gd, initial, "初始随机布局", None)]
    for name, (pos_r, _) in runs.items():
        images.append((gd, pos_r, name, criteria.crossing_edge_pairs(pos_r, gd)))
    print("\n对比图：", viz.plot_grid(images, "step04_layouts.png", ncols=4))

    viz.section("smooth-step 的定义与检查")
    print("g(t) = (w1-w0)·f(x) + w0,  x=(t-t0)/(t1-t0),  f(x)=3x²-2x³")
    for x in (0.0, 0.25, 0.5, 0.75, 1.0):
        print(f"  x={x:.2f}: f={smoothstep(x):.4f}, f'={6*x-6*x*x:.4f}")
    print("两端 f'=0 → 权重接入/退出时没有突变，不会猛推已收敛的布局。")

    viz.section("一句话总结")
    print("权重调度处理的是'时间上的冲突'；它不解决'量纲差异'和'局部极小'。")
    print("这两件事正是论文留给未来工作的口子（自动权重 / 冲突梯度处理）。")


if __name__ == "__main__":
    main()
