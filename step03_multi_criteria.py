"""Step 3 —— 九个准则，一个加权和

对应讲义：§3.3 主公式、§4 的准则表（ST / IL / VR / ANR / AR）。

本步先不上代理，只做"天然可微"的几何准则：
- ST  stress：画面距离 ≈ 图距离
- IL  ideal edge length：所有边一样长
- VR  vertex resolution：点别挤在一起
- ANR angular resolution：同一节点发出的边要张开
- AR  aspect ratio：画面别太扁

每个准则单独跑一次，看它把布局改成什么样；再将 IL + ANR + VR 三项
联合优化，最后把五项加权加起来跑一次。

运行：.venv/bin/python lab/step03_multi_criteria.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria, metrics, viz


PAPER_WEIGHTS = {
    "stress": 1.0,
    "ideal_edge_length": 0.05,
    "vertex_resolution": 1.0,
    "angular_resolution": 1.0,
    "aspect_ratio": 3.0,
}
SAMPLE_SIZES = {
    "stress": 32,
    "ideal_edge_length": 32,
    "vertex_resolution": 256,
    "angular_resolution": 128,
    "aspect_ratio": 128,
}


def make_loss(gd, pos, name, rng):
    """返回本步的 loss；样本每次重新抽。"""
    if name == "stress":
        s = graphs.sample_pairs(gd, SAMPLE_SIZES[name], rng)
        return criteria.stress(pos, gd.D, gd.W, sample=s)
    if name == "ideal_edge_length":
        idx = graphs.sample_edge_indices(gd, SAMPLE_SIZES[name], rng)
        s = gd.edge_index[torch.from_numpy(idx)]
        return criteria.ideal_edge_length(pos, gd.edge_index, sample=s)
    if name == "vertex_resolution":
        s = graphs.sample_pairs(gd, SAMPLE_SIZES[name], rng)
        return criteria.vertex_resolution(pos, s, target=1 / gd.n ** 0.5)
    if name == "angular_resolution":
        s = graphs.sample_incident(gd, SAMPLE_SIZES[name], rng)
        return criteria.angular_resolution(pos, s)
    if name == "aspect_ratio":
        s = graphs.sample_nodes(gd, SAMPLE_SIZES[name], rng)
        return criteria.aspect_ratio(pos, torch.from_numpy(s))
    raise ValueError(name)


def train(gd, names, weights, iters=600, lr=1.0, seed=0, grad_clamp=4.0):
    pos = graphs.init_pos(gd.n, seed=seed).requires_grad_(True)
    opt = torch.optim.SGD([pos], lr=lr, momentum=0.9)
    rng = __import__("numpy").random.default_rng(seed)

    history = {n: [] for n in names}
    for it in range(iters):
        opt.zero_grad()
        total = pos.sum() * 0.0
        for name in names:
            loss = make_loss(gd, pos, name, rng)
            total = total + weights[name] * loss
            if it % 20 == 0:
                history[name].append(float(loss.detach()))
        total.backward()
        pos.grad.clamp_(-grad_clamp, grad_clamp)
        opt.step()
    return pos.detach(), history


def main():
    viz.section("Step 3 · 多个可微准则的加权和")
    gd = graphs.make_graph_data(graphs.grid_graph(6, 4))
    print(f"图：6x4 网格，n={gd.n}, m={gd.m}, 非相邻边对 {gd.non_incident_edge_pairs.shape[0]}，"
          f"同节点边对 {gd.incident_pairs.shape[0]}")

    # ------------------------------------------------------------------
    # 3.1 看清五个 loss 的量纲
    # ------------------------------------------------------------------
    gd_pos = graphs.init_pos(gd.n, seed=0).requires_grad_(True)
    rng = __import__("numpy").random.default_rng(0)
    print("\n[3.1] 同一个随机初始布局下，五个准则的全量 loss：")
    full = {
        "stress": criteria.stress(gd_pos, gd.D, gd.W, sample=None).item(),
        "ideal_edge_length": criteria.ideal_edge_length(gd_pos, gd.edge_index).item(),
        "vertex_resolution": criteria.vertex_resolution(
            gd_pos, gd.all_pairs, target=1 / gd.n ** 0.5).item(),
        "angular_resolution": criteria.angular_resolution(gd_pos, gd.incident_pairs).item(),
        "aspect_ratio": criteria.aspect_ratio(gd_pos).item(),
    }
    print(f"{'准则':<22}{'loss':>12}{'论文默认权重':>14}{'加权贡献':>14}")
    for k, v in full.items():
        w = PAPER_WEIGHTS[k]
        print(f"{k:<22}{v:>12.4f}{w:>14}{w * v:>14.4f}")
    print("→ 量纲差几十倍；固定权重时必须先知道谁在主导（讲义 §5.2 / Q3）。")

    # ------------------------------------------------------------------
    # 3.2 每个准则单独优化
    # ------------------------------------------------------------------
    runs = {}
    for name in PAPER_WEIGHTS:
        pos, hist = train(gd, [name], {name: 1.0}, iters=500, lr=1.0, seed=0)
        runs[name] = pos
        q = metrics.evaluate_all(gd, pos)
        print(f"\n只优化 {name:<22} -> stress={q['stress']:.3f}  "
              f"IL={q['ideal_edge_length']:.4f}  AR={q['aspect_ratio']:.3f}  "
              f"ANR={q['angular_resolution']:.3f}  VR={q['vertex_resolution']:.3f}")

    # ------------------------------------------------------------------
    # 3.3 IL + ANR + VR 三项加权和
    # ------------------------------------------------------------------
    geometry_names = ["ideal_edge_length", "angular_resolution", "vertex_resolution"]
    geometry_weights = {
        "ideal_edge_length": 1.0,
        "angular_resolution": 0.5,
        "vertex_resolution": 0.5,
    }
    pos_geometry, hist_geometry = train(gd, geometry_names, geometry_weights,
                                        iters=800, lr=1.0, seed=0)
    q_geometry = metrics.evaluate_all(gd, pos_geometry)
    print("\n[3.3] IL + ANR + VR 三项同时优化（权重 [1, 0.5, 0.5]）：")
    print("  权重：IL=1.0, ANR=0.5, VR=0.5")
    print("  " + metrics.format_metrics(q_geometry))

    viz.plot_curves(
        {name: hist for name, hist in hist_geometry.items()},
        "step03_il_anr_vr_losses.png", ylabel="各自的 loss（未加权）",
        title="IL + ANR + VR 三项一起训练时的 loss 曲线",
        logy=True,
    )

    # ------------------------------------------------------------------
    # 3.4 五项加权和
    # ------------------------------------------------------------------
    pos_all, hist_all = train(gd, list(PAPER_WEIGHTS), PAPER_WEIGHTS,
                              iters=800, lr=1.0, seed=0)
    q_all = metrics.evaluate_all(gd, pos_all)
    print("\n[3.4] 五项同时优化（论文默认权重）：")
    print("  " + metrics.format_metrics(q_all))

    # 画对比图
    initial = graphs.init_pos(gd.n, seed=0)
    images = [(gd, initial, "初始随机布局", None)]
    for name in PAPER_WEIGHTS:
        images.append((gd, runs[name], f"只优化 {name}", None))
    images.append((gd, pos_geometry, "IL + ANR + VR 三项加权和", None))
    images.append((gd, pos_all, "五项加权和", None))
    path = viz.plot_grid(images, "step03_criteria_grid.png", ncols=4)
    print("\n对比图：", path)

    viz.plot_curves(
        {name: hist for name, hist in hist_all.items()},
        "step03_losses.png", ylabel="各自的 loss（未加权）",
        title="五项一起训练时的 loss 曲线（量纲不同，纵轴无统一含义）",
        logy=True,
    )

    viz.section("要记住的结构")
    print("L(X) = Σ_c w_c · L_c(X)          ← 加准则 = 加一项")
    print("X ← X - η ∇_X L(X)               ← 梯度由 autodiff 算")
    print("每个准则有自己的采样单元：点对 / 边 / 子图 / 边对 / 点子集")
    print("\n下一关：这些准则会打架。Step 4 看权重调度如何'先搭骨架、后装修'。")


if __name__ == "__main__":
    main()
