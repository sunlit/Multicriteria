"""Step 1 —— 把"画图"变成"训练 2n 个参数"

对应讲义：§1.2 视角转换、§3.3 主公式、§5.1 stress 梯度、例 A。

本步只做三件事：
1. 用 3 个点、1 维坐标，手算 stress 与梯度，再用 PyTorch autograd 对答案；
2. 走一步梯度下降，验证 loss 从 7.25 降到 3.3875；
3. 换成 2 维、稍大一点的图，跑完整批量梯度下降（GD），看布局从随机变整齐。

运行：.venv/bin/python lab/step01_stress_gd.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria, viz


def main():
    viz.section("Step 1 · layout 是参数，stress 是 loss")

    # ------------------------------------------------------------------
    # 1.1 例 A：A-B-C 路径图，一维坐标 x = (0, 2, 5)
    # ------------------------------------------------------------------
    gd = graphs.make_graph_data(graphs.path_graph(3))
    print("图距离 D =")
    print(gd.D.numpy().astype(int))
    print("权重 W = 1/d² =")
    print(gd.W.numpy())

    # 一维坐标塞进 [n, 1]，stress 的公式完全不用改
    x = torch.tensor([0.0, 2.0, 5.0], dtype=torch.float64, requires_grad=True)
    pos = x.view(-1, 1)

    # 全量 stress：所有 i<j 点对。这里用求和形式，和手算表格逐项对应；
    # 论文 §4.1 更喜欢平均形式（差一个常数 1/N，梯度方向不变）。
    L = criteria.stress(pos, gd.D.double(), gd.W.double(), sample=None, reduce="sum")
    L.backward()

    print(f"\n手算得到 L = 1 + 2.25 + 4 = 7.25，PyTorch 得到 {L.item():.6f}")
    print(f"手算梯度 (-3.5, -2.0, 5.5)，PyTorch 得到 {x.grad.tolist()}")
    # 官方代码 W = 1/(D² + 1e-6)，所以数值会差 ~5e-6；容差放到 1e-4
    assert abs(L.item() - 7.25) < 1e-4
    assert torch.allclose(x.grad, torch.tensor([-3.5, -2.0, 5.5], dtype=torch.float64), atol=1e-4)
    print("平移不变性检查：Σ 梯度 =", float(x.grad.sum()), "(应为 0)")

    # 1.2 走一步：x <- x - η ∇L，η = 0.1
    lr = 0.1
    with torch.no_grad():
        x -= lr * x.grad
        new_L = criteria.stress(x.view(-1, 1), gd.D.double(), gd.W.double(), reduce="sum")
    print(f"\n一步 GD 后 x = {x.tolist()}")
    print(f"新 loss = {new_L.item():.6f}（手算 3.3875），确实下降了")
    assert abs(new_L.item() - 3.3875) < 1e-6

    # ------------------------------------------------------------------
    # 1.3 二维版本：8 个点，随机初始化，全批量 GD
    # ------------------------------------------------------------------
    viz.section("1.3 换到二维：随机坐标 -> 梯度下降 -> 能看的布局")
    gd2 = graphs.make_graph_data(graphs.grid_graph(2, 4))
    torch.manual_seed(0)
    pos0 = graphs.init_pos(gd2.n, seed=0)
    pos = pos0.clone().requires_grad_(True)

    # 给 8 个点各一个字母和一种颜色，前后两张图可以逐点对照
    node_labels = [chr(ord("A") + i) for i in range(gd2.n)]
    node_colors = viz.PALETTE[: gd2.n]

    # 论文默认用 SGD + momentum；这里先用最朴素的 GD 看清主线
    opt = torch.optim.SGD([pos], lr=0.8, momentum=0.9)
    losses = []
    for it in range(400):
        opt.zero_grad()
        loss = criteria.stress(pos, gd2.D, gd2.W, sample=None)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    print(f"initial stress = {losses[0]:.4f}")
    print(f"final   stress = {losses[-1]:.4f}")
    print("最终坐标（全部 8 个点）：")
    for i, (x, y) in enumerate(pos.detach().tolist()):
        print(f"  节点 {node_labels[i]} (index {i}): x = {x: .4f}, y = {y: .4f}")

    p_before = viz.save_layout(gd2, pos0, "step01_before.png", "初始随机布局",
                               figsize=(5, 5), show_axes=True,
                               node_labels=node_labels, node_colors=node_colors)
    p_after = viz.save_layout(gd2, pos.detach(), "step01_after.png",
                              f"stress GD 400 步（L={losses[-1]:.3f}）",
                              figsize=(5, 5), show_axes=True,
                              node_labels=node_labels, node_colors=node_colors)
    p_curve = viz.plot_curves({"stress": losses}, "step01_loss.png",
                              ylabel="stress", title="全批量 GD 的 stress 曲线")
    print("\n生成图片：")
    for p in (p_before, p_after, p_curve):
        print(" -", p)

    viz.section("本步要记住的公式")
    print("L_ST(X) = Σ_{i<j} w_ij (||X_i - X_j|| - d_ij)²，w_ij = 1/d_ij²")
    print("∂ℓ_ij/∂X_i = 2 w_ij (r_ij - d_ij) (X_i - X_j)/r_ij")
    print("X ← X - η ∇L")
    print("\n下一关：全量 stress 要 O(n²) 个点对；Step 2 用 mini-batch 抽样把它变便宜。")


if __name__ == "__main__":
    main()
