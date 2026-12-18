"""Step 9 —— 和官方代码对拍：我们的简化版到底像不像？

对应讲义：§3.2 实现、§9 诚实清单。

前八步都是"简化再简化"的代码。最后一步做两件事：
1. 在**同一组输入**上，把我们的准则与官方 criteria.py 逐个比数值；
2. 直接跑官方 gd2.GD2 做 200 步 stress，确认官方代码能跑通。

这不是为了证明我们"复现"了论文（那需要完整实验），而是为了确认：
我们学的公式和官方实现是同一个东西，差异在哪里、为什么。

运行：.venv/bin/python lab/step09_compare_official.py
"""

import os
import sys

import networkx as nx
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import graphs, criteria as MC, viz

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repo")


def load_official():
    if not os.path.isdir(REPO):
        print("找不到官方仓库：", REPO)
        print("请先把 github.com/tiga1231/graph-drawing 的 sgd 分支放到 src/repo")
        return None
    sys.path.insert(0, REPO)
    import criteria as OC
    from utils import lovasz_losses as OL
    return OC, OL


def compare(name, a, b, tol=1e-4):
    a = float(a)
    b = float(b)
    diff = abs(a - b)
    ok = "✓" if diff <= tol else "✗"
    print(f"  {name:<28} 官方={a:>12.6f}  我们={b:>12.6f}  "
          f"|diff|={diff:.2e} {ok}")
    return diff <= tol


def main():
    viz.section("Step 9 · 与官方 criteria.py 逐项对拍")
    loaded = load_official()
    if loaded is None:
        return
    OC, OL = loaded

    gd = graphs.make_graph_data(graphs.grid_graph(2, 4))
    pos = graphs.init_pos(gd.n, seed=0)
    rng = __import__("numpy").random.default_rng(0)

    print(f"图：2x4 网格，n={gd.n}, m={gd.m}；pos 使用同一组随机坐标\n")

    # 1. stress
    sample = graphs.sample_pairs(gd, 16, rng)
    v_off = OC.stress(pos, gd.D, gd.W, sample=sample, reduce="mean")
    v_our = MC.stress(pos, gd.D, gd.W, sample=sample, reduce="mean")
    compare("stress (sample=16)", v_off, v_our)

    # 2. ideal edge length
    e_idx = graphs.sample_edge_indices(gd, 8, rng)
    e_tensor = gd.edge_index[torch.from_numpy(e_idx)]
    e_list = [tuple(x) for x in e_tensor.tolist()]
    v_off = OC.ideal_edge_length(pos, gd.G, gd.k2i, sample=e_list, reduce="mean")
    v_our = MC.ideal_edge_length(pos, gd.edge_index, sample=e_tensor, reduce="mean")
    compare("ideal_edge_length (8 条边)", v_off, v_our)

    # 3. aspect ratio
    v_off = OC.aspect_ratio(pos)
    v_our = MC.aspect_ratio(pos)
    compare("aspect_ratio (全量)", v_off, v_our)

    # 4. crossing angle
    pairs = gd.non_incident_edge_pairs[:8]
    node_idx = graphs.edge_pairs_to_nodes(gd, pairs)
    labels = MC.endpoints_crossing_labels(pos[node_idx])
    v_off = OC.crossing_angle_maximization(
        pos, gd.G, gd.k2i, gd.i2k, sample=node_idx, sample_labels=labels)
    v_our = MC.crossing_angle(pos[node_idx], labels)
    compare("crossing_angle (8 对边)", v_off, v_our)

    # 5. Lovász hinge
    torch.manual_seed(0)
    scores = torch.randn(256)
    gt = (torch.rand(256) > 0.5).float()
    v_off = OL.lovasz_hinge(scores, gt, per_image=False)
    v_our = MC.lovasz_hinge(scores, gt, per_image=False)
    compare("lovasz_hinge (整张图)", v_off, v_our)
    print("  注：官方默认 per_image=True，矩阵输入时按行算 Jaccard 再平均；")
    print("      我们的 lovasz_hinge 也实现了同样的 per_image 开关。")

    print("\n能对上说明：我们前面手推/手写的公式与官方实现一致。")
    print("对不上的地方（如果有）通常是：reduce='sum' vs 'mean'、采样方式、")
    print("目标尺度 target 的平滑、以及官方代码里的历史遗留写法。")

    # ------------------------------------------------------------------
    # 官方 GD2 跑通
    # ------------------------------------------------------------------
    viz.section("9.2 直接运行官方 GD2（5x5 网格，200 步 stress）")
    try:
        import gd2 as official_gd2
        from tqdm import tqdm as _tqdm
        official_gd2.tqdm = lambda x: _tqdm(x, disable=True)  # 关掉进度条

        # torch 2.8 删掉了 ReduceLROnPlateau 的 verbose 参数；官方代码仍传了它。
        # 这里做一次运行时兼容补丁，不改动仓库文件。
        original_init = torch.optim.lr_scheduler.ReduceLROnPlateau.__init__

        def patched_init(self, *args, **kwargs):
            kwargs.pop("verbose", None)
            original_init(self, *args, **kwargs)

        torch.optim.lr_scheduler.ReduceLROnPlateau.__init__ = patched_init

        G = nx.grid_2d_graph(5, 5)
        model = official_gd2.GD2(G)
        result = model.optimize(
            criteria_weights={"stress": 1.0},
            sample_sizes={"stress": 32},
            evaluate={"stress"},
            evaluate_interval=200,
            evaluate_interval_unit="iter",
            max_iter=200,
            vis_interval=-1,
            optimizer_kwargs={"mode": "SGD", "lr": 1.0},
            scheduler_kwargs={"verbose": False},
        )
        print(f"官方 GD2 跑通：iter={result['iter']}, "
              f"runtime={result['runtime']:.2f}s, "
              f"final stress={float(result['qualities']['stress']):.4f}")
        print("（这是官方实现的独立一次运行，用来确认环境和 API 没问题；")
        print("  它的随机初始化与我们的 SGD2 不同，数值不应逐位相同。）")
    except Exception as e:
        print("官方 GD2 运行失败：", repr(e))
        print("常见原因：缺 tqdm / sklearn / matplotlib，或 torch 版本 API 变化。")

    # ------------------------------------------------------------------
    # 对照表
    # ------------------------------------------------------------------
    viz.section("9.3 论文 → 官方代码 → 本 lab 的对照表")
    rows = [
        ("§4.1 ST", "criteria.stress", "step01 / common.criteria.stress"),
        ("§4.2 IL", "criteria.ideal_edge_length", "step03 / common.criteria.ideal_edge_length"),
        ("§4.3 NP", "criteria.neighborhood_preseration + utils.lovasz_losses",
         "step05 / common.criteria.soft_knn_scores + lovasz_hinge"),
        ("§4.4 CR", "gd2 的 CrossingDetector + BCE", "step06 / step06.CrossingDetector"),
        ("§4.5 CAM", "criteria.crossing_angle_maximization", "step04 / common.criteria.crossing_angle"),
        ("§4.6 AR", "criteria.aspect_ratio", "step03 / common.criteria.aspect_ratio"),
        ("§4.7 ANR", "criteria.angular_resolution", "step03 / common.criteria.angular_resolution"),
        ("§4.8 VR", "criteria.vertex_resolution", "step03 / common.criteria.vertex_resolution"),
        ("§4.9 GB", "criteria.gabriel", "common.criteria.gabriel（Step 3 未展开）"),
        ("§4.10 Safe", "仓库 sgd 分支未包含", "step07 / safe_update"),
        ("§3.3 主循环", "gd2.GD2.optimize", "step08 / SGD2.run"),
        ("§5.2 调度", "utils.weight_schedule.SmoothSteps", "step04 / smoothstep"),
    ]
    for paper, off, ours in rows:
        print(f"{paper}")
        print(f"    官方：{off}")
        print(f"    本lab：{ours}")

    viz.section("最后：怎么继续往下学")
    print("1. 把 step08 的某项换成官方 criteria.py 的实现，确认指标不变；")
    print("2. 用官方 input_graphs/ 里的真实图（494_bus.mat 等）跑 GD2；")
    print("3. 复现论文 Fig. 6 的单准则网格、Fig. 10 的 runtime、Tables 2–10；")
    print("4. 再读 analysis/*.ipynb，看作者如何组织 36 对配对实验。")
    print("\n记住三条诚实话：")
    print("  不保证全局最优；代理 ≠ 真指标；论文用被优化的指标自评。")


if __name__ == "__main__":
    main()
