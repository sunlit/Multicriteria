"""质量度量 Q（评估用，和 loss 不一定相同）。

论文 §4 反复强调：loss 是拿来优化的，Q 是拿来看"画得好不好"的。
两者有时一致（stress），有时不同（CAM 用最差交叉角、AR 用旋转后的框）。
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import criteria


def stress_quality(pos, D, W):
    with torch.no_grad():
        return float(criteria.stress(pos, D, W, sample=None))


def il_quality(pos, edges):
    with torch.no_grad():
        return float(criteria.ideal_edge_length(pos, edges, sample=None))


def np_quality(pos, adj, k_per_node):
    """Jaccard(图邻居, 画面 k 近邻)，1 = 完全一致。"""
    with torch.no_grad():
        n = pos.shape[0]
        dist = torch.cdist(pos, pos) + torch.eye(n) * 1e9
        k = k_per_node.clamp(1, n - 1).long()
        knn = torch.zeros_like(adj)
        top = torch.topk(-dist, k.max().item(), dim=1).indices
        for i in range(n):
            knn[i, top[i, :k[i]]] = 1.0
        inter = (adj * knn).sum()
        union = ((adj + knn) > 0).float().sum()
        return float((inter / union.clamp_min(1)).item())


def crossing_quality(pos, gd):
    return criteria.count_crossings(pos, gd)


def cam_quality(pos, gd):
    """最差的那个交叉角离 90° 有多远（0 = 完美）。没有交叉时为 0。"""
    pairs = criteria.crossing_edge_pairs(pos, gd)
    if not pairs:
        return 0.0
    endpoints = []
    for e1, e2 in pairs:
        a, b = gd.edges[e1]
        c, d = gd.edges[e2]
        endpoints.append([a, b, c, d])
    ep = pos[torch.tensor(endpoints)].reshape(-1, 4, 2)
    v1 = ep[:, 1] - ep[:, 0]
    v2 = ep[:, 3] - ep[:, 2]
    cos = F.cosine_similarity(v1, v2, dim=1).clamp(-1, 1)
    angle = torch.acos(cos)
    with torch.no_grad():
        return float(((angle - math.pi / 2).abs().max() / (math.pi / 2)).item())


def ar_quality(pos, n_rot=17):
    """旋转后取"最方"的外接框：min(w,h)/max(w,h)，1 = 正方形。"""
    x = pos - pos.mean(dim=0, keepdim=True)
    best = 0.0
    for k in range(n_rot):
        t = k / n_rot * (math.pi / 2)
        c, s = math.cos(t), math.sin(t)
        y = torch.stack([x[:, 0] * c - x[:, 1] * s,
                         x[:, 0] * s + x[:, 1] * c], dim=1)
        wh = y.max(dim=0).values - y.min(dim=0).values
        ratio = (wh.min() / wh.max().clamp_min(1e-9)).item()
        best = max(best, ratio)
    return best


def anr_quality(pos, gd):
    """所有节点里最差的"最小相邻夹角 / 理想夹角"，1 = 达到理想值。"""
    worst = 1.0
    with torch.no_grad():
        for v in range(gd.n):
            nbrs = list(gd.G.neighbors(gd.i2k[v]))
            if len(nbrs) < 2:
                continue
            idx = [gd.k2i[u] for u in nbrs]
            c = pos[v]
            rays = pos[torch.tensor(idx)] - c
            angles = torch.atan2(rays[:, 1], rays[:, 0])
            angles, _ = torch.sort(angles)
            gaps = angles.roll(-1) - angles
            gaps[-1] = gaps[-1] + 2 * math.pi
            ideal = 2 * math.pi / len(idx)
            worst = min(worst, float(gaps.min().item() / ideal))
    return worst


def vr_quality(pos, target):
    """最小点距 / 理想点距，>=1 表示没有点挤在一起。"""
    with torch.no_grad():
        n = pos.shape[0]
        dist = torch.cdist(pos, pos)
        mask = ~torch.eye(n, dtype=torch.bool)
        dmin = dist[mask].min().item()
        dmax = dist[mask].max().item()
        return dmin / (dmax * target + 1e-9)


def gabriel_quality(pos, gd):
    """min_k dist(x_k, center_ij) / r_ij，>=1 表示 Gabriel 性质成立。"""
    if gd.m == 0:
        return 1.0
    with torch.no_grad():
        edge_pos = pos[gd.edge_index]
        centers = edge_pos.mean(dim=1)
        radii = (edge_pos[:, 0] - edge_pos[:, 1]).norm(dim=1, keepdim=True) / 2
        dist = (pos[:, None, :] - centers[None, :, :]).norm(dim=2)
        for e, (a, b) in enumerate(gd.edges):  # 不看边的两个端点自己
            dist[a, e] = 1e9
            dist[b, e] = 1e9
        ratio = dist / (radii.view(1, -1) + 1e-9)
        return float(ratio.min().item())


def evaluate_all(gd, pos):
    d = {
        "stress": stress_quality(pos, gd.D, gd.W),
        "ideal_edge_length": il_quality(pos, gd.edge_index),
        "neighborhood_preservation": np_quality(pos, gd.adj, torch.tensor(
            [gd.G.degree(gd.i2k[i]) for i in range(gd.n)], dtype=torch.float32)),
        "crossings": crossing_quality(pos, gd),
        "crossing_angle": cam_quality(pos, gd),
        "aspect_ratio": ar_quality(pos),
        "angular_resolution": anr_quality(pos, gd),
        "vertex_resolution": vr_quality(pos, 1 / math.sqrt(gd.n)),
        "gabriel": gabriel_quality(pos, gd),
    }
    return d


# 打印时标注"越大越好"的量，避免误读
HIGHER_BETTER = {
    "neighborhood_preservation", "aspect_ratio", "angular_resolution",
    "vertex_resolution", "gabriel",
}


def format_metrics(metrics):
    parts = []
    for k, v in metrics.items():
        arrow = "↑" if k in HIGHER_BETTER else "↓"
        parts.append(f"{k}={v:.4f}{arrow}")
    return "  ".join(parts)
