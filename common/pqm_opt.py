"""Step 10/11 共用的布局优化器：高维 stress + 图准则 + 可插拔代理项。

这一步把 (SGD)² 的 mini-batch 优化循环保留下来，但把 stress 的目标距离
换成高维数据的欧氏距离，以便和 PCA / MDS / Isomap / t-SNE 在同一份数据
上做公平的 DR 对比。图上的边仍然用于 IL（理想边长）和 VR（点分辨率）。
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import criteria, graphs, pqm


def high_dim_stress(X):
    """把高维欧氏距离归一化后作为 stress 的目标距离 D 与权重 W。"""
    Xt = torch.as_tensor(X, dtype=torch.float32)
    D = torch.cdist(Xt, Xt)
    D = D / D.mean().clamp_min(1e-9)
    W = 1.0 / (D ** 2 + 1e-6)
    W.fill_diagonal_(0.0)
    return D, W


def knn_adjacency(X, k):
    """高维空间的 kNN 0/1 邻接矩阵，作为 Jaccard 的真值。"""
    n = len(X)
    idx = pqm.knn_indices(pqm.pairwise(X), k)
    A = torch.zeros((n, n), dtype=torch.float32)
    A[torch.arange(n)[:, None], torch.as_tensor(idx)] = 1.0
    return A


def lovasz_knn_loss(pos, A, k_per_node):
    """软 kNN + Lovász hinge：不可微 kNN Jaccard 的可微代理。"""
    scores, target = criteria.soft_knn_scores(pos, k_per_node, A)
    return criteria.lovasz_hinge(scores, target)


def optimize_layout(gd, D, W, init, extra_terms=None, iters=800, lr=0.02,
                    seed=0, batch_pairs=256, batch_edges=128,
                    grad_clamp=4.0):
    """mini-batch 优化布局。

    extra_terms: [(fn, weight), ...]；fn(pos) 返回标量，weight 可正可负。
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos = torch.as_tensor(init, dtype=torch.float32).clone().requires_grad_(True)
    opt = torch.optim.SGD([pos], lr=lr, momentum=0.9)
    curve = []

    for t in range(iters):
        pair_sample = graphs.sample_pairs(gd, batch_pairs, rng)
        edge_sample = graphs.sample_edge_indices(gd, batch_edges, rng)
        vr_sample = graphs.sample_pairs(gd, batch_pairs, rng)

        loss = criteria.stress(pos, D, W, sample=pair_sample)
        loss = loss + 0.05 * criteria.ideal_edge_length(
            pos, gd.edge_index[torch.from_numpy(edge_sample)])
        loss = loss + 0.5 * criteria.vertex_resolution(
            pos, vr_sample, target=1 / math.sqrt(gd.n))

        for fn, weight in (extra_terms or []):
            loss = loss + weight * fn(pos)

        opt.zero_grad()
        loss.backward()
        pos.grad.clamp_(-grad_clamp, grad_clamp)
        opt.step()

        if t % 20 == 0:
            curve.append(float(loss.detach()))

    return pos.detach(), curve
