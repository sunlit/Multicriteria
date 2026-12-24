"""PQM 指标与可微代理。

对应第二篇种子论文：Machado, Behrisch & Telea, "Necessary but not Sufficient",
CGF 44(3), 2025。

论文的核心观察是：多数投影质量指标（PQM）依赖 kNN、排序、计数，不能直接
对低维坐标求导。论文的做法是训练一个 MLP Q_θ(x_i, y_i) 去回归局部指标
μ_i，再用 Q_θ 的梯度去推动投影。本模块提供一个小而可读的实现：

- 不可微指标：local kNN Jaccard、true-neighbor recall、neighborhood hit；
- 全局评估：trustworthiness、continuity、Jaccard、NH、scale-normalized stress；
- 代理：MetricSurrogate + train_surrogate。

注意：代理只用于提供梯度。最终报告必须用真实指标重新计算，不能拿代理
输出当分数。这是第二篇论文反复强调的评估纪律。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.manifold import trustworthiness
from sklearn.metrics import pairwise_distances


# ---------------------------------------------------------------------------
# 基础距离与 kNN
# ---------------------------------------------------------------------------

def pairwise(A):
    return pairwise_distances(np.asarray(A), metric="euclidean")


def knn_indices(D, k):
    """返回每行最近的 k 个下标，不含自身。"""
    D = np.array(D, dtype=float, copy=True)
    np.fill_diagonal(D, np.inf)
    k = min(k, D.shape[0] - 1)
    return np.argsort(D, axis=1)[:, :k]


def standardize(Y):
    """中心化后除以整体标准差，保持 x/y 的相对尺度。"""
    Y = np.asarray(Y, dtype=np.float32)
    Y = Y - Y.mean(axis=0, keepdims=True)
    scale = float(Y.std()) + 1e-8
    return Y / scale


# ---------------------------------------------------------------------------
# 局部（逐点）不可微指标
# ---------------------------------------------------------------------------

def local_jaccard(X, Y, k=8):
    """每个点的低维 kNN 与高维 kNN 的 Jaccard 相似度。"""
    NX = knn_indices(pairwise(X), k)
    NY = knn_indices(pairwise(Y), k)
    out = np.empty(len(NX), dtype=np.float32)
    for i in range(len(NX)):
        a, b = set(NX[i]), set(NY[i])
        out[i] = len(a & b) / max(1, len(a | b))
    return out


def local_true_recall(X, Y, k=8):
    """高维 kNN 中有多少仍落在低维 kNN 里（continuity 的简化局部版）。"""
    NX = knn_indices(pairwise(X), k)
    NY = knn_indices(pairwise(Y), k)
    out = np.empty(len(NX), dtype=np.float32)
    for i in range(len(NX)):
        out[i] = len(set(NX[i]) & set(NY[i])) / max(1, len(NX[i]))
    return out


def local_neighborhood_hit(Y, labels, k=8):
    """低维 kNN 中与中心点同标签的比例（标签纯度）。"""
    NY = knn_indices(pairwise(Y), k)
    labels = np.asarray(labels)
    out = np.empty(len(NY), dtype=np.float32)
    for i in range(len(NY)):
        out[i] = float(np.mean(labels[NY[i]] == labels[i]))
    return out


# ---------------------------------------------------------------------------
# 全局 PQM（用于独立评估，不参与优化）
# ---------------------------------------------------------------------------

def global_trustworthiness(X, Y, k=8):
    return float(trustworthiness(np.asarray(X), np.asarray(Y), n_neighbors=k))


def global_continuity(X, Y, k=8):
    """标准 continuity 公式：惩罚"高维是近邻、低维却没排进 kNN"的点。

    与 trustworthiness 的区别：trustworthiness 看低维新闯入者在高维的秩；
    continuity 看高维近邻在低维的秩，所以秩要在 Y 上算。
    """
    n = len(X)
    DX = pairwise(X)
    DY = pairwise(Y)
    NX = knn_indices(DX, k)
    NY = knn_indices(DY, k)

    rank_y = np.argsort(np.argsort(DY, axis=1), axis=1)  # 0-based，对 j!=i 即 1-based 秩
    total = 0.0
    for i in range(n):
        for j in set(NX[i]) - set(NY[i]):
            total += float(rank_y[i, j] - k)

    denom = n * k * (2 * n - 3 * k - 1)
    return float(np.clip(1.0 - 2.0 * total / max(denom, 1), 0.0, 1.0))


def scale_normalized_stress(X, Y):
    """先求最优缩放 s*，再算 stress；对整体缩放不敏感。"""
    DX = pairwise(X)
    DY = pairwise(Y)
    iu = np.triu_indices(len(X), 1)
    dx = DX[iu]
    dy = DY[iu]
    s = float(np.dot(dx, dy) / max(np.dot(dy, dy), 1e-12))
    num = float(np.sum((dx - s * dy) ** 2))
    den = float(np.sum(dx ** 2))
    return float(np.sqrt(num / max(den, 1e-12)))


PQM_HIGHER_BETTER = {
    "trustworthiness": True,
    "continuity": True,
    "jaccard": True,
    "true_neighbor_recall": True,
    "neighborhood_hit": True,
    "scale_normalized_stress": False,
}


def evaluate_pqm(X, Y, labels=None, k=8):
    """用真实（不可微）指标评估一个二维嵌入。"""
    d = {
        "trustworthiness": global_trustworthiness(X, Y, k),
        "continuity": global_continuity(X, Y, k),
        "jaccard": float(local_jaccard(X, Y, k).mean()),
        "true_neighbor_recall": float(local_true_recall(X, Y, k).mean()),
        "scale_normalized_stress": scale_normalized_stress(X, Y),
    }
    if labels is not None:
        d["neighborhood_hit"] = float(local_neighborhood_hit(Y, labels, k).mean())
    return d


# ---------------------------------------------------------------------------
# 可微代理
# ---------------------------------------------------------------------------

class MetricSurrogate(nn.Module):
    """Q_θ(x_i, y_i) → 局部指标预测值，输出经过 sigmoid 限制在 [0,1]。"""

    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def surrogate_features(X, Y):
    """把高维坐标和标准化后的低维坐标拼成逐点特征。"""
    X = torch.as_tensor(X, dtype=torch.float32)
    Y = torch.as_tensor(standardize(Y), dtype=torch.float32)
    return torch.cat([X, Y], dim=1)


def local_targets(X, Y, target, labels=None, k=8):
    if target == "jaccard":
        return local_jaccard(X, Y, k)
    if target == "true_recall":
        return local_true_recall(X, Y, k)
    if target == "neighborhood_hit":
        if labels is None:
            raise ValueError("neighborhood_hit 需要 labels")
        return local_neighborhood_hit(Y, labels, k)
    raise ValueError(f"未知代理目标：{target}")


def train_surrogate(X, layouts, target, labels=None, k=8, epochs=400,
                    hidden=64, lr=1e-3, seed=0, val_every=4):
    """用多种参考布局训练一个局部指标代理。

    layouts: {name: Y}；每第 val_every 个布局留作验证，避免只在一种
    投影上拟合。返回 (model, info)。
    """
    names = list(layouts)
    val_names = set(names[::val_every])
    train_feats, train_targets = [], []
    val_feats, val_targets = [], []

    for name in names:
        Y = standardize(layouts[name])
        feat = surrogate_features(X, Y)
        targ = torch.as_tensor(
            local_targets(X, Y, target, labels=labels, k=k),
            dtype=torch.float32,
        )
        if name in val_names:
            val_feats.append(feat)
            val_targets.append(targ)
        else:
            train_feats.append(feat)
            train_targets.append(targ)

    x_train = torch.cat(train_feats, dim=0)
    y_train = torch.cat(train_targets, dim=0)
    x_val = torch.cat(val_feats, dim=0)
    y_val = torch.cat(val_targets, dim=0)

    torch.manual_seed(seed)
    model = MetricSurrogate(x_train.shape[1], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        pred = model(x_train)
        loss = loss_fn(pred, y_train)
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        train_mae = float((model(x_train) - y_train).abs().mean())
        val_mae = float((model(x_val) - y_val).abs().mean())
        pred_std = float(model(x_train).std())

    info = {
        "target": target,
        "train_mae": train_mae,
        "val_mae": val_mae,
        "pred_std": pred_std,
        "n_train": int(x_train.shape[0]),
        "n_val": int(x_val.shape[0]),
    }
    return model, info


def surrogate_mean(model, X, Y):
    """当前布局在代理下的平均预测分；对 Y 可导。"""
    Xs = torch.as_tensor(X, dtype=torch.float32)
    Ys = standardize_torch(Y)
    return model(torch.cat([Xs, Ys], dim=1)).mean()


def standardize_torch(Y):
    Y = Y - Y.mean(dim=0, keepdim=True)
    return Y / (Y.std() + 1e-8)
