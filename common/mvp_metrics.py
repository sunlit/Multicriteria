"""B8 MVP 的指标层：SN-Stress、T、C 与 guardrail。

- `scale_normalized_stress_torch` 是训练用的可微版本；
- `evaluate_mvp` 用真实（不可微）指标评估，代理分永远不进报告；
- NH 只作为 guardrail，因为它是标签依赖指标，不作为无监督训练目标。
"""

from __future__ import annotations

import numpy as np
import torch

from . import pqm

MVP_PRIMARY = ["scale_normalized_stress", "trustworthiness", "continuity"]
MVP_GUARDRAILS = ["jaccard", "true_neighbor_recall", "neighborhood_hit"]
MVP_ALL = MVP_PRIMARY + MVP_GUARDRAILS


def high_dim_distance_torch(X):
    X = torch.as_tensor(X, dtype=torch.float32)
    return torch.cdist(X, X)


def scale_normalized_stress_torch(pos, D, sample=None, eps=1e-8):
    """可微的 scale-normalized stress。

    s* = argmin_s Σ(d_X - s·d_Y)² 有闭式解；在最优 s 处对 s 的导数
    为零，所以这里 detach s，只让残差对坐标反传。
    """
    if sample is None:
        i, j = torch.triu_indices(pos.shape[0], pos.shape[0], offset=1)
    else:
        i, j = sample[:, 0], sample[:, 1]

    dx = D[i, j]
    dy = (pos[i] - pos[j]).norm(dim=1)
    s = (dx * dy).sum() / (dy * dy).sum().clamp_min(eps)
    s = s.detach()
    residual = dx - s * dy
    num = (residual ** 2).mean()
    den = (dx ** 2).mean().clamp_min(eps)
    return torch.sqrt(num / den)


def evaluate_mvp(X, Y, k, labels=None):
    """真实指标评估；主指标在前，guardrail 在后。"""
    raw = pqm.evaluate_pqm(X, Y, labels=labels, k=k)
    out = {name: raw[name] for name in MVP_PRIMARY}
    for name in MVP_GUARDRAILS:
        if name in raw:
            out[name] = raw[name]
    return out


def scale_invariance_error(X, Y, k):
    """缩放/平移后 SN-Stress 应该几乎不变，用于 Step 12 自检。"""
    a = pqm.scale_normalized_stress(X, Y)
    b = pqm.scale_normalized_stress(X, np.asarray(Y) * 17.0 + 3.5)
    return abs(a - b)


# ---------------------------------------------------------------------------
# 软秩与 Trustworthiness 代理（Step 13）
# ---------------------------------------------------------------------------

def high_dim_targets(X, k):
    """预计算高维 kNN、硬秩与“非高维邻居”掩码。

    返回的 D/NX/rank/outside 都 detach，训练时只作为常数目标。
    """
    Xt = torch.as_tensor(X, dtype=torch.float32)
    D = torch.cdist(Xt, Xt)
    n = Xt.shape[0]
    D_np = D.detach().numpy().copy()
    np.fill_diagonal(D_np, np.inf)

    order = np.argsort(D_np, axis=1)[:, :k]
    NX = np.zeros((n, n), dtype=bool)
    NX[np.arange(n)[:, None], order] = True

    full_order = np.argsort(D_np, axis=1)
    rank = np.empty((n, n), dtype=np.float32)
    rank[np.arange(n)[:, None], full_order] = np.arange(1, n + 1)
    rank[np.arange(n), np.arange(n)] = n + 1

    outside = (~NX) & (~np.eye(n, dtype=bool))
    return (
        D.detach(),
        torch.as_tensor(NX),
        torch.as_tensor(rank),
        torch.as_tensor(outside),
    )


def soft_rank_matrix(pos, tau, anchors=None):
    """低维软秩矩阵，返回 [B, n] 与低维距离矩阵。

    r̃_Y(i,j) = 1 + Σ_{l≠i,j} σ((d_Y(i,l)-d_Y(i,j))/τ)

    τ→0 时，它逼近“比 j 更近的点数 + 1”，即硬秩。
    """
    n = pos.shape[0]
    if anchors is None:
        anchors = torch.arange(n)
    anchors = torch.as_tensor(anchors, dtype=torch.long)
    Dy = torch.cdist(pos, pos)
    eye = torch.eye(n, dtype=torch.bool)
    rows = []
    for i in anchors:
        d_i = Dy[i]
        diff = d_i.unsqueeze(0) - d_i.unsqueeze(1)
        soft = torch.sigmoid(diff / tau)
        exclude = eye.clone()
        exclude[i, :] = True
        soft = soft.masked_fill(exclude, 0.0)
        rows.append(1.0 + soft.sum(dim=0))
    return torch.stack(rows, dim=0), Dy


def soft_knn_threshold(Dy, k):
    """第 k 与第 k+1 近邻距离的中点，作为软 kNN 的门槛 θ_k(i)。"""
    sorted_d, _ = torch.sort(Dy, dim=1)
    return 0.5 * (sorted_d[:, k - 1] + sorted_d[:, k])


def soft_trustworthiness_loss(pos, targets, k, tau_k=0.5, anchors=None):
    """软 kNN Trustworthiness 代理。

    K̂_ij = σ((θ_k(i)-d_Y(i,j))/τ_K)
    L_T = 1/(B·k) Σ_i Σ_{j∉N_X(i)} K̂_ij · max(r_X(i,j)-k, 0)

    这里用“距离门槛”而不是直接用软秩值做成员度：
    随机布局下每个点也大约有 k 个高成员度邻居，loss 才有下降信号。
    软秩仍保留给手算图与 Step 14 的 Continuity 使用。
    """
    D, NX, rank_X, outside = targets
    n = pos.shape[0]
    if anchors is None:
        anchors = torch.arange(n)
    anchors = torch.as_tensor(anchors, dtype=torch.long)

    Dy = torch.cdist(pos, pos)
    theta = soft_knn_threshold(Dy, k)
    eye = torch.eye(n, dtype=torch.bool)
    total = pos.new_zeros(())
    for i in anchors:
        k_hat = torch.sigmoid((theta[i] - Dy[i]) / tau_k)
        k_hat = k_hat.masked_fill(eye[i], 0.0)
        penalty = torch.relu(rank_X[i] - k)
        weight = outside[i].to(pos.dtype) * penalty
        total = total + (k_hat * weight).sum()
    return total / (len(anchors) * k)


def soft_continuity_loss(pos, targets, k, tau=0.5, tau_k=0.5,
                         anchors=None):
    """软秩 Continuity 代理。

    L_C = 1/(B·k) Σ_i Σ_{j∈N_X(i)}
          (1-K̂_ij) · max(r̃_Y(i,j)-k, 0)

    与 T 相反：C 罚“高维真邻居在低维被推出 kNN”。
    这里必须用低维软秩 r̃_Y，才能对“被推到第几位”求导。
    """
    D, NX, rank_X, outside = targets
    n = pos.shape[0]
    if anchors is None:
        anchors = torch.arange(n)
    anchors = torch.as_tensor(anchors, dtype=torch.long)

    soft_rank, Dy = soft_rank_matrix(pos, tau, anchors=anchors)
    theta = soft_knn_threshold(Dy, k)
    total = pos.new_zeros(())
    for row, i in enumerate(anchors):
        k_hat = torch.sigmoid((theta[i] - Dy[i]) / tau_k)
        penalty = torch.relu(soft_rank[row] - k)
        weight = NX[i].to(pos.dtype) * penalty
        total = total + ((1.0 - k_hat) * weight).sum()
    return total / (len(anchors) * k)

