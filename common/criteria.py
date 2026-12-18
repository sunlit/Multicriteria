"""论文 §4 的九个准则：简化版实现。

每个函数都遵守论文的统一约定：**越小越好**。
- 输入 pos: [n, 2]，是带 requires_grad 的坐标张量
- 采样版本只对传进来的 mini-batch 求和/平均
- 全量版本不传 sample 时使用所有点对/边

对照官方仓库 criteria.py，函数名与公式尽量一一对应。
"""

import math
import torch
import torch.nn.functional as F

from . import graphs


# ---------------------------------------------------------------------------
# §4.1 Stress
# ---------------------------------------------------------------------------

def stress(pos, D, W, sample=None, reduce="mean"):
    """L_ST = mean w_ij (||x_i - x_j|| - d_ij)^2

    sample: [m, 2] 的点对下标；None 表示所有 i<j。
    """
    if sample is None:
        i, j = torch.triu_indices(pos.shape[0], pos.shape[0], offset=1)
    else:
        i, j = sample[:, 0], sample[:, 1]
    dist = (pos[i] - pos[j]).norm(dim=1)
    res = W[i, j] * (dist - D[i, j]) ** 2
    return res.mean() if reduce == "mean" else res.sum()


# ---------------------------------------------------------------------------
# §4.2 Ideal edge length
# ---------------------------------------------------------------------------

def ideal_edge_length(pos, edges, sample=None, target=1.0, reduce="mean"):
    """L_IL = mean ((||x_i-x_j|| - l_ij) / l_ij)^2，默认 l_ij = 1。"""
    if sample is not None:
        e = sample
    elif edges is not None:
        e = edges
    else:
        raise ValueError("需要 edges 或 sample")
    if not torch.is_tensor(e):
        e = torch.tensor(e, dtype=torch.long)
    length = (pos[e[:, 0]] - pos[e[:, 1]]).norm(dim=1)
    res = ((length - target) / target) ** 2
    return res.mean() if reduce == "mean" else res.sum()


# ---------------------------------------------------------------------------
# §4.8 Vertex resolution
# ---------------------------------------------------------------------------

def vertex_resolution(pos, pairs, target, reduce="mean"):
    """L_VR = mean relu(1 - ||x_i-x_j|| / (r * d_max))^2

    论文里 r = 1/sqrt(n)，d_max 是当前采样点对里的最大距离（detach，
    所以它只是自适应尺度，不参与反传）。
    """
    d = (pos[pairs[:, 0]] - pos[pairs[:, 1]]).norm(dim=1)
    dmax = d.max().detach().clamp_min(1e-6)
    target_dist = (target * dmax).clamp_min(1e-6)
    res = F.relu(1 - d / target_dist) ** 2
    return res.mean() if reduce == "mean" else res.sum()


# ---------------------------------------------------------------------------
# §4.7 Angular resolution
# ---------------------------------------------------------------------------

def angular_resolution(pos, incident, reduce="mean"):
    """L_ANR：同一节点发出的两条边，夹角越小惩罚越大。

    incident: [m, 4] = (degree, center, nbr1, nbr2)
    论文用 BCE(relu((optimal - angle)/optimal), 0)，optimal = 2π/degree。
    """
    if incident.numel() == 0:
        return pos.sum() * 0.0
    deg = incident[:, 0]
    c = pos[incident[:, 1].long()]
    a = pos[incident[:, 2].long()]
    b = pos[incident[:, 3].long()]
    cos = F.cosine_similarity(a - c, b - c, dim=1).clamp(-0.999, 0.999)
    angle = torch.acos(cos)
    optimal = 2 * math.pi / deg.clamp_min(2)
    ratio = F.relu((optimal - angle) / optimal).clamp(0, 1 - 1e-6)
    res = F.binary_cross_entropy(ratio, torch.zeros_like(ratio), reduction="none")
    return res.mean() if reduce == "mean" else res.sum()


# ---------------------------------------------------------------------------
# §4.6 Aspect ratio
# ---------------------------------------------------------------------------

def aspect_ratio(pos, idx=None, target=1.0):
    """L_AR = BCE(σ2/σ1, 1)，σ 是中心化坐标矩阵的奇异值。

    目标 1:1；σ2/σ1 越接近 1，画出来越"方"。
    """
    x = pos if idx is None else pos[idx]
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    ratio = (s[1] / s[0].clamp_min(1e-9)).clamp(1e-6, 1 - 1e-6)
    return F.binary_cross_entropy(ratio, torch.ones_like(ratio))


# ---------------------------------------------------------------------------
# §4.5 Crossing angle maximization
# ---------------------------------------------------------------------------

def crossing_angle(endpoints, labels):
    """L_CAM = mean[ label * cos²θ / (1 - cos²θ) ]。

    endpoints: [P, 4, 2]，顺序 (a, b, c, d) 对应两条边 a-b、c-d。
    labels: [P]，1 表示这两条边当前真的相交。
    """
    v1 = endpoints[:, 1] - endpoints[:, 0]
    v2 = endpoints[:, 3] - endpoints[:, 2]
    cos = F.cosine_similarity(v1, v2, dim=1).clamp(-0.999, 0.999)
    return (labels * cos ** 2 / (1 - cos ** 2 + 1e-6)).mean()


# ---------------------------------------------------------------------------
# §4.9 Gabriel
# ---------------------------------------------------------------------------

def gabriel(pos, node_idx, edge_idx):
    """L_GB = mean relu(r_ij - ||x_k - c_ij||)^2。

    每条边以中点为圆心、半长为半径画圆，圆里不该有别的点。
    """
    if node_idx.numel() == 0 or edge_idx.numel() == 0:
        return pos.sum() * 0.0
    edge_pos = pos[edge_idx]                       # [m, 2, 2]
    centers = edge_pos.mean(dim=1)                 # [m, 2]
    radii = (edge_pos[:, 0] - edge_pos[:, 1]).norm(dim=1, keepdim=True) / 2
    node_pos = pos[node_idx]                       # [k, 2]
    dist = (node_pos[:, None, :] - centers[None, :, :]).norm(dim=2)
    res = F.relu(radii.view(1, -1) + 0.01 - dist) ** 2
    return res.mean()


# ---------------------------------------------------------------------------
# §4.3 Neighborhood preservation：软 k-NN 分数 + Lovász hinge
# ---------------------------------------------------------------------------

def soft_knn_scores(pos, k_per_node, adj):
    """K̂_ij = τ_i - d_ij，τ_i = (d_{i,π_k} + d_{i,π_{k+1}}) / 2。

    k_per_node: [n] 每个节点的 k（通常取该节点在图里的度）。
    返回 scores [n, n] 与 target [n, n]（邻接 + 自身）。
    """
    n = pos.shape[0]
    dist = torch.cdist(pos, pos)
    dist = dist + torch.eye(n, device=pos.device) * 1e9
    sorted_d, _ = torch.sort(dist, dim=1)
    k = k_per_node.clamp(1, n - 2).long()
    tau = (sorted_d[torch.arange(n), k - 1] + sorted_d[torch.arange(n), k]) / 2
    scores = tau[:, None] - dist
    # 对角线：把"自己"当成永远的正样本（target 里有单位阵），与官方 pred=-d+k_dist 一致
    scores.fill_diagonal_(1e3)
    target = adj + torch.eye(n, device=pos.device)
    return scores, target


def lovasz_grad(gt_sorted):
    """Berman et al. 2018, Alg. 1：Jaccard loss 的离散边际增量。"""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def _lovasz_hinge_flat(scores, labels):
    scores = scores.reshape(-1)
    labels = labels.reshape(-1)
    signs = 2.0 * labels.float() - 1.0
    errors = 1.0 - scores * signs
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    gt_sorted = labels[perm]
    grad = lovasz_grad(gt_sorted)
    return torch.dot(F.relu(errors_sorted), grad)


def lovasz_hinge(scores, labels, per_image=True):
    """分段线性、处处有次梯度的 Lovász hinge。

    scores: 任意实数分数（正 = 判为正类）
    labels: 0/1
    per_image=True 且输入是矩阵时，按行（每个节点）算 Jaccard 再平均，
    与官方 utils/lovasz_losses.py 的默认行为一致。
    """
    if per_image and scores.dim() >= 2:
        losses = [_lovasz_hinge_flat(s, l) for s, l in zip(scores, labels)]
        return torch.stack(losses).mean()
    return _lovasz_hinge_flat(scores, labels)


# ---------------------------------------------------------------------------
# 几何：线段相交（不可导的"真值"）与可微代理
# ---------------------------------------------------------------------------

def segment_crossing_labels(p):
    """p: [P, 8] = (ax,ay,bx,by,cx,cy,dx,dy)，返回 [P] 的 0/1。

    与官方 utils.utils.are_edge_pairs_crossed 完全相同的参数化写法。
    """
    p1, p2, p3, p4 = p[:, :2], p[:, 2:4], p[:, 4:6], p[:, 6:]
    a = p2 - p1
    b = p3 - p4
    c = p1 - p3
    ax, ay = a[:, 0], a[:, 1]
    bx, by = b[:, 0], b[:, 1]
    cx, cy = c[:, 0], c[:, 1]
    denom = ay * bx - ax * by
    denom = torch.where(denom.abs() < 1e-12, torch.full_like(denom, 1e-12), denom)
    alpha = (by * cx - bx * cy) / denom
    beta = (ax * cy - ay * cx) / denom
    return ((alpha > 0) & (alpha < 1) & (beta > 0) & (beta < 1)).float()


def endpoints_crossing_labels(endpoints):
    p = endpoints.reshape(-1, 8)
    return segment_crossing_labels(p)


def soft_crossing_loss(endpoints, sharpness=20.0):
    """可微的"两条线段是否相交"代理（教学版，非论文的 MLP）。

    相交 <=> orient(a,b,c) 与 orient(a,b,d) 异号，且 orient(c,d,a) 与
    orient(c,d,b) 异号。把两个乘积都压到负半轴，用 sigmoid 变成 0/1 的
    光滑替代：crossing ≈ sigmoid(-s * o1*o2) * sigmoid(-s * o3*o4)。
    """
    a, b = endpoints[:, 0], endpoints[:, 1]
    c, d = endpoints[:, 2], endpoints[:, 3]

    def cross2(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    o1 = cross2(b - a, c - a)
    o2 = cross2(b - a, d - a)
    o3 = cross2(d - c, a - c)
    o4 = cross2(d - c, b - c)

    scale = ((b - a).norm(dim=1) * (d - c).norm(dim=1)).clamp_min(1e-6) ** 2
    s1 = o1 * o2 / scale
    s2 = o3 * o4 / scale
    soft = torch.sigmoid(-sharpness * s1) * torch.sigmoid(-sharpness * s2)
    return soft.mean()


def count_crossings(pos, gd, chunk=200000):
    """精确统计当前布局的交叉数（质量度量用，不参与反传）。"""
    pairs = gd.non_incident_edge_pairs
    if pairs.numel() == 0:
        return 0
    total = 0
    with torch.no_grad():
        for start in range(0, pairs.shape[0], chunk):
            p = pairs[start:start + chunk]
            endpoints = graphs.edge_pairs_to_nodes(gd, p)
            pts = pos[endpoints.reshape(-1)].reshape(-1, 8)
            total += int(segment_crossing_labels(pts).sum().item())
    return total


def crossing_edge_pairs(pos, gd, chunk=200000):
    """返回当前真正相交的边下标对列表，用于 CAM 采样和可视化。"""
    pairs = gd.non_incident_edge_pairs
    found = []
    if pairs.numel() == 0:
        return found
    with torch.no_grad():
        for start in range(0, pairs.shape[0], chunk):
            p = pairs[start:start + chunk]
            endpoints = graphs.edge_pairs_to_nodes(gd, p)
            pts = pos[endpoints.reshape(-1)].reshape(-1, 8)
            labels = segment_crossing_labels(pts)
            idx = torch.nonzero(labels > 0).reshape(-1)
            found.extend(p[idx].tolist())
    return found
