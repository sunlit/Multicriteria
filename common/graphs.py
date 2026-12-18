"""小图与图论预处理。

对应论文 §4 开头：所有准则都作用在同一张图上，先把它们需要的东西一次算好：
- 图距离 D（BFS，无权）
- 权重 W = 1 / D^2
- 边列表、邻接矩阵、非相邻边对、同节点出发的边对
"""

from dataclasses import dataclass
import math
import itertools

import networkx as nx
import numpy as np
import torch


@dataclass
class GraphData:
    G: nx.Graph
    k2i: dict
    i2k: dict
    D: torch.Tensor          # [n, n] 图距离
    W: torch.Tensor          # [n, n] 1 / d^2
    adj: torch.Tensor        # [n, n] 0/1 邻接
    edges: list              # [(u, v), ...] 整数下标
    edge_index: torch.Tensor # [E, 2]
    all_pairs: torch.Tensor  # [n(n-1)/2, 2] 所有 i<j 点对
    non_incident_edge_pairs: torch.Tensor  # [P, 2] 两条不共享端点的边的下标对
    incident_pairs: torch.Tensor           # [Q, 4] (degree, center, nbr1, nbr2)

    @property
    def n(self):
        return len(self.k2i)

    @property
    def m(self):
        return len(self.edges)


def make_graph_data(G: nx.Graph, with_edge_pairs=True) -> GraphData:
    """把 networkx 图预处理成张量。

    with_edge_pairs=False 时跳过 O(m²) 的非相邻边对枚举，
    大规模 scaling 实验只需要 stress / IL / VR，不需要交叉项。
    """
    G = nx.convert_node_labels_to_integers(G)
    nodes = list(G.nodes)
    n = len(nodes)
    k2i = {v: i for i, v in enumerate(nodes)}
    i2k = {i: v for v, i in k2i.items()}

    # 图距离：BFS（无权），与论文的 graph-theoretic distance 一致
    D = np.full((n, n), np.inf, dtype=np.float32)
    for s in nodes:
        lengths = nx.single_source_shortest_path_length(G, s)
        for t, d in lengths.items():
            D[k2i[s], k2i[t]] = d
    D = torch.from_numpy(D)

    # 论文 §4.1：w_ij = d_ij^{-2}，对角线置 0（我们只对 i<j 求和）
    W = 1.0 / (D ** 2 + 1e-6)
    W.fill_diagonal_(0.0)

    adj = torch.zeros((n, n), dtype=torch.float32)
    edges = []
    for u, v in G.edges:
        a, b = k2i[u], k2i[v]
        edges.append((a, b))
        adj[a, b] = adj[b, a] = 1.0

    iu = torch.triu_indices(n, n, offset=1)
    all_pairs = torch.stack([iu[0], iu[1]], dim=1)

    # 两条边不共享端点，才可能"真正相交"
    non_incident = []
    if with_edge_pairs:
        for (e1, e2) in itertools.combinations(range(len(edges)), 2):
            a, b = edges[e1]
            c, d = edges[e2]
            if len({a, b, c, d}) == 4:
                non_incident.append((e1, e2))

    # 同一节点出发的边对：(degree, center, nbr1, nbr2)
    incident = []
    for v in nodes:
        c = k2i[v]
        nbrs = [k2i[u] for u in G.neighbors(v)]
        for a, b in itertools.combinations(nbrs, 2):
            incident.append((len(nbrs), c, a, b))

    return GraphData(
        G=G, k2i=k2i, i2k=i2k, D=D, W=W, adj=adj,
        edges=edges,
        edge_index=torch.tensor(edges, dtype=torch.long) if edges else torch.zeros((0, 2), dtype=torch.long),
        all_pairs=all_pairs,
        non_incident_edge_pairs=torch.tensor(non_incident, dtype=torch.long) if non_incident else torch.zeros((0, 2), dtype=torch.long),
        incident_pairs=torch.tensor(incident, dtype=torch.float32) if incident else torch.zeros((0, 4), dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# 生成从易到难的几张图
# ---------------------------------------------------------------------------

def path_graph(n=3):
    """路径图 A-B-C-...，手算例子用。"""
    return nx.path_graph(n)


def grid_graph(rows, cols):
    """rows x cols 网格，平面图，最常用的"骨架"测试。"""
    return nx.convert_node_labels_to_integers(nx.grid_2d_graph(rows, cols))


def tree_graph(depth=5, branching=2):
    """完全二叉树：depth=5 -> 63 个点。"""
    return nx.convert_node_labels_to_integers(nx.balanced_tree(branching, depth))


def ring_graph(n=30):
    return nx.cycle_graph(n)


def complete_graph(n=6):
    """完全图 K_n：无论怎么画都必然有交叉，适合演示交叉数。"""
    return nx.complete_graph(n)


def two_communities(n_per=10, p_in=0.45, p_out=0.03, seed=0):
    """两个社区：邻居保持（NP）准则的典型输入。"""
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    G.add_nodes_from(range(2 * n_per))
    for i in range(2 * n_per):
        for j in range(i + 1, 2 * n_per):
            same = (i < n_per) == (j < n_per)
            p = p_in if same else p_out
            if rng.random() < p:
                G.add_edge(i, j)
    # 保证连通
    if not nx.is_connected(G):
        for c in nx.connected_components(G)[1:]:
            G.add_edge(next(iter(c)), 0)
    return G


# ---------------------------------------------------------------------------
# 初始化与采样
# ---------------------------------------------------------------------------

def init_pos(n, seed=0, scale=None, device="cpu"):
    """论文使用标准高斯：X ~ N(0, sqrt(n))。"""
    g = torch.Generator().manual_seed(seed)
    if scale is None:
        scale = math.sqrt(n)
    return (scale * torch.randn(n, 2, generator=g)).to(device)


def sample_pairs(gd: GraphData, m, rng=None):
    """从所有 i<j 点对中不放回抽 m 个。"""
    rng = rng or np.random.default_rng()
    total = gd.all_pairs.shape[0]
    m = min(m, total)
    idx = rng.choice(total, size=m, replace=False)
    return gd.all_pairs[torch.from_numpy(idx)]


def sample_edge_indices(gd: GraphData, m, rng=None):
    rng = rng or np.random.default_rng()
    m = min(m, gd.m)
    return rng.choice(gd.m, size=m, replace=False)


def sample_incident(gd: GraphData, m, rng=None):
    rng = rng or np.random.default_rng()
    total = gd.incident_pairs.shape[0]
    m = min(m, total)
    if total == 0:
        return gd.incident_pairs
    idx = rng.choice(total, size=m, replace=False)
    return gd.incident_pairs[torch.from_numpy(idx)]


def sample_non_incident(gd: GraphData, m, rng=None):
    rng = rng or np.random.default_rng()
    total = gd.non_incident_edge_pairs.shape[0]
    if total == 0:
        return gd.non_incident_edge_pairs
    m = min(m, total)
    idx = rng.choice(total, size=m, replace=False)
    return gd.non_incident_edge_pairs[torch.from_numpy(idx)]


def sample_nodes(gd: GraphData, m, rng=None):
    rng = rng or np.random.default_rng()
    m = min(m, gd.n)
    return rng.choice(gd.n, size=m, replace=False)


def pos_to_dict(gd: GraphData, pos):
    arr = pos.detach().cpu().numpy()
    return {gd.i2k[i]: arr[i] for i in range(gd.n)}


def edge_pairs_to_nodes(gd: GraphData, edge_pair_indices):
    """把 (edge1_idx, edge2_idx) 转成 4 个端点下标 [P, 4]。"""
    e = gd.edge_index[edge_pair_indices]
    return torch.cat([e[:, 0, :], e[:, 1, :]], dim=1)
