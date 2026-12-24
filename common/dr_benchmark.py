"""合成高维数据 + kNN 图 + 标准 DR 基线。

Step 10/11 共用同一份基准，保证两种组合与 PCA / MDS / Isomap / t-SNE /
Spectral Embedding 在同一数据、同一 k 下比较。

数据是三维高斯簇，但特征维度 D=20，因此高维距离和二维投影的差异足够
明显；kNN 图用于 (SGD)² 的图布局目标，原始高维数据用于 PQM 评估。
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import networkx as nx
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.manifold import MDS, TSNE, Isomap, SpectralEmbedding
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import graphs, pqm

# sklearn 的 MDS / t-SNE 在某些随机初始化上会打印 matmul 数值警告，
# 但最终嵌入仍是有限值；这里只压掉这类噪声，不隐藏真正的异常。
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")


@dataclass
class Benchmark:
    X: np.ndarray
    labels: np.ndarray
    k: int
    gd: graphs.GraphData
    embeddings: dict


def knn_graph(X, k):
    """对称化 kNN 图；若断开，把各连通分量接到第 0 个分量上。"""
    n = len(X)
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(X)
    _, idx = nbrs.kneighbors(X)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i, row in enumerate(idx):
        for j in row[1:]:
            G.add_edge(i, int(j))

    if not nx.is_connected(G):
        comps = list(nx.connected_components(G))
        anchor = next(iter(comps[0]))
        for comp in comps[1:]:
            G.add_edge(anchor, next(iter(comp)))
    return G


def standard_embeddings(X, k, seed=0):
    """五种常见 DR 基线；全部中心化并统一尺度。"""
    emb = {}
    emb["PCA"] = PCA(n_components=2, random_state=seed).fit_transform(X)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        try:
            mds = MDS(n_components=2, random_state=seed, n_init=4,
                      max_iter=300, normalized_stress=False)
        except TypeError:
            mds = MDS(n_components=2, random_state=seed, n_init=4, max_iter=300)
        emb["MDS"] = mds.fit_transform(X)

        emb["Isomap"] = Isomap(n_components=2, n_neighbors=k).fit_transform(X)

        try:
            tsne = TSNE(n_components=2, perplexity=min(30, len(X) // 4),
                        init="pca", learning_rate="auto", random_state=seed,
                        max_iter=1000)
        except TypeError:
            tsne = TSNE(n_components=2, perplexity=min(30, len(X) // 4),
                        init="pca", random_state=seed, n_iter=1000)
        emb["t-SNE"] = tsne.fit_transform(X)

        emb["Spectral"] = SpectralEmbedding(
            n_components=2, n_neighbors=k, random_state=seed).fit_transform(X)

    return {name: pqm.standardize(Y) for name, Y in emb.items()}


def make_benchmark(n=120, d=20, centers=3, k=8, seed=0,
                   cluster_std=2.5, center_box=(-2.0, 2.0)):
    X, labels = make_blobs(
        n_samples=n, n_features=d, centers=centers,
        cluster_std=cluster_std, center_box=center_box,
        random_state=seed,
    )
    X = StandardScaler().fit_transform(X).astype(np.float32)
    G = knn_graph(X, k)
    gd = graphs.make_graph_data(G, with_edge_pairs=False)
    embeddings = standard_embeddings(X, k, seed=seed)
    return Benchmark(X=X, labels=labels, k=k, gd=gd, embeddings=embeddings)


def surrogate_layouts(benchmark, seed=0):
    """给代理训练用的多种参考布局：DR 结果 + 随机布局 + 扰动布局。"""
    rng = np.random.default_rng(seed)
    n = len(benchmark.X)
    layouts = dict(benchmark.embeddings)
    layouts["random"] = rng.normal(size=(n, 2))

    for name in ("PCA", "MDS", "Isomap"):
        base = benchmark.embeddings[name]
        for noise in (0.35, 0.8):
            Y = base + rng.normal(scale=noise, size=base.shape)
            layouts[f"{name}+noise{noise}"] = Y

    return {name: pqm.standardize(Y) for name, Y in layouts.items()}


def evaluate_embeddings(benchmark, embeddings):
    rows = {}
    for name, Y in embeddings.items():
        rows[name] = pqm.evaluate_pqm(
            benchmark.X, Y, labels=benchmark.labels, k=benchmark.k)
    return rows


def format_table(rows):
    """按 PQM 指标打印对比表，箭头表示越大/越小越好。"""
    import unicodedata

    def disp_width(text):
        return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1
                   for ch in str(text))

    def pad(text, width, right=False):
        text = str(text)
        gap = " " * max(0, width - disp_width(text))
        return gap + text if right else text + gap

    metrics = list(next(iter(rows.values())).keys())
    method_w = max([disp_width("method")] + [disp_width(n) for n in rows])
    col_w = {}
    for m in metrics:
        vals = []
        for vals_row in rows.values():
            arrow = "↑" if pqm.PQM_HIGHER_BETTER[m] else "↓"
            vals.append(disp_width(f"{vals_row[m]:.4f}{arrow}"))
        col_w[m] = max([disp_width(m)] + vals)

    header = pad("method", method_w) + "".join(
        "  " + pad(m, col_w[m], right=True) for m in metrics)
    lines = [header, "-" * disp_width(header)]
    for name, vals in rows.items():
        cells = []
        for m in metrics:
            arrow = "↑" if pqm.PQM_HIGHER_BETTER[m] else "↓"
            cells.append("  " + pad(f"{vals[m]:.4f}{arrow}", col_w[m], right=True))
        lines.append(pad(name, method_w) + "".join(cells))
    return "\n".join(lines)
