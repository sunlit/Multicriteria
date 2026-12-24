"""绘图工具：统一中文字体、画布局、画损失曲线。

所有图保存到 lab/out/，脚本本身不弹窗（适合在终端一步步跑）。
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
import numpy as np

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")

# 节点配色（最多 10 个，够本 lab 的小图用）
PALETTE = [
    "#2f6fed", "#e5484d", "#0f9d8a", "#b7791f", "#7c5cff",
    "#d6409f", "#2aa6d8", "#6b7a8f", "#8a5a2b", "#4c9f38",
]


def _ensure_dir():
    os.makedirs(OUT_DIR, exist_ok=True)


def draw_graph(gd, pos, ax=None, title="", node_size=60, edge_width=1.0,
               crossings=None, show_axes=False, node_labels=None, node_colors=None,
               label_fontsize=9, label_inside=False):
    """在给定 ax 上画一张 node-link 图。

    crossings: 可选的 [(i,j), ...] 边下标对，用红色画出交叉的边。
    show_axes: True 时保留坐标轴、刻度和网格，方便读坐标。
    node_labels: 可选的节点标签列表，例如 ["A", "B", ...]。
    node_colors: 可选的节点颜色列表；不传则统一蓝色。
    label_inside: True 时标签写在节点内部（适合给密集图编号）。
    """
    pos = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos)
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))

    for a, b in gd.edges:
        ax.plot([pos[a, 0], pos[b, 0]], [pos[a, 1], pos[b, 1]],
                color="#9aa4b2", lw=edge_width, zorder=1)
    if crossings:
        for e1, e2 in crossings:
            for e in (e1, e2):
                a, b = gd.edges[e]
                ax.plot([pos[a, 0], pos[b, 0]], [pos[a, 1], pos[b, 1]],
                        color="#e5484d", lw=edge_width + 0.8, zorder=2)
    ax.scatter(pos[:, 0], pos[:, 1], s=node_size,
               c=node_colors if node_colors is not None else "#2f6fed",
               zorder=3, edgecolors="white", linewidths=0.6)

    if node_labels is not None:
        if label_inside:
            for i, label in enumerate(node_labels):
                ax.annotate(
                    str(label), (pos[i, 0], pos[i, 1]),
                    ha="center", va="center", fontsize=label_fontsize,
                    fontweight="bold", color="white", zorder=5,
                    path_effects=[pe.withStroke(linewidth=1.2,
                                                foreground="#1f2430")],
                )
        else:
            for i, label in enumerate(node_labels):
                ax.annotate(
                    str(label), (pos[i, 0], pos[i, 1]),
                    textcoords="offset points", xytext=(7.0, 6.0),
                    ha="left", va="baseline", fontsize=label_fontsize,
                    fontweight="bold", color="#1f2430", zorder=4,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
                )

    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    if show_axes:
        ax.axis("on")
        ax.set_xlabel("x", fontsize=9)
        ax.set_ylabel("y", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.3, linewidth=0.6)
        ax.axhline(0, color="#c9d2e3", lw=0.8, zorder=0)
        ax.axvline(0, color="#c9d2e3", lw=0.8, zorder=0)
    else:
        ax.axis("off")
    return ax


def save_layout(gd, pos, name, title="", crossings=None, figsize=(4, 4),
                show_axes=False, node_labels=None, node_colors=None):
    _ensure_dir()
    fig, ax = plt.subplots(figsize=figsize)
    draw_graph(gd, pos, ax, title, crossings=crossings, show_axes=show_axes,
               node_labels=node_labels, node_colors=node_colors)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_embedding_grid(embeddings, labels, name, ncols=4, figsize=None,
                        title="", edges=None, max_edges=300,
                        subtitles=None, edge_alpha=0.28, footer=""):
    """把若干二维嵌入画成散点对比图，颜色表示真实类别。

    edges: 可选的 [m, 2] 边表（通常是高维 kNN 图）；浅灰线叠加在散点上，
           用来观察"高维邻居在低维是否仍然相邻"。
    subtitles: 可选的 {方法名: 副标题}，例如把 PQM 指标写在面板标题下。
    footer: 可选的图底说明。
    """
    _ensure_dir()
    names = list(embeddings)
    n = len(names)
    nrows = int(np.ceil(n / ncols))
    figsize = figsize or (3.4 * ncols, 3.2 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    labels = np.asarray(labels)
    uniq = list(dict.fromkeys(labels.tolist()))
    color_map = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(uniq)}
    colors = [color_map[v] for v in labels]

    edge_arr = None
    if edges is not None:
        edge_arr = (edges.detach().cpu().numpy()
                    if hasattr(edges, "detach") else np.asarray(edges))
        if edge_arr.ndim == 2 and edge_arr.shape[0] == 2 and edge_arr.shape[1] != 2:
            edge_arr = edge_arr.T
        if max_edges and len(edge_arr) > max_edges:
            rng = np.random.default_rng(0)
            edge_arr = edge_arr[rng.choice(len(edge_arr), max_edges,
                                           replace=False)]

    for ax, key in zip(axes, names):
        Y = np.asarray(embeddings[key])
        if edge_arr is not None and len(edge_arr):
            segments = [[Y[i], Y[j]] for i, j in edge_arr]
            ax.add_collection(LineCollection(
                segments, colors="#7f8a9e", linewidths=0.45,
                alpha=edge_alpha, zorder=1))
        ax.scatter(Y[:, 0], Y[:, 1], c=colors, s=20, alpha=0.9,
                   edgecolors="white", linewidths=0.35, zorder=3)
        panel_title = key
        if subtitles and key in subtitles:
            panel_title = f"{key}\n{subtitles[key]}"
        ax.set_title(panel_title, fontsize=9)
        ax.set_aspect("equal")
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if footer:
        fig.subplots_adjust(bottom=0.09)
        fig.text(0.5, 0.015, footer, ha="center", va="bottom",
                 fontsize=9, color="#5b6472")
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_metric_heatmap(rows, name, metrics=None, higher_better=None,
                        title=""):
    """用"排名热力图"比较多个方法的多项指标。

    rows: {method: {metric: value}}
    颜色表示该指标上的排名（1=最好，绿色；最后=红色），格子里的数字是真实值。
    """
    _ensure_dir()
    methods = list(rows)
    metrics = metrics or list(next(iter(rows.values())).keys())
    higher_better = higher_better or {
        m: m != "scale_normalized_stress" for m in metrics}

    values = np.array([[rows[method][m] for m in metrics] for method in methods])
    ranks = np.zeros_like(values, dtype=float)
    for j, metric in enumerate(metrics):
        order = np.argsort(values[:, j] if not higher_better[metric]
                           else -values[:, j])
        for rank, idx in enumerate(order, start=1):
            ranks[idx, j] = rank

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    im = ax.imshow(ranks, cmap="RdYlGn_r", aspect="auto",
                   vmin=1, vmax=len(methods))
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=9)
    for i in range(len(methods)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center",
                    fontsize=8.5, color="#1f2430")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("rank (1 = best)", fontsize=9)
    if title:
        ax.set_title(title, fontsize=11, pad=12)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_curves(series, name, xlabel="iteration", ylabel="value", title="",
                logy=False, logx=False):
    """series: {label: [(x, y), ...] 或 [y, ...]}"""
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, pts in series.items():
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 1:
            pts = np.stack([np.arange(len(pts)), pts], axis=1)
        ax.plot(pts[:, 0], pts[:, 1], label=label, lw=1.6)
    if logy:
        ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_grid(images, name, ncols=3, figsize=None, node_labels=None,
              label_fontsize=9, label_inside=False, node_size=60):
    """images: [(gd, pos, title, crossings), ...] 拼成一张对比图。

    node_labels: 可选的节点标签列表，会画到每一张子图上。
    label_inside: True 时标签写在节点内部。
    """
    _ensure_dir()
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    figsize = figsize or (4 * ncols, 4 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    for ax, (gd, pos, title, crossings) in zip(axes, images):
        draw_graph(gd, pos, ax, title, crossings=crossings, node_size=node_size,
                   node_labels=node_labels, label_fontsize=label_fontsize,
                   label_inside=label_inside)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
