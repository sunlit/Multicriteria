"""绘图工具：统一中文字体、画布局、画损失曲线。

所有图保存到 lab/out/，脚本本身不弹窗（适合在终端一步步跑）。
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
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
               crossings=None, show_axes=False, node_labels=None, node_colors=None):
    """在给定 ax 上画一张 node-link 图。

    crossings: 可选的 [(i,j), ...] 边下标对，用红色画出交叉的边。
    show_axes: True 时保留坐标轴、刻度和网格，方便读坐标。
    node_labels: 可选的节点标签列表，例如 ["A", "B", ...]。
    node_colors: 可选的节点颜色列表；不传则统一蓝色。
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
        for i, label in enumerate(node_labels):
            ax.annotate(
                str(label), (pos[i, 0], pos[i, 1]),
                textcoords="offset points", xytext=(7, 6),
                fontsize=9, fontweight="bold", color="#1f2430", zorder=4,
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


def plot_grid(images, name, ncols=3, figsize=None):
    """images: [(gd, pos, title, crossings), ...] 拼成一张对比图。"""
    _ensure_dir()
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    figsize = figsize or (4 * ncols, 4 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    for ax, (gd, pos, title, crossings) in zip(axes, images):
        draw_graph(gd, pos, ax, title, crossings=crossings)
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
