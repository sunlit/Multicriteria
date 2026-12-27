"""B8 MVP 数据集：2 个合成 + 2 个 sklearn 真实数据。

统一约定：
- X 已经标准化为 float32，形状 [n, d]；
- labels 用于 guardrail（Neighborhood Hit），不进入无监督训练目标；
- k 是该数据集默认的 kNN 规模；
- 所有采样都由 seed 控制，保证 Step 12–19 可复现。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import (
    load_digits,
    load_iris,
    make_s_curve as sk_make_s_curve,
    make_swiss_roll as sk_make_swiss_roll,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    labels: np.ndarray
    k: int
    note: str = ""

    @property
    def n(self):
        return len(self.X)

    @property
    def d(self):
        return self.X.shape[1]


def _standardize(X):
    return StandardScaler().fit_transform(X).astype(np.float32)


def _quantile_labels(t, bins=4):
    edges = np.quantile(t, np.linspace(0.0, 1.0, bins + 1)[1:-1])
    return np.digitize(t, edges).astype(np.int64)


def make_swiss_roll(n=600, noise=0.1, seed=0):
    X, t = sk_make_swiss_roll(n_samples=n, noise=noise, random_state=seed)
    return Dataset(
        name="Swiss Roll",
        X=_standardize(X),
        labels=_quantile_labels(t),
        k=10,
        note="3D 流形；标签按 t 的分位数离散化，仅用于 guardrail",
    )


def make_s_curve_data(n=600, noise=0.1, seed=0):
    X, t = sk_make_s_curve(n_samples=n, noise=noise, random_state=seed)
    return Dataset(
        name="S-Curve",
        X=_standardize(X),
        labels=_quantile_labels(t),
        k=10,
        note="3D 流形；标签按 t 的分位数离散化，仅用于 guardrail",
    )


def load_iris_data():
    data = load_iris()
    return Dataset(
        name="Iris",
        X=_standardize(data.data),
        labels=data.target.astype(np.int64),
        k=10,
        note="150×4，3 类",
    )


def load_digits_data(n=600, seed=0):
    data = load_digits()
    X_train, _, y_train, _ = train_test_split(
        data.data, data.target, train_size=n, stratify=data.target,
        random_state=seed,
    )
    return Dataset(
        name=f"Digits-{n}",
        X=_standardize(X_train),
        labels=y_train.astype(np.int64),
        k=10,
        note=f"{n}×64，10 类，分层抽样",
    )


def default_datasets(seed=0):
    """MVP 的 4 个数据集：2 个合成 + 2 个真实。"""
    return [
        make_swiss_roll(seed=seed),
        make_s_curve_data(seed=seed),
        load_iris_data(),
        load_digits_data(seed=seed),
    ]
