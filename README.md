# (SGD)² 渐进式学习实验

用可以从零运行的小图、小手算和渐进式代码，学习论文 **Multicriteria Scalable Graph Drawing via Stochastic Gradient Descent, (SGD)²**。

本仓库对应原工作区的 `src/lab`，只包含学习代码、数学讲义和实验结果，不包含论文 PDF 或完整的官方源码。官方实现见 [tiga1231/graph-drawing 的 sgd 分支](https://github.com/tiga1231/graph-drawing/tree/sgd)。

## 学习路线

| 步骤 | 文件 | 主要内容 |
|---|---|---|
| 1 | [step01_stress_gd.py](step01_stress_gd.py) | stress、autograd、手算梯度、一步 GD、二维网格布局 |
| 2 | [step02_sgd_unbiased.py](step02_sgd_unbiased.py) | mini-batch 无偏性、方差、GD vs SGD、学习率与 batch 大小 |
| 3 | [step03_multi_criteria.py](step03_multi_criteria.py) | ST / IL / VR / ANR / AR、三项联合与五项联合优化 |
| 4 | [step04_weight_schedule.py](step04_weight_schedule.py) | 平滑权重调度、固定权重的问题、准则之间的冲突 |
| 5 | [step05_soft_knn_lovasz.py](step05_soft_knn_lovasz.py) | 软 kNN、Lovász hinge、邻域保持 NP |
| 6 | [step06_crossing_surrogate.py](step06_crossing_surrogate.py) | 不可导交叉数、软方向代理、在线 MLP 交叉传感器 |
| 7 | [step07_safe_update.py](step07_safe_update.py) | 逐节点试挪与撤销、safe update、平面性保护 |
| 8 | [step08_full_framework.py](step08_full_framework.py) | Criterion + SGD2 + 采样器 + 退火的完整简化框架 |
| 9 | [step09_compare_official.py](step09_compare_official.py) | 与官方 `criteria.py` 数值对拍，并运行官方 `GD2` |

Step 3 中额外包含 **IL + ANR + VR** 三项联合实验，权重依次为 `[1, 0.5, 0.5]`；五项联合实验仍保留论文默认权重。

## 数学讲义

讲义位于 [notes](notes)：

- Step 1：[HTML](notes/01_stress_hand_calculation.html) · [PDF](notes/01_stress_hand_calculation.pdf)
- Step 2：[HTML](notes/02_sgd_unbiased.html) · [PDF](notes/02_sgd_unbiased.pdf)
- Step 3：[HTML](notes/03_multi_criteria.html) · [PDF](notes/03_multi_criteria.pdf)

HTML 公式使用 MathJax 渲染，需要联网加载公式组件；PDF 可离线阅读。讲义包含公式定义、逐点手算、代码对应和实验结果解读。

## 环境安装

建议使用独立的 Python 虚拟环境：

```bash
git clone https://github.com/sunlit/Multicriteria.git
cd Multicriteria
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch numpy networkx matplotlib
```

Steps 1–8 使用上述依赖。Step 9 还需要官方源码及其依赖，见下文。

## 运行

查看学习路线：

```bash
python 00_index.py
```

运行单个步骤：

```bash
python step01_stress_gd.py
python step02_sgd_unbiased.py
python step03_multi_criteria.py
```

运行指定步骤：

```bash
python run_all.py 1 2 3
```

运行不依赖官方源码的全部实验：

```bash
python run_all.py 1 2 3 4 5 6 7 8
```

所有结果图保存在 [out](out)。绘图使用 Matplotlib 的非交互后端，运行脚本时不会弹出窗口。

## Step 9：连接官方源码

`step09_compare_official.py` 默认在本仓库的**同级目录**查找 `repo`。在本仓库目录中执行：

```bash
cd ..
git clone --branch sgd https://github.com/tiga1231/graph-drawing.git repo
cd Multicriteria
source .venv/bin/activate
python step09_compare_official.py
```

目标目录结构为：

```text
父目录/
├── Multicriteria/   本学习仓库
└── repo/            官方 graph-drawing 的 sgd 分支
```

如果找不到官方源码，Step 9 会打印提示并跳过，不影响 Steps 1–8。

## 目录结构

```text
.
├── 00_index.py                 学习路线与讲义入口
├── run_all.py                  按顺序运行实验
├── step01_stress_gd.py
├── step02_sgd_unbiased.py
├── step03_multi_criteria.py
├── step04_weight_schedule.py
├── step05_soft_knn_lovasz.py
├── step06_crossing_surrogate.py
├── step07_safe_update.py
├── step08_full_framework.py
├── step09_compare_official.py
├── common/
│   ├── graphs.py               图数据、图距离、初始化与采样
│   ├── criteria.py             可微准则与交叉相关实现
│   ├── metrics.py              布局质量评估指标
│   └── viz.py                  布局与曲线绘制
├── notes/                      HTML / PDF 数学讲义
└── out/                        实验布局与损失曲线
```

## 阅读建议

1. 先运行当前步骤，观察终端数值和 `out` 中的图片。
2. 阅读对应讲义，核对公式与手算。
3. 修改一个变量再运行，例如学习率、batch 大小或准则权重。
4. 区分训练 loss 与评估质量 Q：例如 ANR loss 越小越好，而 `angular_resolution↑` 越大越好。
5. 最后再用 Step 9 对照官方实现，避免一开始陷入完整项目的复杂度。

实验中的随机种子已固定；耗时数据会随机器和运行环境变化。
