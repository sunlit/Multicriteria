# (SGD)² 渐进式学习实验

用可以从零运行的小图、小手算和渐进式代码，学习论文 **Multicriteria Scalable Graph Drawing via Stochastic Gradient Descent, (SGD)²**。

第 10–11 步进一步联合第二篇种子论文 **Necessary but not Sufficient（PQM）** 的不可微指标代理，与标准 DR 技术做对比。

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
| 10 | [step10_pqm_sgd2.py](step10_pqm_sgd2.py) | 不可微 Jaccard + Lovász 软 kNN 代理；与 PCA / MDS / Isomap / t-SNE / Spectral 对比 |
| 11 | [step11_guardrail_sgd2.py](step11_guardrail_sgd2.py) | true-neighbor recall + neighborhood hit 双 MLP 代理；guardrail 取舍与忠实度审计 |
| 12 | [step12_mvp_data_protocol.py](step12_mvp_data_protocol.py) | B8 MVP 地基：4 个数据集、SN-Stress、真实 T/C 与 PCA/MDS/Isomap/t-SNE 基线 |
| 13 | [step13_soft_rank_trustworthiness.py](step13_soft_rank_trustworthiness.py) | 软秩手算验证、软 kNN Trustworthiness 代理、T-only 优化过程可视化 |
| 14 | [step14_soft_rank_continuity.py](step14_soft_rank_continuity.py) | Continuity 手算、软秩 C 代理、T/C/T+C 同起点对比与等权失衡量纲诊断 |
| 15 | [step15_gradient_norm_schedule.py](step15_gradient_norm_schedule.py) | 分别求两个代理梯度、cosine 诊断、梯度归一化/权重调度与三种子稳健性 |
| 16 | [step16_pareto_scan.py](step16_pareto_scan.py) | SN-Stress 纳入联合目标、10 组权重 Pareto 扫描、支配全部 sklearn 基线 |
| 17 | [step17_proxy_audit_safe_update.py](step17_proxy_audit_safe_update.py) | 代理忠实度审计（Spearman 秩相关）、safe update 检查点回滚与压力测试 |
| 18 | [step18_metric_gaming_audit.py](step18_metric_gaming_audit.py) | 轨迹背离、区域打乱攻击（C 虚高）、缩放攻击（三指标免疫） |
| 19 | [step19_mvp_report.py](step19_mvp_report.py) | 4 数据集跨数据集验证、综合分 3/4 胜出、生成 HTML 汇总报告 |

Step 12 起进入 B8 MVP 主线：先建立数据、指标和基线口径，再逐步加入软秩 T/C 代理、联合权重调度、Pareto、代理忠实度审计和轻量抗欺骗检验。

Step 3 中额外包含 **IL + ANR + VR** 三项联合实验，权重依次为 `[1, 0.5, 0.5]`；五项联合实验仍保留论文默认权重。

Step 10–11 在同一份 120 点、20 维三簇合成数据上运行，并用真实 PQM 指标（trustworthiness、continuity、Jaccard、true-neighbor recall、neighborhood hit、scale-normalized stress）独立评估，不拿代理输出当最终分数。

## 数学讲义

讲义位于 [notes](notes)：

- Step 1：[HTML](notes/01_stress_hand_calculation.html) · [PDF](notes/01_stress_hand_calculation.pdf)
- Step 2：[HTML](notes/02_sgd_unbiased.html) · [PDF](notes/02_sgd_unbiased.pdf)
- Step 3：[HTML](notes/03_multi_criteria.html) · [PDF](notes/03_multi_criteria.pdf)
- Step 10–11：[对比与选型](notes/10_11_comparison.md)
- Step 12 起：[B8 MVP 导读](notes/12_mvp_guide.md)

HTML 公式使用 MathJax 渲染，需要联网加载公式组件；PDF 可离线阅读。讲义包含公式定义、逐点手算、代码对应和实验结果解读。

## 环境安装

建议使用独立的 Python 虚拟环境：

```bash
git clone https://github.com/sunlit/Multicriteria.git
cd Multicriteria
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch numpy networkx matplotlib scikit-learn
```

Steps 1–8 和 10–11 使用上述依赖。Step 9 还需要官方源码及其依赖，见下文。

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
python run_all.py 1 2 3 4 5 6 7 8 10 11
```

只跑两篇论文的组合实验：

```bash
python step10_pqm_sgd2.py
python step11_guardrail_sgd2.py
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

如果找不到官方源码，Step 9 会打印提示并跳过，不影响 Steps 1–8 和 10–11。

## Step 10–11：两篇论文的组合

两篇种子论文分别是：

- **(SGD)²**：mini-batch 随机优化图布局准则；
- **PQM / Necessary but not Sufficient**：指出 Jaccard、trustworthiness、continuity、neighborhood hit 等指标依赖 kNN/排序/计数，不可微；论文用 MLP 代理提供梯度，并警告代理可能被“骗”。

本仓库实现两种组合：

| 组合 | 不可微指标 | 代理方式 | 结果 |
|---|---|---|---|
| Step 10 | 局部 kNN Jaccard | 软 kNN + Lovász hinge | Jaccard / trustworthiness 明显优于 stress-only baseline |
| Step 11 | true-neighbor recall、neighborhood hit | 两个 MLP $Q_\theta(x_i,y_i)$ | neighborhood hit 提升，但 Jaccard/trust 下降，体现 guardrail 取舍 |

两步都：

- 用高维欧氏距离作为 stress 目标，保证与 DR 基线可比；
- 保留 (SGD)² 的 mini-batch 采样、IL、VR 和动量 SGD；
- 用 PCA 初始化，再比较 PCA / MDS / Isomap / t-SNE / Spectral Embedding；
- 最终只用真实 PQM 评分，代理不参与报告；
- 布局图叠加高维 kNN 边，面板标题直接写出 Jaccard / Trust / NH；浅灰线越短、越集中在同类点之间，局部结构越好；
- 额外输出指标排名热力图，绿色=该指标最好，红色=最差；
- 结果文件：`out/step10_pqm_layouts.png`、`out/step11_guardrail_layouts.png`、`out/step10_metric_heatmap.png`、`out/step11_metric_heatmap.png`，Step 11 还输出 `out/step11_surrogate_fidelity.png`。

完整的全方法指标表、Step 10/11 正面对比、λ 权衡和场景选型见 [Step 10–11 对比与选型](notes/10_11_comparison.md)。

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
├── step10_pqm_sgd2.py
├── step11_guardrail_sgd2.py
├── common/
│   ├── graphs.py               图数据、图距离、初始化与采样
│   ├── criteria.py             可微准则与交叉相关实现
│   ├── metrics.py              布局质量评估指标
│   ├── viz.py                  布局与曲线绘制
│   ├── pqm.py                  PQM 指标、MLP 代理与忠实度工具
│   ├── pqm_opt.py              高维 stress + mini-batch 布局优化器
│   └── dr_benchmark.py         合成数据、kNN 图与标准 DR 基线
├── notes/                      HTML / PDF 数学讲义与 Step 10–11 对比
└── out/                        实验布局与损失曲线
```

## 阅读建议

1. 先运行当前步骤，观察终端数值和 `out` 中的图片。
2. 阅读对应讲义，核对公式与手算。
3. 修改一个变量再运行，例如学习率、batch 大小或准则权重。
4. 区分训练 loss 与评估质量 Q：例如 ANR loss 越小越好，而 `angular_resolution↑` 越大越好。
5. 最后再用 Step 9 对照官方实现，避免一开始陷入完整项目的复杂度。
6. 学完前九步后，用 Step 10–11 看两篇论文如何组合，并重点检查代理分与真实指标是否同向。

实验中的随机种子已固定；耗时数据会随机器和运行环境变化。
