# Step 10 / Step 11 对比与选型

本文比较两种“两篇论文联合”的方法：

- **Step 10 — PQM-SGD²**：不可微局部 kNN Jaccard，用软 kNN + Lovász hinge 作代理；
- **Step 11 — Guardrail-SGD²**：不可微 true-neighbor recall 与 neighborhood hit，用两个 MLP \(Q_\theta(x_i,y_i)\) 作代理。

同一份基准：120 个点、20 维、3 个高斯簇，kNN 图 \(k=8\)。标准 DR 基线为 PCA、MDS、Isomap、t-SNE、Spectral Embedding。最终评分全部使用真实 PQM，代理不参与报告。

指标方向：`Jaccard / Trust / Continuity / TrueRecall / NH` 越高越好，`Stress` 越低越好。

## 全部方法对比

| 方法 | Jaccard↑ | Trust↑ | Continuity↑ | TrueRecall↑ | NH↑ | Stress↓ |
|---|---:|---:|---:|---:|---:|---:|
| PCA | 0.1379 | 0.7368 | 0.7994 | 0.2271 | 0.7125 | 0.3983 |
| MDS | 0.1282 | 0.7312 | 0.8092 | 0.2146 | 0.6719 | **0.3491** |
| Isomap | 0.1400 | 0.7057 | 0.7968 | 0.2323 | 0.6260 | 0.4260 |
| t-SNE | **0.2729** | **0.8327** | 0.8127 | **0.4115** | 0.6010 | 0.3787 |
| Spectral | 0.1684 | 0.7063 | 0.8158 | 0.2677 | 0.6000 | 0.4217 |
| SGD² baseline | 0.1234 | 0.7256 | 0.8130 | 0.2094 | 0.7229 | 0.3546 |
| **Step 10 PQM-Lovász** | 0.1806 | 0.7540 | **0.8445** | 0.2885 | 0.6865 | 0.3869 |
| **Step 11 Guardrail-MLP** | 0.1056 | 0.7137 | 0.7961 | 0.1802 | **0.7875** | 0.3603 |

对应的布局图（浅灰线为高维 kNN 边，面板标题给出 J/T/NH）：

- [Step 10 布局图](../out/step10_pqm_layouts.png)
- [Step 11 布局图](../out/step11_guardrail_layouts.png)

## Step 10 与 Step 11 正面对比

| 维度 | Step 10 PQM-Lovász | Step 11 Guardrail-MLP |
|---|---|---|
| 不可微指标 | 局部 kNN Jaccard | true-neighbor recall + neighborhood hit |
| 代理方式 | 软 kNN + Lovász hinge | 两个 MLP \(Q_\theta(x_i,y_i)\) |
| Jaccard | **0.1806** | 0.1056 |
| Trust | **0.7540** | 0.7137 |
| Continuity | **0.8445** | 0.7961 |
| TrueRecall | **0.2885** | 0.1802 |
| NH | 0.6865 | **0.7875** |
| Stress | 0.3869 | **0.3603** |
| 核心优势 | 局部 kNN/秩保持最均衡，Jaccard 超过所有经典 DR 基线 | 标签纯度最高，适合类别分离 |
| 主要风险 | λ 增大则 stress 变差 | true-recall 代理不忠实，Jaccard/Trust 下降 |

## Step 10 的 λ 权衡

| λ | Jaccard↑ | Trust↑ | Stress↓ | 说明 |
|---:|---:|---:|---:|---|
| 0.0 | 0.1234 | 0.7256 | **0.3546** | 纯 stress baseline |
| 1.0 | 0.1616 | 0.7459 | 0.3693 | 开始改善局部结构 |
| 2.0 | 0.1806 | 0.7540 | 0.3869 | 平衡点，推荐默认 |
| 3.0 | **0.1828** | 0.7504 | 0.4087 | Jaccard 略升，stress 明显变差 |

λ 从 2 加到 3，Jaccard 只增加 `0.0022`，stress 却增加 `0.0218`，收益递减。

## 场景选型

| 场景 | 更适合 | 理由 |
|---|---|---|
| 有类别标签，主要看聚类是否纯、类别是否分离 | **Step 11** | NH `0.7875` 为全场最高，明显高于 t-SNE 的 `0.6010` |
| 无标签，重视“高维邻居在低维还在不在” | **Step 10** | Jaccard `0.1806`、Continuity `0.8445`，在可解释方法中最均衡 |
| 追求最强的局部秩保持，不要求图布局准则 | **t-SNE** | Jaccard `0.2729`、Trust `0.8327`、TrueRecall `0.4115` 均为最高 |
| 全局距离/整体形状保真最重要 | **MDS** | Stress `0.3491` 最低；若同时要 NH，可选 Step 11（`0.3603`） |
| 需要快速、线性、可解释的 baseline | **PCA** | 训练最快、确定性最强，Jaccard 也高于 MDS/Isomap |
| 需要图布局审美：边长、点分辨率、可增量加准则 | **Step 10 / Step 11** | 保留 (SGD)² 的 IL/VR 与 mini-batch 优化，纯 DR 方法没有这些约束 |
| 担心代理“刷分”，需要多指标 guardrail | **Step 11 + 真实指标审计** | 双代理 + 独立 PQM 复核；但 true-recall 代理并不忠实，不能只看代理分 |
| 只想优化一个明确的不可微集合指标 | **Step 10** | Lovász 软 kNN 与 Jaccard 目标直接对齐，比 MLP 回归更稳定 |

## 如何判断图的好坏

1. **Jaccard↑**：高维 kNN 与低维 kNN 的重合程度，最直接回答“邻居有没有丢”。
2. **Trust↑**：惩罚低维新出现的“假邻居”。
3. **Continuity↑**：惩罚高维真邻居在低维被丢掉。
4. **NH↑**：低维 kNN 中同标签的比例，看类别纯度。
5. **Stress↓**：允许整体缩放后，全局距离的保真程度。
6. **浅灰 kNN 边**：边越短、越集中在同类点之间，局部结构越好；长边跨类别说明邻居被拆散。

热力图颜色是排名（绿=该指标最好，红=最差），格子里的数字是真实值：

- [Step 10 指标排名](../out/step10_metric_heatmap.png)
- [Step 11 指标排名](../out/step11_metric_heatmap.png)

## 代理忠实度审计

Step 11 比较了“代理分变化”和“真实指标变化”：

```text
true_neighbor_recall   Δ代理=+0.0013   Δ真实=-0.0292
neighborhood_hit       Δ代理=+0.0865   Δ真实=+0.0646
```

这说明：

- true-recall 代理几乎没有推动真实指标，甚至方向相反；
- NH 代理把真实 NH 推高了，但代理分高估了增益；
- 代理只用于提供梯度，最终必须用真实 PQM 独立复核。

![Step 11 代理忠实度](../out/step11_surrogate_fidelity.png)

## 一句话结论

- **想要类别纯度高：Step 11。**
- **想要局部邻居与全局 stress 平衡：Step 10，λ=2。**
- **想要最强局部秩指标：t-SNE。**
- **想要全局距离最保真：MDS。**
- **想要快速线性 baseline：PCA。**
- **没有单一冠军，选型取决于你更在意 Jaccard、Trust/Continuity、NH 还是 Stress。**

以上结论基于 120 点、20 维、3 簇的合成基准；换到真实数据后，绝对数值和最优方法可能变化，但“局部邻居、秩保持、类别纯度、全局 stress 分开看”的判断框架仍然适用。
