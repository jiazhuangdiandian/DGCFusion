# 各模态自身伪监督与融合优先梯度

## 本版本监督的对象

本版本分别预测 `D_v^k` 和 `D_i^k`，每路各阶段预测只使用自身教师 `d_v` 或 `d_i` 监督。教师、有效掩码和归一化证据均停止梯度，不作为可学习目标。两教师不求均值、不生成共同监督图，也不使用旧版两教师最小值/最大值形成的共同区间。

`PSEUDO_SUPERVISION='relation_interval'` 是沿用的配置名称；在本版本中，interval 特指**自身教师值 ± 容差的允许带**。它不是统计置信区间，也不是两路教师预测跨度。保留此名称便于训练配置比较，不应据此误读为旧版的共同区间算法。

## 本路局部顺序约束

对每路有效教师图，在水平、垂直及两个对角方向上使用间距 1、2、4 的像素对 `(p,q)`，计算 `Δd_m = d_m(q)-d_m(p)`。两端有效且 `|Δd_m| > ORDER_EPSILON` 才认为该教师给出明确方向 `s_m=sign(Δd_m)`；小差异不被当作“应当相等”。各阶段预测对明确方向使用排序损失：

```text
L_rank,m = mean_k mean_candidate_pairs
           supported(p,q) ReLU(margin - s_m(p,q)(D_m^k(q)-D_m^k(p)))
```

分母采用有效候选像素对数量，未通过差异阈值的关系贡献零，不按支持关系重新归一化以放大少量证据。没有有效候选时损失为零。该分支不会因为另一模态教师给出相反方向，就回归两者均值；各路保留自身证据。这也意味着错误的单源局部顺序仍可能带来错误监督，不能把“独立监督”解释为误差已经解决。

局部深度排序蒸馏已有先例，例如 Wang 等的 [SparseNeRF，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Wang_SparseNeRF_Distilling_Depth_Ranking_for_Few-shot_Novel_View_Synthesis_ICCV_2023_paper.pdf)。本包不实现 NeRF，不宣称排序蒸馏本身为新方法。

## 本路弱数值允许带

对每路有效像素，允许预测在本路教师值的容差带内变化：

```text
L_interval,m = mean_k masked_mean(
    ReLU(d_m-tolerance-D_m^k) + ReLU(D_m^k-d_m-tolerance))
```

带内没有数值惩罚，不要求精确等于教师；但带可能仍围绕错误预测，因此这是弱化复制要求，不是证明教师可靠。默认 `tolerance=0.03`，归一化空间中的数值不能解释为物理距离。

每路先对各阶段损失等权平均，再对两路等权平均；完全无效的一路贡献零，不把另一条路重新放大。默认深度目标为：

```text
L_depth = lambda_rank L_rank + lambda_interval L_interval
L_report = L_img + lambda_depth L_depth
L_img = L_SSIM + 10 L_gradient + L_intensity
```

默认 `lambda_rank=1`、`lambda_interval=0.1`、`lambda_depth=0.5`、`epsilon=0.03`、`margin=0.02`。单教师模式没有为未指定模态增加伪监督；两路均无有效证据时深度监督为零。数值默认值是实验起点，尚未通过真实数据消融确定。

`PSEUDO_SUPERVISION='own_l1'` 用各路预测精确回归自身教师，并附加多距离有符号梯度项，作为消融。它仍然没有共同均值目标。`DEPTH_GRAD_WEIGHT` 仅控制该精确回归分支的梯度项，不是默认关系损失中的额外权重。

## 辅助梯度如何处理

令 `g_f=grad(L_img)`，`g_d=grad(lambda_depth L_depth)`。仅对两个目标都有梯度的共享参数，计算全局内积。若内积为负，只将辅助深度梯度在融合梯度反方向的分量移除：

```text
g_d_projected = g_d - (g_f·g_d / ||g_f||²) g_f   # 当 g_f·g_d < 0
```

否则保持辅助梯度。再执行共享参数上的范数上限：

```text
a = min(1, rho ||g_f|| / ||g_d_projected||)
g_shared = g_f + a g_d_projected
```

默认 `rho=0.5`；零范数独立处理。只属于一个任务的参数保留该任务梯度。没有 a 的下限，也没有门控下限、固定深度参与比例或“强制深度必须有用”的损失。图像梯度保留，梯度统计使用 float64 聚合以减少数值误差。

该算法借鉴 Yu 等的 [Gradient Surgery for Multi-Task Learning，NeurIPS 2020](https://arxiv.org/abs/2001.06782)，是非对称的融合优先处理，不是原版对称 PCGrad。日志总损失报告原始目标值，实际更新采用处理后的组合梯度。

上述性质限于原始欧氏梯度的一阶内积。AdamW 的历史动量、坐标预条件、权重衰减和有限步长不保证保持相同性质，更不保证真实图像融合质量提升。错误深度已经影响前向特征时，梯度处理也不能完整撤销该影响。

## 如何解释日志和消融

`relation_support` 表示教师给出明确局部顺序的候选像素对比例，不是教师准确率。共享梯度处理前后的余弦、投影比例、辅助缩放用于诊断优化过程，也不是融合质量指标。

先在同一架构、数据与训练日程下比较 `own_l1/joint`、`relation_interval/joint`、`own_l1/fusion_priority`、`relation_interval/fusion_priority`。再比较两教师/单教师、几何/图像 QK、移除中间交换、任务方向以及深度置乱/缺失。需要同时报告融合效果、参数规模和计算量；无真实深度标签时，不应宣称物理深度精度提高。
