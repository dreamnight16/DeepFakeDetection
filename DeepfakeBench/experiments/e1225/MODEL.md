# E1225 同源配对监督与参数更新

## 1　数据与估计对象

E1205 的 B00 在 8/8 帧下六库平均视频 AUC 为 0.9365。E1225 按 [Effort §4](https://arxiv.org/pdf/2411.15633v2) 设为训练 8 帧、CDF 选点和最终推理 32 帧，保留 E1205 的元数据顺序，短视频用全部可用帧，不补帧。所有差值相对同折重新训练的 8/32 B00。CDF-v2 仅用于选点并单列，FF++ 单列。外部六库按视频 AUC 等权平均。留一折只计该方法和配对真实视频的 AUC。

设 $s$ 是 FF++ 目标原视频，$i$ 是帧号，$g=0$ 是原片，$g\in G$ 是本折训练方法，$t=0,1$ 分别是原图和扰动。以 E1205 的命名约定取序列下划线前的目标 ID。只用训练划分中同一伪造序列、原片和所有活跃方法前 8 个索引帧的帧号交集。留一折完全排除被留方法。每步独立于原采样器，用 seed 1024 加全局步号抽两个不同目标，再各抽一个共同帧号。每个目标一张真图和 $K=|G|$ 张假图，记 $N=2$。共同帧号不保证裁剪或身份一致，差分仍包含编码和融合的影响。

主批次始终沿用 E1205 的 10 真 22 假、原增强和二分类交叉熵 $L_B$。辅助样本通过同一个数据集的 RGB 解码、缩放和归一化读取，不叠加独立随机增强。下文期望均为对应辅助批次索引上的等权均值，省略 $i$。定义

$$
z_{sgt}=\mathrm{normalize}(f_\theta(T_t x_{sgi})),\quad
q_{sgt}=\ell_{\mathrm{fake}}-\ell_{\mathrm{real}},\quad
m_{sgt}=q_{sgt}-q_{s0t}.
$$

$f$ 取 CLIP 池化输出，$\ell$ 为二分类头输出。$T_0=I$，$T_1$ 是反射填充的 3×3 均值模糊。第一轮固定单一扰动，避免同时改变强度和类型。

## 2　同源假设及反例

**相对排序。** 同一原片的编辑版本应有更高的假类分数。单独约束相对次序不能固定分类阈值，所有实验保留 $L_B$。

$$
R=\mathbb E_{s,g>0}\log(1+e^{-m_{sg0}}).
$$

错配 $R_\pi$ 只将 $q_{s00}$ 换成另一目标的 $q_{\pi(s)00}$，两组图像和标签完全相同。额外分类对照 $E$ 是所有辅助原图的逐图 CE 均值。若 Pair 优于 B00 却未超过 Shuffle，不能把增益归于同源关系。

**跨方法和跨素材的方向。** 设 $u_{sg}=\mathrm{normalize}(z_{sg0}-z_{s00})$，$\bar u_s=K^{-1}\sum_g u_{sg}$。两个来源为 $a,b$。

$$
A=\mathbb E_s\frac{\sum_{g\ne h}u_{sg}^\top u_{sh}}{K(K-1)},\qquad
C=1-\tfrac12(A+\cos(\bar u_a,\bar u_b)).
$$

实现用 $\|\sum_g u_{sg}\|^2-\sum_g\|u_{sg}\|^2$ 计算分子。若方法特有方向有价值，过度对齐可能损害留一泛化，比较 Common 和 Pair。

## 3　特征响应和分数稳定性

定义 $h(v)=v^2/2$ 当 $|v|\le1$，否则 $h(v)=|v|-1/2$。

$$
S_{sg}=1-z_{sg0}^{\top}z_{sg1},\qquad
D=\mathbb E_{s,g>0}\mathrm{softplus}(10(S_{sg}-S_{s0})).
$$

$D$ 明确检验“真图变化更大”这个有方向的假设。诊断时直接报告 $S_{s0}-S_{sg}$ 和正差比例，不能用施加 $D$ 后的模型反证自然存在该规律。另设

$$
P=\mathbb E_{s,g\ge0} h(q_{sg1}-q_{sg0}),\qquad
H=\mathbb E_{s,g>0} h(m_{sg1}-m_{sg0}).
$$

$P$ 要求单图稳定，$H$ 允许同源真假的分数共同平移。间隔稳定也可能来自真假分数同时塌缩，需要结合原始间隔和 AUC 判读。

**独立诊断。** 在 ALL 折 FF++ test 前 32 帧的共同帧号上，对冻结 CLIP、B00 第 0、5、10 轮和 CDF 最优权重分别统计 $S$。有训练头时再算 $|q_1-q_0|$、$|\sigma(q_1)-\sigma(q_0)|$、$m_0$、$|m_1-m_0|$。先对同一原视频的帧取均值，再对源视频等权平均。冻结 CLIP 不解释随机头。诊断结果不参与训练、选点或正式 AUC。

## 4　参数化和负反馈

默认参数 $\theta$ 为 E1205 rank-4 LoRA 和二分类头，共 788482 个参数。Shared 用一个零初始化的 $1024\times1024$ 矩阵替换 24 层的全部 Q/K/V/O LoRA，保留相同初始化的分类头。对列向量 $x$，

$$
y_l=W_l^0(I+M)x+b_l^0.
$$

共 1050626 个可训练参数。共享会限制层间独立性，比较时同时报告参数量，不能将差异单独归因于秩。

每步先按 $L=L_B+0.1L_{aux}$ 取得原生 Adam 更新 $v$。辅助梯度先独立计算，再在 Adam 步前相加，避免同时保留两次前向图。反馈组在更新前计算 $\bar m=\mathbb E_{s,g>0}m_{sg0}$ 和 $g_m=\nabla_\theta\bar m$。假设一步内间隔可线性近似，目标改变量 $b=0.1[1-\bar m]_+$。达到目标后只阻止平均间隔减小。

$$
\min_c\;\tfrac12\|c\|^2\quad
\text{s.t.}\quad g_m^\top(v+c)\ge b,\quad\|c\|\le0.25\|v\|.
$$

最小范数修正沿梯度方向。若不可行，取预算内能最大化预测间隔的修正。令 $\epsilon=10^{-12}$，实现为

$$
c=g_m\min\left(\frac{[b-g_m^\top v]_+}{\|g_m\|^2+\epsilon},
\frac{0.25\|v\|}{\sqrt{\|g_m\|^2+\epsilon}}\right),\qquad
\theta^+=\theta+v+c.
$$

零梯度或零步长不修正。Adam 动量只记录原优化梯度。反馈日志记录线性预测值，不将它当作下步实际间隔。所有系数是本轮固定的探索设置，未经外部测试库调参。

## 5　实验矩阵

|组名|辅助项|参数化|反馈|
|---|---|---|---|
|B00|0|LoRA|无|
|ExtraCE|$E$|LoRA|无|
|Shuffle|$R_\pi$|LoRA|无|
|Pair|$R$|LoRA|无|
|Common|$R+C$|LoRA|无|
|Consistency|$P$|LoRA|无|
|Stable|$H$|LoRA|无|
|Response|$D$|LoRA|无|
|PairStable|$R+H$|LoRA|无|
|Feedback|0|LoRA|有|
|Shared|0|共享|无|
|SharedFeedback|0|共享|有|
|PairFeedback|$R$|LoRA|有|
|SharedPair|$R$|共享|无|
|SharedPairFeedback|$R$|共享|有|

Pair、Shared、Feedback 构成完整 $2^3$ 对照。组合交互按 $100(AUC_{AB}-AUC_A-AUC_B+AUC_{B00})$ 计算，单位为百分点。正交互和超过 B00 是两个不同判据。单种子不估计跨种子方差。
三阶交互使用 $100(AUC_{ABC}-AUC_{AB}-AUC_{AC}-AUC_{BC}+AUC_A+AUC_B+AUC_C-AUC_{B00})$，其中 $A,B,C$ 分别表示 Pair、Shared、Feedback 的开关。各折按活跃方法构造共同帧交集，留出 F2F 会明显增加可用配对帧，跨折差异同时受覆盖率影响。

## 6　运行

从 DeepfakeBench 根目录运行。沿用 E1205 服务器的 RGB、metadata 和 CLIP 默认位置，可用 `--rgb`、`--metadata`、`--clip`、`--out` 指定路径。

```bash
python experiments/e1225/run_full.py --plan
python experiments/e1225/run_full.py --folds ALL --arms B00
CUDA_VISIBLE_DEVICES=0,1 python experiments/e1225/run_full.py
python experiments/e1225/run_full.py --folds ALL --arms Decomp+Grad CRE+Early DualTeacherKD
```

[七因素数学模型与组合](EXTENSIONS.md) 列出 7 个单项、PlainKD 和 8 个组合。含上述 15 组，合计 31 组 × 5 折，最多两张卡，每卡一个任务。每折自动包含同折 B00。重复命令按训练签名复用完整的训练，缺失评估时复用已选权重，中断的训练重新开始。默认输出目录 `experiment_results/E1225/seed1024`。本次命令的任务状态见 full_status.json，完成的任务逐步汇入 summary.json。ALL/B00 对应 attempt 下的 diagnostics.json 保留均值模糊诊断，grid_diagnostics.json 记录 21 个扰动条件。指定 --arms 时会自动补齐 B00、Pair 及相关单项和对照，缺少子集的高阶交互不计算。实验组的 coverage.json、pair_epoch_*.json 分别记录配对覆盖情况和训练期均值。Shared 和 B00 无辅助配对日志。extension_epoch_*.json 记录分解能量、梯度保留率、CRE 误差及 Early 修正量中适用的指标。
