# E1225 七因素扩展的数学模型

沿用 [基础模型](MODEL.md) 的符号、同折分组、8/32 选帧和 11 轮训练。令 $s=1,2$，$g=1,\ldots,K$，原片记为 0，$\ell$ 是二分类头输出，$q=\ell_1-\ell_0$，$z$ 是单位化的池化特征。LoRA 扩展以 Pair 为零因素对照，共享矩阵扩展以 SharedPair 为零因素对照，即主批次 CE 加 $0.1R$，$R=K^{-1}\sum_gR_g$，$R_g=\mathbb E_s\,\mathrm{softplus}(-m_{sg})$，$m_{sg}=q_{sg}-q_{s0}$。每步使用同样的两个源和活跃方法。所有新增系数都是探索性固定值。

## 1　Decomp，显式分解同源差分

对辅助批次做平衡双因素分解。令 $d_{sg}=z_{sg}-z_{s0}$，

$$
\mu=\mathbb E_{sg}d_{sg},\quad a_s=\mathbb E_gd_{sg}-\mu,\quad
b_g=\mathbb E_sd_{sg}-\mu,\quad r_{sg}=d_{sg}-\mu-a_s-b_g.
$$

均值、素材主效应、方法主效应、交互项在批次索引内正交。令 $V=\mathbb E_{sg}\|d_{sg}\|^2$，引入

$$L_D=(\mathbb E_s\|a_s\|^2+\mathbb E_{sg}\|r_{sg}\|^2)/(V+10^{-8}).$$

保留方法主效应，检验压低跨素材波动是否提高迁移。两源估计有噪声，交互项也可能含有效伪造证据。记录四项能量占比。与 Common 比较可区分能量分解与方向对齐。

## 2　Grad，跨方法梯度共性

对全部可训练参数计算 $h_g=\nabla R_g$，$\bar h=\mathbb E_gh_g$。第 $j$ 个坐标的更新信号为

$$h^*_j=\bar h_j\,\mathbf1\{\min_g h_{gj}>0\ \lor\ \max_g h_{gj}<0\}.$$

只替换排序梯度，分类和其他辅助梯度不筛选。记录 $\|h^*\|/(\|\bar h\|+10^{-12})$。若筛选后范数很小，效果变化可能来自排序项变弱。此项是明确的梯度操作，不声称对应一个可积标量损失。

## 3　CRE，参照估计驱动的反馈

使用同折训练流在线拟合线性真实参照预测器。令 $x_{sg}=[z_{sg};1]$，$\hat r_{sg}=w^\top x_{sg}$，$w_0=0$。先用上一步的 $w$ 预测，再执行

$$w^+=w-0.05\,\mathbb E_{sg}[(\hat r_{sg}-q_{s0})x_{sg}].$$

预测器独立于 Adam，所有输入停止梯度。按预测间隔的困难程度设权重
$\omega_{sg}=\sigma(1-q_{sg}+\hat r_{sg})$，再归一化到和为 1。以 $M=\sum\omega_{sg}m_{sg}$ 和 $g_M=\sum\omega_{sg}\nabla m_{sg}$ 代替基础模型第 4 节的平均间隔和梯度，执行相同的限幅反馈。权重停止梯度。只用预测值分配反馈，纠偏始终依赖真实同源间隔。报告在线参照 MAE。对照 PairFeedback 分离估计参照和开启反馈的贡献。预测器不进入推理。

## 4　Early，首轮方向保护

每个首轮训练步取 $u_t=\nabla\mathbb E_{sg}m_{sg}$，累计
$e=\mathrm{normalize}(\sum_{t\in epoch\,0}\mathrm{normalize}(u_t))$。从第 1 轮起，对 Adam 和可选 CRE 反馈后的合计步长 $v$ 做半空间投影

$$v^+=v-\min(0,e^\top v)e.$$

这是满足 $e^\top v^+\ge0$ 的最近更新。方向只从本次训练的首轮获得，不读取测试集。它是早期泛化方向的候选代理。记录投影前的逆向分量。组合时按 CRE、Early 顺序执行，投影可能改变 CRE 的线性目标。

## 5　Dual，单图静态与动态证据融合

令 $T_B$ 为原实验 3×3 均值模糊，$r(x)=\mathrm{sg}[z(T_Bx)-z(x)]$，sg 表示停止梯度。增加零初始化的向量 $u\in\mathbb R^{1024}$，令

$$q'(x)=q(x)+u^\top r(x),\qquad
\ell'=\ell+\tfrac12(-u^\top r,u^\top r).$$

训练、CDF 选点和正式评估统一使用融合分数。训练时动态读出学习，静态路径保留原生反传。每张输入多一次无梯度前向，额外 1024 个参数。推理依然只需一张待测图。

## 6　KD，配对教师到单图学生

每折使用已选出的同折 B00，只在本折训练配对上缓存教师 logit 差 $p_{sg}$。每个同源组以真实与平均伪造的中点为局部阈值

$$c_s=(p_{s0}+\mathbb E_{g>0}p_{sg})/2,\quad
t_{sg}=\sigma((p_{sg}-c_s)/\tau),\quad
L_K=\tau^2\,\mathbb E_{s,g\ge0}\mathrm{BCEWithLogits}(q_{sg}/\tau,t_{sg}),\quad\tau=2.$$

教师享有原片和其他方法的信息，学生逐图预测。教师不使用留出方法。PlainKD 固定 $c_s=0$，检验局部阈值的增量贡献。纯 KD 不增加部署参数。DualTeacherKD 将教师替换为同折 Dual 的 CDF 最优权重，教师目标使用融合分数及相同的局部阈值，学生仅用静态路径。比较 KD 和 DualTeacherKD 可衡量更换教师的收益，比较 Dual 和 DualTeacherKD 可衡量移除推理时额外前向的代价。

## 7　Multi，多扰动与强度

将图像还原至 RGB [0,1]，按全局训练步轮换类型和档位，整组共用变换。各类型按弱、中、强三档测试。

|类型|强度|
|---|---|
|亮度增量|0.05、0.10、0.20|
|对比度，相对通道空间均值|0.95、0.85、0.70|
|高斯模糊标准差|0.5、1、2 像素|
|JPEG 质量|95、75、50|
|双线性缩小再恢复|0.9、0.75、0.5|
|旋转，反射填充|1°、3°、5°|
|加性高斯噪声标准差|0.01、0.03、0.05|

噪声使用独立随机数发生器，组内共用噪声场。变换后裁剪并按原 CLIP 参数归一化。每步只抽一个条件，固定预算，
$L_T=\mathbb E_{sg}h(m_{sg}(T)-m_{sg}(I))$，$h$ 同基础模型。比较 PairStable 与 Multi。另对 ALL/B00 的冻结、0、5、10 轮及 CDF 权重逐条件记录特征敏感度和有训练头时的预测、间隔变化。先按源平均，测试结果不参与训练。

## 8　按机制选择的组合

同折对照中只改变列出的因素。Adam 输入梯度为
$$\nabla L_B+0.1(h_J+\nabla L_{other}),$$
Grad 开启时 $h_J=h^*$，否则为 $\bar h$。$L_{other}$ 为选中分解、蒸馏或多扰动项之和。共享实验的梯度坐标属于共享矩阵和分类头。CRE、Early 按第 3、4 节顺序在 Adam 后作用。

|组合|检验问题|直接对照|
|---|---|---|
|Decomp+Grad|降低跨素材波动后，跨方法梯度筛选还有没有增益？|Decomp、Grad|
|Decomp+Multi|对齐跨素材差分能否稳定扰动下的间隔？|Decomp、Multi|
|Grad+Early|训练首轮后，共性梯度是否仍需要早期方向保护？|Grad、Early|
|CRE+Early|保护早期方向能否减少参照反馈引起的倒退？|CRE、Early|
|Shared+Grad|共享参数上的梯度一致性是否更有用？|SharedPair、Grad|
|Shared+Decomp|跨层共享是否改变分解监督的作用？|SharedPair、Decomp|
|Shared+Decomp+Grad|参数共享是否改变分解与梯度筛选的协同程度？|上述共享双项及 Decomp+Grad|
|DualTeacherKD|带动态响应的教师能否改善单路径学生？|KD、Dual|

前六个双项以 Pair 为共同原点，Shared 开关在这里指 SharedPair。交互为 $100(A_{ij}-A_i-A_j+A_{Pair})$ 个百分点。三项以同一原点按基础模型的三阶公式计算。DualTeacherKD 是替换教师的对照，单独报告相对 KD 的差值，不计算双项交互。各项假设以同折未见方法及外部库表现检验。
