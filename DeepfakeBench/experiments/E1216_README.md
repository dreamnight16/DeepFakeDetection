# E1216　视觉形成、编辑与检测

在 DeepfakeBench 根目录运行，使用 E1205 同一环境。默认执行全部路线，训练种子 1024，输出 `experiment_results/E1216/seed1024`。

```bash
CUDA_VISIBLE_DEVICES=0,1 python experiments/e1216/run_full.py
```

入口沿用 `--rgb /mnt/data2/effort/data`、`--metadata preprocessing/dataset_json`、`--clip training/models--openai--clip-vit-large-patch14` 和 `--out`。另有 `--previous experiment_results/E1205/seed1024`，指向 E1205 结果目录，内含 registry、methods、early。需要 FF++ c23 的 train/val/test、CDF-v2 和六个外库的 RGB。新种子用 `--seed`，冻结来源及历史参照仍为 E1205 seed1024。每个输出目录绑定一组输入、代码、种子与提取批量。

| --stage | 工作范围 |
|---|---|
| all | 默认。完整归档、配对、冻结特征研究、干预与 49 次 LoRA 训练 |
| archive | 五个 B00 正式预测的完整离线统计，不读取 RGB 或模型权重 |
| study | 归档、配对、冻结特征研究、干预、跨库与历史对照 |
| lora | 归档、配对与完整 LoRA 矩阵，直接从 CLIP 初始化，不加载旧 B00 权重 |

每个可见 GPU 分配若干完整折。未指定设备时最多用前两张卡。相同命令重启复用已完成的缓存、冻结折、外库分数及 LoRA 训练臂，中断的单臂重新训练。主状态在 full_status.json，分折进度在各折 status.json。archive 独立跑完标记 ARCHIVE_COMPLETE。全流程读 index.html、summary.csv、scores.csv。汇总包含该目录中已经完成的阶段。

## 数据与对照

- 每个视频取原生前八个索引帧，保留不足八帧的记录。按视频两端编号检查官方划分互斥。历史参照复算按第一个编号匹配，并另算第二编号对照。八帧平均 logit 与平均概率分列，四帧评估与另四帧参照穷举 70 种划分。参照可用时的结果仅在 archive 内报告。
- 路径实验对两个候选来源检查同帧号、外围 ECC 平移配准。要求相关系数至少 0.80、每轴平移不超过 8 像素、两个有效候选分差至少 0.03。视频内来源冲突全部剔除。真、假各平移一半至共同坐标。source/pair_audit.csv 和 coverage.csv 记录覆盖率，匹配属于自动估计。原生测试保留全部样本。native_check.json 的 observed 使用 E1205 的原生加载器、归档帧顺序、批量及模型概率，cached 单列 E1216 缓存评分。逐帧核对路径、标签和恢复的 RGB。原生最大逐帧概率差超过 0.02、原生或缓存帧或视频 AUC 偏差超过 0.001 时中断该折。
- ALL、四个单方法留出、train_swap 和 train_reenactment 两个编辑大类互留。大类互留不使用全四法 B00 检测响应。CLIP 提取关闭 LoRA，区域在编码前分离。仅训练集拟合标准化与各头，验证和测试分开。测试时不输入参考图。跨库仅在 ALL 执行，CDF-v2 参与 LoRA 选点，独立六库分别为 WDF、FFIW、DeepFakeDetection、DFDC、DFDCP、DeeperForensics-1.0。
- 冻结头训练 11 轮，Adam 0.0002，批量 128，固定末轮。每个数据集的 NPZ 保存 path、labels 和各臂原始分数；统一 sigmoid 后按完整视频路径取均值。独立六库和留一四折等权。速度范数、恢复距离是诊断分数，无后验校准含义。
- 完整训练每折 7 臂。paired_CE、A_relation、B_time、B_random、C_path、G_sham、H_dual 共用原生 Effort rank-4 Q/K/V/O LoRA、全连接二分类头、11×575 步、Adam 0.0002、权重衰减 0.0005。每步均匀抽方法再抽配对，有放回，前 10 对提供真帧，22 对提供假帧。不叠加原生随机增强。辅助损失权重 0.25，计算量随臂而异。每轮以 CDF-v2 帧 AUC 选最高权重。best.pt 只保存可训练参数，aux.pt 为关系辅助头。用同折 paired_CE 隔离目标变化。历史 B00 使用不同采样和增强，单列参考。

## 各路线如何读结果

| 路线 | 训练或观测 | 主要结果 |
|---|---|---|
| A | 内外、上下、左右区域双线性配对。全局、亮度近邻、同视频跨时刻置换，局部样本多重集不变 | mechanism.json 的配对 AUC 和四项交互，另看真实伪造分数与跨帧离散度 |
| B | CE、配对排序、随机 Mixup、配对及随机位置回归、带噪桥、五档位置、速度、条件逆向恢复、时间分数和 2/4/8/16 段密度比 | scores.csv、mechanism.json，另有 10/25/50% 嵌套来源组实验、8/16/24 层 CLS 和平均 Patch 对照 |
| C | 真实关系向量上的 CE、时间及 TS4，像素路径上的关系演化 | trajectories.npz、grid.csv；mixture 是联合与置换评分的混合期望 |
| D | JPEG、缩小、模糊、灰度、裁剪、亮度、区域遮挡。在相同配对集上比较固定、匹配、混合训练线性头和 B00 | ALL/degradation.csv，反映可读出性 |
| E | 假设有可信原片摘要，对同样经过 JPEG75 的真伪帧比较零比特检测、16 至 1024 位随机投影、完整嵌入距离 | trusted.csv；不含签名和绑定开销，也不估计理论最低比特数 |
| F | 原片响应、另一来源参照、真实样本 Ridge 与加入配对漂移惩罚的 SRR，外部检测只使用预测参照 | archive、F_ 各臂、mechanism.json；early.csv 对接首轮八个学习时刻 |
| G | 同时 JPEG75 重编码对齐真伪两端，直接比较处理后端点 | G_direct、G_sham。仅控制追加处理，不能复现原生成器全部制作流程 |
| H | 正常路径、编辑路径、联合路径、双路径相邻密度比之差，以及五档像素插值 × 四种处理 | H_ 各臂、grid.csv。按无序来源组做 2000 次重采样和符号翻转，探索性 p 值未做多重比较校正 |
| I | 固定供体软掩膜替换与五种处理交换顺序 | ALL/order_proxy.csv。仅代表代理算子，独立于下面的外部历史实验 |

人工插值 t 是实验坐标。稀疏抽样帧支持跨时刻对照，不能恢复连续运动或真实生成器内部时间。

## 可选的真实顺序观测

传入 `--history history.csv`。表头为 `case,alpha,after,before,sham`，每行表示同一案例和强度下的三张已对齐的 224×224 RGB 图。after 为先编辑后处理，before 为先处理后编辑，sham 为经历可比制作流程但未实施目标编辑。路径相对 CSV。只做冻结测量，输出 ALL/order_observed.csv。缺少输入时 order.json 明示未提供真实观测，不用代理结果冒充。

## 补跑未完成的折

在原任务退出后使用原始 --out 和同一批参数。例如在默认目录下补跑五折可运行

```bash
CUDA_VISIBLE_DEVICES=0,1 python -u experiments/e1216/run_full.py --resume-folds FF-F2F FF-FS FF-NT train_swap train_reenactment
```

复用原始 source，按所列顺序在原目录下新建 resume_ 开头的独立结果目录。汇总读取其他折原有结果。重复调用需保持折名与顺序一致。某折子进程失败时，其余独立折继续；队列结束后 full_status.json 标为 INCOMPLETE 并列出失败折，退出码为 1。全部选定折成功后标为 RESUME_COMPLETE。原始状态和已完成折不改写。
