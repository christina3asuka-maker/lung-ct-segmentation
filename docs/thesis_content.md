# 第1章 设计任务分析与方案选择

## 1.1 研究背景与意义

肺癌是全世界发病率和死亡率最高的恶性肿瘤之一。低剂量螺旋 CT 已成为肺癌筛查与早期诊断的主要影像学手段，一次胸部 CT 检查通常包含数百张断层图像，放射科医生需要逐层阅片。肺实质区域的精确分割是肺部计算机辅助检测与诊断、肺容积测量、肺功能评估以及放疗计划设计的基础步骤：只有先把含气的肺组织从胸壁、纵隔和体外空气中分离出来，后续的结节检测和病灶定量分析才能限定在正确的解剖范围内。

人工勾画肺实质边界不仅耗时，而且不同医师之间存在观察者间差异，难以满足大批量、可重复的定量分析需求。因此，研究快速、准确、可复现的自动肺实质分割方法，具有明确的临床意义和工程价值。本课程设计的目标是完成一套可运行、可评估的肺部 CT 肺实质分割系统，在 LIDC-IDRI 公开数据集上给出定量的实验结果，并在此基础上讨论方法的结构设计与误差来源。

## 1.2 国内外研究现状

### 1.2.1 传统肺实质分割方法

早期的肺实质分割主要依赖手工设计的规则或经典优化方法。最典型的是阈值法：肺内气体在 CT 上表现为低密度（约 −950 HU 至 −700 HU），设定一个阈值（如 −400 HU）即可得到候选区域，再结合区域生长、形态学开闭运算、连通域筛选和轮廓修正得到肺掩膜。此外还有基于边缘检测、活动轮廓模型（Snake）、图割（Graph Cut）以及基于形状先验的可变形模型等方法。这类方法实现简单、可解释性强，但依赖阈值和形态学参数，对扫描协议、体位、病灶引起的密度变化十分敏感；当肺与气管、体外空气或实变组织相连时会整块失效。本文在 4.6 节用同一测试集验证了这一点：简单阈值法的 Dice 可达 0.9647，但由于把气管一并保留，HD95 高达 41.2 mm。

### 1.2.2 基于深度学习的医学图像分割

2015 年 Ronneberger 等提出的 U-Net 是全卷积网络在医学图像分割上的里程碑。它由对称的编码器—解码器组成，并通过跳跃连接把编码器的高分辨率特征直接拼接到解码器，使小样本条件下也能恢复精细边界[2]。随后 3D U-Net 把三维卷积引入体数据分割[3]，V-Net 提出了 Dice 损失[4]，UNet++ 和 Attention U-Net 分别用嵌套跳跃连接与注意力门控改进特征融合[5-6]。Isensee 等提出的 nnU-Net 通过自动配置预处理、网络结构和训练策略，在多个医学分割挑战中取得了很强的基线表现[7]。

近年来 Transformer 结构也被引入分割任务：TransUNet、UNETR 和 Swin-Unet 尝试用自注意力建立长距离依赖[9-11]。在损失函数层面，针对类别不平衡和边界模糊问题，研究者提出了边界损失、拓扑保持的 clDice 等[12-13]。在肺实质分割这一具体任务上，Hofmanninger 等指出，常规影像上自动肺分割的性能瓶颈更多来自数据多样性而不是网络结构本身，并公开了在多个数据集上训练的 lungmask 模型[8]，该模型已被广泛用于肺分割的自动标注。

### 1.2.3 数据集与评价指标

LIDC-IDRI 是肺部 CT 领域最常用的公开数据集，包含 1018 例胸部 CT 和 4 位放射科医师对肺结节的标注[1]；LUNA16 是其去除部分扫描后的子集[14]。需要说明的是，这些数据集只提供了结节标注，并不包含肺实质掩膜，因此使用自动标注模型生成参考掩膜是当前常见的做法。评价方面，Dice 系数与交并比（IoU）是最常用的重叠度指标，但对边界误差不敏感；豪斯多夫距离（HD95）、平均表面距离（ASSD）以及边界 F1 能够更直接地反映边界质量。本文在实验中同时报告这两类指标。

## 1.3 任务要求与问题分析

### 1.3.1 任务要求

本课程设计给出的任务要求为：（1）完成一套肺部 CT 图像肺实质分割系统，实现 CT 影像读取、预处理、肺实质区域分割、后处理优化、结果评估的完整流程；（2）利用深度学习模型自动分割出左右肺实质区域，区分肺实质、胸腔背景、血管气管等无关区域；（3）精确度达到 0.8 以上。

### 1.3.2 肺实质的界定

在医学影像文献中，“肺野”与“肺实质”两个概念经常混用。肺野指胸膜以内的整个含气区域，包括肺内血管、支气管和叶间裂；严格的肺实质则只指含气的肺泡组织，需要把血管和支气管剔除。公开数据的标注通常采用“肺野”口径。本文遵循这一常用口径：把胸膜以内的整个肺区域作为分割目标，其中包含肺内血管与支气管；气管（隆突以上）、纵隔、胸壁、胸腔积液及体外空气归为背景。按照任务要求，模型输出 3 类：0 为背景，1 为右肺，2 为左肺，从而把左右肺实质分别分割出来。

### 1.3.3 技术难点

肺实质分割的难点主要体现在以下几个方面。（1）边界低对比度：肺与胸壁、纵隔之间的胸膜只有一两个像素宽，部分层厚较大的扫描中边界更模糊。（2）病理形变：实变、肺不张、胸腔积液会改变肺的密度与形状，甚至使含气肺组织只剩新月形（数据集中 LIDC-IDRI-0016 即为典型例子）。（3）解剖变异与连通：气管、主支气管与肺连通，阈值法和简单的区域方法很容易把它们并入肺区域。（4）扫描协议差异：本文使用的 198 例数据中，原始层厚从 0.5 mm 到 3.0 mm 不等，其中 2.5 mm 及以上占 63%，重采样到 1 mm 后层数会膨胀 2~2.5 倍，给训练采样和指标评价带来偏差。（5）类别不平衡：肺在体素中只占约 10%，直接以像素准确率为优化目标会偏向背景。

## 1.4 总体方案与技术路线

针对上述难点，本文确定了“数据—模型—后处理—评估—部署”的总体技术路线，如图 1-1 所示。主要设计决策如下：

（1）数据侧：使用 LIDC-IDRI 数据集，经 DICOM 解析、HU 换算、1 mm 重采样和肺窗归一化后缓存为 npy；用 lungmask 生成 3 类参考掩膜；按病例划分训练/验证/测试集，避免同一病例的相邻层泄漏。

（2）模型侧：以 U-Net 为主干，在 6 GB 显存的 RTX 4050 笔记本 GPU 上训练。比较 2D 与 2.5D 输入，并在 U-Net 上加入边界感知双头分支（BANet）；训练使用混合精度、余弦退火和早停。

（3）训练策略：每个 epoch 对每个病例固定采样 8 张含前景的切片，从而消除不同病例层数差异导致的权重失衡；增强仅使用水平翻转（3 类任务时同步交换左右肺标签）、±15° 旋转、缩放、平移、Gamma 与噪声等医学上合理的变换。

（4）后处理：逐类保留最大连通域并做三维填洞，去除散在假阳性。

（5）评估：使用 Dice、IoU、HD95、ASSD、边界 F1、相对体积差 RVD 与像素准确率，辅以配对 Wilcoxon 检验和 3 个随机种子的稳定性实验。

@@FIG docs/figures/fig_pipeline.png|15.5|图1-1 本文总体技术路线

## 1.5 与上学期机器学习课程设计的对比

上学期《机器学习课程设计》的题目是《基于深度学习的人脸面部表情识别方法设计》，采用 YOLOv8 进行人脸区域检测、ResNet18 进行表情分类，并在 FER2013、CK+、RAF-DB 三个数据集上实验。两者虽然都使用了深度学习，但任务性质与技术侧重点有明显区别，对比见表 1-1。

@@TAB T1_1

本设计相对前期工作的主要扩展在于：从“图像级判别”转向“像素级稠密预测”，从二维单图转向三维体数据，从干净的现成标签转向需要自行构建与质控的弱标签，并首次处理各向异性的医学影像和 6 GB 显存约束下的训练问题。

## 1.6 本文主要工作与章节安排

本文的主要工作包括：① 构建了完整的肺实质分割数据流水线，完成 198 例 LIDC-IDRI 数据的下载、DICOM 解析、重采样、归一化与质控；② 用 lungmask 生成三分类（背景/右肺/左肺）参考掩膜，并在此基础上训练 3 类 U-Net；③ 以 U-Net 为主干实现了 2.5D 输入、边界感知双头网络 BANet 与层间一致性正则的探索，并进行了系统的消融实验与统计检验；④ 实现 Gradio 可视化演示和单病例推理脚本。

全文共 6 章。第 1 章介绍研究背景、研究现状、任务要求与总体方案；第 2 章介绍数据集构建与预处理；第 3 章介绍分割模型与训练策略；第 4 章给出实验结果与分析；第 5 章介绍系统实现与测试；第 6 章为总结与展望。

# 第2章 数据集构建与预处理

## 2.1 LIDC-IDRI 数据集

LIDC-IDRI（Lung Image Database Consortium and Image Database Resource Initiative）由七个学术中心与八家医学影像公司共同建立，包含 1018 例胸部 CT 及四位放射科医师的结节标注[1]，是肺结节检测和肺部影像分析领域引用最多的公开数据集。本文通过 NCI Imaging Data Commons（IDC）的公开镜像获取数据：下载 200 个 CT 序列，对应 198 例患者（有 2 例患者各有 2 个序列），原始 DICOM 共 17.45 GB。

需要指出的是，LIDC-IDRI 并没有肺实质掩膜，只有结节的 XML 标注。为了完成像素级监督训练，本文使用 Hofmanninger 等提出的 lungmask 模型（R231，在多个数据集上训练的 U-Net）自动生成参考掩膜[8]。lungmask 的原始输出是三类标签：1 表示右肺、2 表示左肺、0 表示背景。为了得到“左右肺分开”的训练目标，我们保留了其原始标签而没有二值化。

## 2.2 参考掩膜的质控

自动生成的掩膜难免存在错误。我们在预处理之后对全部 198 例掩膜做了体积学质控：计算左右肺体积、不对称度、边界接触比例，并对异常病例自动告警。

结果显示，全部病例双肺总体积平均为 4634 ± 1261 mL（范围 1835~7819 mL），左右不对称度平均 0.10，共有 10 例（5.1%）出现不对称告警。人工抽查表明其中一部分是真实病理而非分割错误：例如 LIDC-IDRI-0016 的右肺大片实变，仅剩 810.9 mL 的通气肺组织（左肺 2244.1 mL，不对称度 0.47）；LIDC-IDRI-0020 左肺实变，也有 0.28 的不对称度，如图 2-3 所示。这类“实变区域算不算肺”的问题属于标注口径本身的歧义，本文按肺野口径将它们作为困难样本保留，并在 4.7 节分析。

## 2.3 DICOM 读取与 HU 换算

CT 影像的像素值本身并不是物理密度，需要经过线性变换才能得到亨氏单位（Hounsfield Unit，HU）：

@@EQ HU

其中 p 为存储的像素值，s 为 RescaleSlope，b 为 RescaleIntercept。空气约为 −1000 HU，水为 0 HU，肺内气体约 −950~−700 HU，软组织约 20~60 HU。本文使用 pydicom 自行解析 DICOM 序列：先按 SeriesInstanceUID 分组（取层数最多的序列），再按 ImagePositionPatient 在切片法向量上的投影进行几何排序，而不依赖可能不单调的 InstanceNumber；同时检查层间距是否均匀、Rescale 参数是否一致，并记录在质控报告中。

在 198 例数据中共发现 3 例层间距不均匀的异常病例（LIDC-IDRI-0085、0123、0146，存在重复层或非均匀层间距），这 3 例在划分数据集时被自动剔除。

## 2.4 重采样与归一化

不同扫描的体素间距差异很大（本文数据的层厚为 0.5~3.0 mm，面内间距约 0.7~0.9 mm）。为了让网络在统一的尺度和视野下学习，所有体数据都被重采样到 1 mm × 1 mm × 1 mm 的各向同性体素网格。图像采用线性插值，掩膜采用最近邻插值以避免引入新的类别值。重采样后输出尺寸 N′ 按式 (2-2) 计算：

@@EQ RESIZE

重采样之后，把 HU 值截断到肺窗范围 [−1000, 400] 并线性归一化到 [0,1]，见式 (2-3)。这一步保留了肺内气体与软组织的对比，同时去掉了超出窗宽的极端值。

@@EQ NORM

经过预处理，198 例数据共得到 64,725 张 1 mm 厚度的切片，平均每例约 327 张。数据缓存为 float16 的 npy 文件，用内存映射方式读取，避免训练时反复解码 DICOM。

## 2.5 数据划分与质量控制

数据划分必须按病例进行。同一病例的相邻切片高度相关（层厚 1.25 mm 时相邻层的 Dice 常在 0.95 以上），若按切片随机划分，验证集就会混入训练病例的近邻切片，使评价结果虚高。本文按患者级别随机划分为训练集 136 例、验证集 29 例、测试集 30 例（随机种子 42，剔除 3 例几何异常后共 195 例），并固定 splits.json 供所有实验共用。

原始层厚分布见表 2-1 与图 2-1：198 例中有 125 例（63.1%）的层厚 ≥2.5 mm。这些病例重采样到 1 mm 后，层数会因插值而膨胀 2~2.5 倍（例如 LIDC-IDRI-0001 从 133 层变为 332 层）。如果按切片均匀采样，厚层病例会凭“插值出来的切片”主导训练。为此，训练时对每个病例每个 epoch 固定采样 8 张含前景的切片，使每个病例的权重与其层数解耦。此外，所有指标都按病例平均，并按层厚分层报告。

@@TAB T2_1

@@FIG docs/figures/fig_thickness.png|12.5|图2-1 198 例数据的原始层厚分布

@@TAB T2_2

@@FIG docs/figures/overview_sample24.png|15.5|图2-2 随机抽取的 24 例数据与 lungmask 参考掩膜总览（绿线为掩膜边界）

@@FIG docs/figures/qc_0016.png|15.5|图2-3 困难样本 LIDC-IDRI-0016：右肺大片实变，仅存新月形通气区

## 2.6 数据增强

训练时对每张切片做在线数据增强，包括：水平翻转（概率 0.5）、随机旋转 ±15°、随机缩放 0.9~1.1、平移 ±5%、Gamma 变换 0.8~1.25、亮度扰动、高斯噪声以及随机 Cutout。几何变换使用双线性插值作用于图像、最近邻插值作用于掩膜，保证标注不被破坏。

这里有一个容易被忽略的细节：二分类任务中水平翻转在解剖上是成立的（左右肺都算前景）；但在三分类（右肺 1、左肺 2）任务中，翻转之后必须把标签 1 与 2 互换，否则等于告诉网络“镜像后的左肺也叫右肺”。本文第一版三分类模型就因此出现过左右肺互相混淆，验证集前景 Dice 只有 0.8309；修正标签交换后同一个网络的 epoch-1 验证 Dice 就从 0.44 升到 0.93，最终达到 0.9791（见 4.4 节）。我们没有使用上下翻转或 90° 旋转，因为这些变换不符合胸部 CT 的解剖方向先验。

## 2.7 本章小结

本章介绍了 LIDC-IDRI 数据集、lungmask 参考掩膜的生成与质控、DICOM 读取与 HU 换算、1 mm 重采样与肺窗归一化、按病例的数据划分以及数据增强策略。特别说明了层厚差异这一数据特性及其对采样策略的影响，以及三分类任务中水平翻转必须交换左右标签的关键细节。

# 第3章 肺实质分割模型设计

## 3.1 U-Net 基线模型

### 3.1.1 网络整体结构

U-Net 由编码器、解码器和跳跃连接组成[2]，如图 3-1 所示。编码器由多个“卷积—批归一化—ReLU”模块和 2×2 最大池化堆叠而成，逐级降低分辨率并增加通道数；解码器通过上采样逐步恢复分辨率，并在每一层与编码器的同尺度特征做拼接。本文的 U-Net 取 base=32、depth=4：输入 512×512，经过 4 次下采样到 32×32，最深层通道数 512，参数量为 7.85 M。输出通道数 C=3 时对应三分类（背景、右肺、左肺），C=1 时对应二分类（肺、背景）。

@@FIG docs/figures/fig_unet_arch.png|15|图3-1 U-Net 结构示意图（base=32, depth=4）

每个卷积层的计算如式 (3-1)，即用大小为 k×k 的卷积核在输入上滑动求和：

@@EQ CONV

卷积后接批归一化（Batch Normalization，BN），用来减小内部协变量偏移、加速收敛。BN 对每个通道做标准化后再做仿射变换：

@@EQ BN

激活函数使用 ReLU，其定义为 f(x)=max(0,x)。解码器的上采样采用双线性插值后接 3×3 卷积，而不是转置卷积，这样参数量更少、也可以避免棋盘伪影。

编码器的第 l 层特征经跳跃连接与解码器对应层拼接，使得浅层的高分辨率信息可以直接参与解码：

@@EQ SKIP

### 3.1.2 输出与 Softmax

三分类时网络对每个像素输出 3 个 logits z，经过 Softmax 得到类别概率：

@@EQ SOFTMAX

预测类别取概率最大的类。二分类时将输出通道数设为 1，经过 Sigmoid 后以 0.5 为阈值。

## 3.2 2.5D 输入

单张 2D 切片丢失了层间的解剖连续性，逐层预测在 z 方向容易出现抖动。一种简单有效的折中是把相邻的 3 张切片（z−1、z、z+1）作为 3 个通道输入网络，即“2.5D”输入；在体数据边界处复制首/末层而不是补零。相比 3D 卷积，2.5D 显存开销小、实现简单，又能给网络提供层间上下文。第四章的结果显示，2.5D 输入使 HD95 从 1.262 mm 降到 1.193 mm（p=0.025）、边界 F1 提高 0.0037。

## 3.3 边界感知双头网络 BANet

误差分析表明，肺实质分割的主要错误是边界处 1~2 个像素的偏差，而 Dice 对这种偏差不敏感。为强化边界约束，本文在 U-Net 解码器的末端增加了一个轻量的边界预测头，构成“边界感知双头网络”BANet。

具体地，设解码器最后一层的特征为 F（通道数 base=32）。边界分支由 3×3 卷积、BN、ReLU 与 1×1 卷积组成，输出单通道的边界 logits：

@@EQ BNDHEAD

边界真值 B 由掩膜的形态学梯度生成，即先对真值掩膜做膨胀 D(·)、再做腐蚀 E(·)，两者之差为边界带：

@@EQ BNDTARGET

边界分支的监督采用带正类权重的二元交叉熵。同时，边界特征经一个 1×1 卷积与 Sigmoid 生成空间门控，用于加权主分割分支的特征：F′ = F⊙(1+gate)，再由 1×1 卷积输出分割 logits。这样，边界预测的结果反过来影响分割特征的表达。BANet 只增加约 9.3 K 参数（7.849 M → 7.858 M，约 0.12%），显存开销几乎可以忽略。

## 3.4 层间一致性正则（探索）

为了进一步增大 z 方向的平滑性，本文还尝试了“层间一致性正则”（Inter-Slice Consistency，ISC）：对同一个位置取三组相邻切片视图（中心分别为 z−1、z、z+1），除逐视图的分割监督外，再要求相邻视图的预测一致：

@@EQ ISC

其中 softDice 为可微的 Dice 相似度。该正则相当于在 2D 网络中间接引入 z 方向的平滑先验。由于三视图 × 2.5D 输入的训练成本很高（单个 epoch 约 11 分钟），并且在长时训练中出现了驱动层面的不稳定，该部分未纳入最终报告的定量结果，仅作为后续工作讨论。

## 3.5 损失函数

二分类任务采用 Dice 损失与二元交叉熵（BCE）的加权和。三分类任务采用交叉熵与多类 Soft Dice 损失之和。对 N 个像素、C 个类别，交叉熵为：

@@EQ CE

多类 Soft Dice 损失定义为：

@@EQ DICE

其中 p 为 Softmax 概率，y 为 one-hot 真值，ε 为平滑项。总损失为：

@@EQ TOTAL

二分类时把上式中的多类 Dice 换成二值 Dice（对前景类计算），CE 换成 BCE 即可。BANet 的总损失在分割损失之上再加边界项：L = L_seg + λ·L_bnd，λ 取 0.5。

## 3.6 训练策略

所有模型均使用 AdamW 优化器（weight decay=1e-4），初始学习率 1e-3，前 2 个 epoch 做线性 warmup，之后按余弦退火降至 5e-5；使用自动混合精度（AMP）训练，梯度裁剪阈值 1.0。输入尺寸 512×512，batch size 取 8（BANet+2.5D 受限显存取 6），共训练 15 个 epoch。验证时在每个 epoch 的验证子集（前 6 例）上计算 Dice，保存验证集前景平均 Dice 最高的权重；如果连续 15 个 epoch 没有提升则提前停止。每个 epoch 对每个病例随机采样 8 张含前景的切片。

@@TAB T3_1

## 3.7 三维后处理

网络输出的二值/三类预测图仍然存在零散的假阳性、内部空洞和边缘毛刺。本文设计了简单的三维解剖先验后处理流程：① 对每个前景类别去除小于 500 体素的小连通域；② 只保留最大的连通域（二分类时保留最大的 2 个）；③ 做三维孔洞填充（binary_fill_holes），消除肺内血管等造成的内部空腔。对三分类问题，则对右肺和左肺分别执行上述步骤。注意填洞必须在三维上执行：逐层填洞会把与外界连通的纵隔误当作“洞”填掉。

## 3.8 本章小结

本章介绍了以 U-Net 为主干的肺实质分割模型，包括 2.5D 输入、边界感知双头网络 BANet、层间一致性正则的探索、Dice+CE 损失函数、训练策略以及三维后处理。其中 BANet 只增加 0.12% 的参数，却在边界相关指标上带来了可观察的改善。

# 第4章 实验设计与结果分析

## 4.1 评价指标

设预测掩膜为 P，真值掩膜为 G。对于二分类或某一类别的分割，定义：

@@EQ DICE2

@@EQ IOU

Dice 与 IoU 衡量重叠程度，但对边界的小偏移不敏感。为刻画边界质量，记 ∂P、∂G 为两掩膜的表面体素集合，d(x,∂G) 为点 x 到 ∂G 的欧氏距离（换算为 mm）。双向表面距离的 95% 分位数即 HD95：

@@EQ HD95

平均对称表面距离（ASSD）为：

@@EQ ASSD

边界 F1 在容差 τ（本文取 2 mm）内统计边界点的精确率与召回率：

@@EQ BF1

相对体积差（RVD）与像素准确率定义如下，其中 V 为体素数：

@@EQ RVD

@@EQ ACC

对于三分类模型，分别计算右肺（类 1）和左肺（类 2）的 Dice，并取两者的平均值作为“前景平均 Dice”；同时报告把预测和真值都二值化（前景 vs 背景）之后的 Dice 与像素准确率。

## 4.2 实验环境与参数设置

实验在配备 NVIDIA GeForce RTX 4050 Laptop GPU（6 GB 显存）的笔记本电脑上进行，软件环境为 Windows、Python 3.11、PyTorch 2.5.1（CUDA 12.1）、pydicom、SimpleITK、nibabel、OpenCV、SciPy、pandas 与 Gradio。所有 GPU 实验在同一块 6 GB 显卡上完成，输入尺寸 512×512，每个 epoch 每例采样 8 张切片，训练 15 个 epoch。

测试集均为 30 例（按病例划分）。所有报告的数字均为同一测试集上的结果。为了评估统计显著性，对同一批病例上的两个模型逐例指标做了 Wilcoxon 符号秩检验（配对、双侧）；为了衡量训练随机性的影响，还对三个配置各跑了 3 个随机种子（42、1、2）。

## 4.3 二分类结果

二分类任务的目标是把肺（左右合为前景）与背景分开。表 4-1 给出了五种方法在测试集上的结果。作为对照，阈值法（HU<−400 + 体轮廓逐层填洞 + 连通域 + 填洞）的 Dice 为 0.9647，但 HD95 高达 41.24 mm、ASSD 7.16 mm、边界 F1 只有 0.756。

@@TAB T4_1

阈值法失败的原因很明确：气管与主支气管同肺连通，阈值法把它们一并保留下来，预测的 z 范围比真值多出 13~57 层，最远表面距离达到 20~60 mm。由于体积里只有很小一部分是气管，Dice 仍然有 0.96 以上——如果只看 Dice，很容易得出“深度学习提升有限”的错误结论。这一对比说明了 HD95、ASSD 与边界 F1 的必要性。

在深度学习方法中，2.5D 输入相比 2D 使 HD95 从 1.262 mm 降到 1.193 mm、边界 F1 从 0.9769 升到 0.9806；BANet 又把 HD95 降到 1.166 mm、ASSD 降到 0.632 mm、边界 F1 升到 0.9828、RVD 从 −0.56% 改善到 −0.14%。两类改进都没有显著提高 Dice（0.9846→0.9856，仅 0.001），但边界类指标的变化清晰可见。

加入后处理之后，Dice 几乎不变（例如 BANet 从 0.9856 到 0.9858），但 ASSD 从 0.632 mm 降到 0.545 mm，HD95 从 1.166 mm 降到 1.138 mm（表 4-2）。

@@TAB T4_2

配对 Wilcoxon 检验的结果见表 4-3：2D→2.5D、2D→BANet 在 Dice、HD95、边界 F1、RVD 上的改进均达到显著（p<0.05），而 2.5D→BANet 的 Dice、ASSD、边界 F1 显著、HD95 不显著（p=0.157）。把 2.5D 与 BANet 组合起来（BANet+2.5D）没有带来进一步收益，各项差异均不显著。

@@TAB T4_3

为了估计训练随机性的影响，对 U-Net 2D、U-Net 2.5D 与 BANet 2D 各跑了 3 个随机种子，结果见表 4-4。三类模型的 Dice 标准差为 0.0002~0.0005，配置之间的 Dice 差异（0.0004）与种子波动同量级；而 BANet 在 3/3 个种子上 HD95 与 ASSD 都优于同种子的 U-Net 2D。因此报告中应谨慎表述为“一致但幅度有限的改善”，而不能声称显著优于。需要注意的是，4.3 节的配对检验反映的是“病例间变异”，种子实验反映的是“训练随机性变异”，两者回答的是不同问题。

@@TAB T4_4

## 4.4 三分类（左右肺）实验结果

为满足任务要求中“自动分割出左右肺实质区域”，我们以 3 类标签（背景/右肺/左肺）训练了 out_channels=3 的 U-Net（配置与 2D 二分类相同：15 epoch，batch 8，学习率 1e-3）。最终模型（unet3c_v2）在测试集 30 例上的结果见表 4-5。

@@TAB T4_5

前景平均 Dice 为 0.9791 ± 0.0024，右肺 0.9796 ± 0.0028、左肺 0.9786 ± 0.0029，像素准确率 0.9957 ± 0.0008。验证集 29 例的前景平均 Dice 为 0.9706。测试集上最差的一例是 LIDC-IDRI-0020（前景 Dice 0.9734，该例有左肺实变），最好的一例是 LIDC-IDRI-0183（0.9825）。

三分类的训练曲线如图 4-1 所示。可以看到，前 4 个 epoch 验证 Dice 波动较大，之后逐渐平稳，第 14 个 epoch 达到最高。

@@FIG docs/figures/fig_train_curve_3c.png|13.5|图4-1 三分类 U-Net（unet3c_v2）训练曲线

需要说明的是，第一版三分类模型曾经只有 0.8309。通过混淆矩阵分析发现，约 18% 的右肺体素被判成了左肺——原因正是 2.6 节提到的“水平翻转没有交换左右标签”。修正后的重训模型（unet3c_v2）达到 0.9791，说明这一看似小的实现细节对左右肺分类任务非常关键。

@@FIG docs/figures/demo_mc_preview.png|15|图4-3 三分类 U-Net 的分割示例：右肺（红）与左肺（蓝）

## 4.5 后处理与消融实验

（1）后处理。表 4-6 对比了三分类模型加后处理前后的结果。Dice 从 0.9791 微升到 0.9793，但 ASSD 从 0.828/0.840 mm 降到 0.730/0.691 mm（右/左），HD95 从 1.565/1.524 mm 降到 1.533/1.515 mm，边界 F1 从 0.9805/0.9825 升到 0.9829/0.9862。二分类任务上的规律一致：后处理对 Dice 几乎没有影响，但能稳定改善表面距离类指标。

@@TAB T4_6

（2）测试时增强（TTA）。对 BANet 做“原图 + 水平翻转”的 2 倍 TTA，Dice 0.9857（原 0.9856），HD95 1.180（原 1.166）、ASSD 0.637（原 0.632），反而略有变差。原因是训练增强中已经以 50% 的概率做了水平翻转，模型对翻转的等变性已经学出来了，推理时再平均一次不会带来新信息。这说明 TTA 并不是“免费”的，只有在测试分布与训练增强不匹配时才有效。

（3）2.5D、BANet 与二者组合。表 4-1 与表 4-3 已经给出：2.5D 与 BANet 各自都带来了边界指标的改善，但二者叠加（BANet+2.5D）没有进一步收益（相对 BANet 的所有指标差异均不显著）。一个合理的解释是两者作用于同一个误差源（边界抖动），互相替代而非互补。因此最终推荐配置是 BANet（2D）+ 后处理：Dice 0.9858、HD95 1.138 mm、ASSD 0.545 mm，且显存与推理开销都低于 2.5D。

@@FIG docs/figures/model_comparison.png|16|图4-2 二分类各配置在测试集上的 Dice、HD95 与 ASSD 对比

## 4.6 与传统方法的对比

传统阈值法的流程是：HU<−400 的体素作为候选，再与“体轮廓”（HU>−500 的区域逐层填洞）取交集，去除小连通域、保留最大 2 个连通域、3D 填洞。表 4-1 中阈值法的 Dice 为 0.9647，IoU 0.9319，HD95 41.24 mm，ASSD 7.16 mm，边界 F1 0.756，RVD 只有 −0.005%。

阈值法的 Dice 与深度学习只差约 2 个百分点，但 HD95 差了 35 倍。图 4-4 给出了典型例子：阈值法把气管与肺一起保留下来。另外，阈值法的实现本身也暴露了一个有意思的问题：如果使用三维填洞构造体轮廓，由于气管与体外空气连通，填洞会失败，198 例中约一半病例会输出空掩膜（Dice 0）；改为逐层填洞后 Dice 才恢复到 0.9647。这说明即便是最简单的形态学操作，也需要正确的解剖先验。

@@FIG docs/figures/classical_failure.png|15.5|图4-4 阈值法（橙色虚线）与金标准（绿色实线）的对比：气管被一并保留

## 4.7 误差与失败案例分析

图 4-5 是二分类 BANet 在一个测试病例（LIDC-IDRI-0017）上的预测与误差分布。可以看到，误差几乎全部集中在边界处 1 个像素的细环上，没有整块漏分或误分。单层的假阴性（461）约为假阳性（241）的 1.9 倍，对应 RVD 的轻微负值（−0.14%），说明模型整体上略偏“欠分割”。推测的来源是：训练时把 1 mm 的原图缩到 512×512、推理后再缩回原尺寸，两次插值加上 0.5 的阈值使边界收缩。可尝试的改进包括在原始分辨率上训练（patch 方式）、推理时先上采样概率图、或把阈值略降到 0.45。

@@FIG docs/figures/pred_example.png|15|图4-5 BANet 在 LIDC-IDRI-0017 上的预测结果与误差图（红=假阳性，蓝=假阴性）

困难病例主要来自病理改变。图 2-3 的 LIDC-IDRI-0016 右肺大片实变，只剩新月形通气区。lungmask 与我们的模型都只把通气部分当作肺，这符合“肺野”的标注口径，但也说明“实变区域算不算肺”在标注上存在歧义，需要结合临床用途明确约定。另有 8 例左右不对称度大于 0.25 的病例（0.26~0.72），多数是体位旋转或一侧肺气肿造成的。按层厚分层统计的结果显示，厚层（≥2 mm，22 例）与薄层（<2 mm，8 例）的 Dice 几乎相同（0.9847 vs 0.9843），说明重采样后的厚层病例并没有带来指标虚高（这可能是 lungmask 标签本身在各层间高度平滑所致，需进一步验证）。

## 4.8 讨论

本文的结果受到以下因素的限制。第一，参考掩膜来自 lungmask 的自动标注而不是人工金标准。模型学到的是“复现 lungmask 的输出”，Dice 0.98 属于“与伪标签的一致度”，会高估真实的临床精度；在把它用于临床之前，还需要人工精修的金标准来校准。第二，按照常用的肺野口径，肺内血管与支气管被包含在左右肺掩膜内，若要严格区分“只含气的肺实质”，需要额外的标注或密度阈值后处理。第三，本设计主要使用 2D/2.5D 切片级网络，没有与 3D 卷积或 nnU-Net 等强基线做全面比较；最后，数据基本来自单一公开数据集，跨中心、跨协议的泛化能力仍有待验证。

尽管如此，本文的结果已经说明：在 6 GB 显存的消费级显卡上，合理的预处理、数据采样与模型设计可以取得接近 0.98 的高质量肺实质分割结果，且边界类指标能够灵敏地反映不同的改进。

## 4.9 本章小结

本章在 test 30 例上系统比较了阈值法、U-Net 2D/2.5D、BANet、BANet+2.5D、TTA 与后处理等配置，给出了 Dice、IoU、HD95、ASSD、边界 F1、RVD、像素准确率等指标与配对 Wilcoxon 检验、3 种子稳定性实验。最终三分类模型前景平均 Dice 0.9791，二分类 BANet+后处理 Dice 0.9858、HD95 1.138 mm，均满足并超过了任务“精确度 0.8 以上”的要求。

# 第5章 系统实现与测试

## 5.1 系统总体架构

本文实现的肺实质分割系统由数据层、模型层、应用层三部分组成。数据层负责 DICOM/NIfTI 读取、预处理、质控和划分；模型层负责 U-Net/BANet 的训练、推理与评估；应用层提供 Gradio 可视化演示和单病例命令行推理。所有模块均以 Python 脚本组织，并通过 config/splits 等 JSON 文件保持实验可复现。

系统主要目录如下：src/data 存放 DICOM 读取、重采样、预处理、数据集与数据增强；src/models 存放 U-Net 与 BANet；src/engine 存放损失函数、评价指标、训练循环、后处理、质控；src/infer 存放 TTA；app 存放 Gradio 演示程序；scripts 存放从数据准备到训练、评估、推理的编号脚本。

## 5.2 主要功能模块

（1）数据预处理模块：scripts/01_preprocess.py 把 DICOM 序列或 NIfTI 统一转换为 1 mm 各向同性的 npy 缓存，并输出 qc_report.csv。核心函数为 preprocess_case，它依次完成读入、重采样、肺窗归一化和落盘。

（2）数据集与模型模块：LungSliceDataset 按病例采样并实现在线增强；UNet 与 BANet 为网络定义；DiceBCELoss、MulticlassDiceCELoss 为损失函数。

（3）训练与评估模块：scripts/06_train.py（二分类）与 15_train_mc.py（三分类）执行训练；07_eval.py 与 16_eval_mc.py 在给定划分上计算全部指标并把逐病例结果保存为 CSV/JSON。

（4）推理模块：scripts/17_predict.py 支持对一份新的 CT（DICOM 目录或 .nii/.nii.gz）做端到端推理，输出 mask.nii.gz（0=背景、1=右肺、2=左肺，1 mm）、summary.json 与 preview.png。它依次完成读入、1 mm 重采样、肺窗归一化、3 类 U-Net 推理、逐类后处理、保存掩膜与体积。

（5）演示模块：app/demo_mc.py 基于 Gradio 建立一个交互页面，可以选择病例、拖动切片，实时显示右肺（红）与左肺（蓝）的分割结果、Dice 和体积。

## 5.3 系统测试

（1）单元测试：项目包含 94 个 pytest 单元测试，覆盖评价指标（Dice、HD95、ASSD 等的手算检验）、DICOM 读取与预处理、数据增强、损失函数、后处理与 BANet 等模块，全部通过。

（2）端到端推理测试：以 LIDC-IDRI-0007 的 DICOM 原始序列（145 层）为输入运行 17_predict.py，输出 362×400×400 的三分类掩膜，与参考掩膜比较得到 Dice 0.9821（右 0.9824、左 0.9817），单例耗时约 16 s（RTX 4050）。以同一病例的 NIfTI 图像输入，结果一致。

（3）界面演示：运行 app/demo_mc.py 后可在浏览器中打开交互页面（图 4-3 即为其渲染效果），选择不同病例与切片查看分割结果。

## 5.4 本章小结

本章介绍了系统的总体架构、主要功能模块以及单元测试与端到端测试结果。系统覆盖了从 CT 读取到分割、后处理、评估和推理部署的完整流程，能够满足课程设计的演示与验收要求。

# 第6章 总结与展望

## 6.1 工作总结

本文围绕“基于深度学习的肺部 CT 肺实质区域分割”课程设计任务，完成了一套从数据获取到系统演示的完整肺实质分割系统。主要工作与结果如下：

（1）构建了 198 例 LIDC-IDRI 数据的处理流水线：DICOM 读取与 HU 换算、1 mm 重采样、肺窗归一化与三维质控，得到 64,725 张 1 mm 切片，并按病例划分为 136/29/30 例。

（2）建立了三分类（背景/右肺/左肺）参考掩膜与 3 类 U-Net 模型。测试集上前景平均 Dice 达到 0.9791、像素准确率 0.9957，右肺与左肺 Dice 分别为 0.9796 与 0.9786，满足“自动分割左右肺实质、精确度 0.8 以上”的任务要求。

（3）在二分类任务上，系统比较了阈值法、U-Net 2D、U-Net 2.5D、BANet 以及 BANet+2.5D 等配置，并做了配对 Wilcoxon 检验和 3 种子稳定性实验，最终 BANet+后处理取得 Dice 0.9858、HD95 1.138 mm、ASSD 0.545 mm，优于阈值法的 0.9647 / 41.24 mm / 7.16 mm。

（4）实现了三维后处理、Gradio 交互演示与单病例推理脚本，并通过 94 个单元测试与端到端测试验证了系统的正确性。

## 6.2 创新点

本文的主要创新点有：（1）设计并实现了边界感知双头网络 BANet，只增加 0.12% 的参数，就让 HD95 相对 U-Net 2D 降低约 0.097 mm、ASSD 降低约 0.091 mm、RVD 从 −0.56% 改善到 −0.14%。（2）将 2.5D 上下文与三分类左右肺分割结合，系统比较了它们与边界感知的互补性，并发现两类改进作用于同一误差源、组合没有额外增益。（3）详细分析了扫描层厚、标签噪声、左右标签翻转等数据侧问题，并给出了对应的工程处理方案。

## 6.3 不足与展望

本文仍存在一些不足。首先，训练参考掩膜来自 lungmask 自动标注，缺乏人工精修的金标准，0.98 的 Dice 反映的是与伪标签的一致度；后续可以通过少量病例的人工精修来校准并估计标签噪声。其次，模型以 2D/2.5D 为主，未与 3D U-Net、nnU-Net 等强基线全面比较；再次，对肺内血管、支气管的细分以及气胸、胸腔积液等病理状态的鲁棒性还没有充分研究。

未来的工作可以围绕以下方向展开：引入 3D 卷积或 Transformer 结构并在更大数据上预训练；使用半监督或噪声鲁棒损失缓解伪标签噪声；加入边界距离图与拓扑约束；开发一个面向临床使用的分割—定量分析系统。

# 参考文献

[1] Armato S G III, McLennan G, Bidaut L, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans. Medical Physics, 2011, 38(2): 915–931.

[2] Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, LNCS 9351: 234–241.

[3] Çiçek Ö, Abdulkadir A, Lienkamp S, et al. 3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation. MICCAI 2016: 424–432.

[4] Milletari F, Navab N, Ahmadi S A. V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation. International Conference on 3D Vision (3DV), 2016.

[5] Zhou Z, Siddiquee M M R, Tajbakhsh N, et al. UNet++: A Nested U-Net Architecture for Medical Image Segmentation. DLMIA 2018.

[6] Oktay O, Schlemper J, Le Folgoc L, et al. Attention U-Net: Learning Where to Look for the Pancreas. MIDL 2018, arXiv:1804.03999.

[7] Isensee F, Jaeger P F, Kohl S A A, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 2021, 18: 203–211.

[8] Hofmanninger J, Prayer F, Pan J, et al. Automatic lung segmentation in routine imaging is primarily a data diversity problem, not a methodology problem. European Radiology Experimental, 2020, 4: 50.

[9] Chen J, Lu Y, Yu Q, et al. TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation. arXiv:2102.04306, 2021.

[10] Hatamizadeh A, Tang Y, Nath V, et al. UNETR: Transformers for 3D Medical Image Segmentation. WACV 2022.

[11] Cao H, Wang Y, Chen J, et al. Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation. ECCV 2021 Workshops.

[12] Shit S, Paetzold J C, Sekuboyina A, et al. clDice — a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation. CVPR 2021.

[13] Kervadec H, Bouchtiba J, Desrosiers C, et al. Boundary loss for highly unbalanced segmentation. MIDL 2019.

[14] Setio A A A, Traverso A, de Bel T, et al. Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images: the LUNA16 challenge. Medical Image Analysis, 2017, 42: 1–13.

[15] Loshchilov I, Hutter F. Decoupled Weight Decay Regularization. ICLR 2019.

[16] Kingma D P, Ba J. Adam: A Method for Stochastic Optimization. ICLR 2015.

[17] Chen L C, Zhu Y, Papandreou G, et al. Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation. ECCV 2018.

[18] Cardoso M J, Li W, Brown R, et al. MONAI: An open-source framework for deep learning in healthcare. arXiv:2211.02701, 2022.

# 附录

## 附录A 主要文件与代码结构

数据与结果：data/raw/lidc（原始 DICOM）、data/processed/imagesTr（1 mm 归一化 CT，float16）、data/processed/masks_mcTr（三分类掩膜 0/1/2）、data/processed/masksTr（二分类掩膜）、data/processed/splits.json（数据划分）。

代码：src/data/dicom_io.py（DICOM 读取）、src/data/resample.py（重采样与归一化）、src/data/preprocess.py（预处理流水线）、src/data/dataset.py 与 dataset_mc.py（数据集与增强）、src/models/unet.py 与 banet.py（模型）、src/engine/losses.py、metrics.py、trainer.py、trainer_mc.py、postprocess.py、qc.py（损失、指标、训练、后处理、质控）、src/infer/tta.py（测试时增强）。

脚本：scripts/01_preprocess.py（预处理）、06_train.py 与 15_train_mc.py（训练）、07_eval.py 与 16_eval_mc.py（评估）、14_make_multiclass_masks.py（三分类掩膜）、17_predict.py（单病例推理）。

## 附录B 复现命令

@@CODE python scripts/14_make_multiclass_masks.py

@@CODE python scripts/15_train_mc.py --name unet3c_v2 --channels 1 --epochs 15

@@CODE python scripts/16_eval_mc.py --ckpt experiments/unet3c_v2/best.pth --split test

@@CODE python scripts/16_eval_mc.py --ckpt experiments/unet3c_v2/best.pth --split test --postprocess

@@CODE python scripts/17_predict.py --src D:/lidc_refine/in/LIDC-IDRI-0007/image.nii.gz --show-preview

@@CODE python app/demo_mc.py --port 7861

@@CODE python -m pytest -q

## 附录C 主要结果文件

- experiments/unet3c_v2/eval_test_mc.csv：三分类模型逐病例测试指标
- experiments/unet3c_v2/eval_test_mc_pp.csv：加后处理的三分类测试指标
- experiments/unet3c_v2/log.csv：三分类训练日志
- experiments/banet2d/eval_test.csv 与 eval_test_pp.csv：BANet 测试结果
- experiments/unet2d、unet25d、banet25d 下的 eval_test*.csv：对照实验结果
- experiments/classical/eval_test.json：阈值法基线
- docs/figures/：论文插图
