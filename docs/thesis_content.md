# 第1章 设计任务分析与方案选择

## 1.1 研究背景与意义

肺癌的发病率和死亡率在恶性肿瘤中位居前列。低剂量螺旋 CT 是肺癌筛查和早期诊断的主要影像手段，一次胸部 CT 往往有数百张断层，放射科医生要逐层阅片。肺实质分割处在肺计算机辅助诊断、肺容积测量、肺功能评估和放疗计划的前端：只有先把含气的肺组织同胸壁、纵隔和体外空气区分开，后续的结节检测与定量分析才能限定在正确的解剖范围内。

人工勾画肺实质边界不仅耗时，而且不同医师之间存在观察者间差异，难以满足大批量、可重复的定量分析需求。因此，研究快速、准确、可复现的自动肺实质分割方法，具有明确的临床意义和工程价值。本课程设计的目标是完成一套可运行、可评估的肺部 CT 肺实质分割系统，在 LIDC-IDRI 公开数据集上给出定量的实验结果，并在此基础上讨论方法的结构设计与误差来源。

## 1.2 国内外研究现状

### 1.2.1 传统肺实质分割方法

早期的肺实质分割主要依赖手工设计的规则或经典优化方法。最典型的是阈值法：肺内气体在 CT 上表现为低密度（约 −950 HU 至 −700 HU），设定一个阈值（如 −400 HU）即可得到候选区域，再结合区域生长、形态学开闭运算、连通域筛选和轮廓修正得到肺掩膜。此外还有基于边缘检测、活动轮廓模型（Snake）、图割（Graph Cut）以及基于形状先验的可变形模型等方法。这类方法实现简单、可解释性强，但依赖阈值和形态学参数，对扫描协议、体位、病灶引起的密度变化十分敏感；当肺与气管、体外空气或实变组织相连时会整块失效。本文在 4.6 节用同一测试集验证了这一点：简单阈值法的 Dice 可达 0.9647，但由于把气管一并保留，HD95 高达 41.2 mm。

### 1.2.2 基于深度学习的医学图像分割

2015 年 Ronneberger 等提出的 U-Net 是全卷积网络在医学图像分割上的里程碑。它由对称的编码器—解码器组成，并通过跳跃连接把编码器的高分辨率特征直接拼接到解码器，使小样本条件下也能恢复精细边界[1]。随后 3D U-Net 把三维卷积引入体数据分割[2]，V-Net 提出了 Dice 损失[3]，UNet++ 和 Attention U-Net 分别用嵌套跳跃连接与注意力门控改进特征融合[4], [5]。Isensee 等提出的 nnU-Net 通过自动配置预处理、网络结构和训练策略，在多个医学分割挑战中取得了很强的基线表现[6]。

Transformer 也被用于这一任务：TransUNet、UNETR 和 Swin-Unet 借助自注意力建模长距离依赖[7], [8], [9]。损失函数方面，边界损失和拓扑保持的 clDice 针对类别不平衡和边界模糊做了改进[10], [11]。具体到肺实质分割，Hofmanninger 等发现常规影像上自动肺分割的瓶颈更多在数据多样性而非网络结构，并公开了在多个数据集上训练的 lungmask 模型[12]，目前它已被广泛用于肺分割的自动标注。

2023 年以后，医疗图像分割的讨论重心逐渐转向通用基础模型与更严格的评测基准。Segment Anything（SAM）把提示式分割推广到千万级掩膜数据上[13]；MedSAM 把这一思路迁移到医学影像，并在百万级图像-掩膜对上训练[14]；BiomedParse 尝试用一个模型统一多种生物医学图像的解析任务[15]；SAM-Med2D 系统评估了 SAM 在二维医学图像上的迁移[16]；MedSAM2 进一步把提示式分割扩展到三维影像与视频[17]。Transformer 化的卷积网络 MedNeXt[18] 与纯 Mamba 结构的 Mamba-UNet[19]、U-Mamba[20] 也在探索更高效的长程建模。Isensee 等 2024 年的 nnU-Net Revisited 用严格对照实验提醒：不少“新结构优于 U-Net”的说法源于不公平的验证设置，训练配方和基准设计同样关键[21]。在肺 CT 方向，TotalSegmentator 把 CT 器官分割扩展到 104 个结构并公开了模型[22]；Zhou 等构建的多中心肺 CT 分割框架用于急性呼吸窘迫综合征预测[23]；Dwivedi 等报道了对比增强胸部 CT 上肺分割的外部验证与放射学评估[24]；Amini 与 Klein 比较了 MOOSE、TotalSegmentator 与 LungMask 在肺叶分割上的表现[25]。国内同方向的硕士学位论文也值得借鉴：黄贺贺针对 U-Net 特征提取效率低、边界模糊的问题，尝试了多尺度融合与边界细化的肺实质分割模型[26]；蔡颖慧研究了鲁棒肺实质分割与肺部三维重建[27]。这些工作有一个共同点：数据和模型规模在变大，但面向具体任务的强基线、可复现协议与误差分析仍然不可缺少。

此外，UNETR++ 提出了更高效的 3D Transformer 分割结构[28]，VISTA3D 尝试用一个提示式基础模型覆盖三维医学影像[29]；Kashyap 等在 2025 年用集成深度学习做肺肿瘤的自动检测与分割[30]，Rafael-Palou 等报道了多中心、多发病灶肺癌分割的外部验证[31]。这些工作大多面向病灶或器官，和本文的肺实质分割目标不同，但它们对数据划分、外部验证和误差报告的强调是共通的。

### 1.2.3 数据集与评价指标

LIDC-IDRI 包含 1018 例胸部 CT 和 4 位放射科医师的结节标注[32]，LUNA16 是从中筛出的子集[33]，两者是肺部 CT 研究里最常用的公开数据。但它们只标注结节，没有肺实质掩膜，所以用自动标注模型产生参考掩膜成了普遍做法。指标方面，Dice 和 IoU 对边界的小偏移不敏感；HD95、ASSD 与边界 F1 能更直接地反映边界质量，本文因此两类指标都报。

## 1.3 任务要求与问题分析

### 1.3.1 任务要求

本课程设计给出的任务要求为：（1）完成一套肺部 CT 图像肺实质分割系统，实现 CT 影像读取、预处理、肺实质区域分割、后处理优化、结果评估的完整流程；（2）利用深度学习模型自动分割出左右肺实质区域，区分肺实质、胸腔背景、血管气管等无关区域；（3）精确度达到 0.8 以上。

### 1.3.2 肺实质的界定

在医学影像文献中，“肺野”与“肺实质”两个概念经常混用。肺野指胸膜以内的整个含气区域，包括肺内血管、支气管和叶间裂；严格的肺实质则只指含气的肺泡组织，需要把血管和支气管剔除。公开数据的标注通常采用“肺野”口径。本文遵循这一常用口径：把胸膜以内的整个肺区域作为分割目标，其中包含肺内血管与支气管；气管（隆突以上）、纵隔、胸壁、胸腔积液及体外空气归为背景。按照任务要求，模型输出 3 类：0 为背景，1 为右肺，2 为左肺，从而把左右肺实质分别分割出来。

### 1.3.3 技术难点

肺实质分割的难点主要体现在以下几个方面。（1）边界低对比度：肺与胸壁、纵隔之间的胸膜只有一两个像素宽，部分层厚较大的扫描中边界更模糊。（2）病理形变：实变、肺不张、胸腔积液会改变肺的密度与形状，甚至使含气肺组织只剩新月形（数据集中 LIDC-IDRI-0016 即为典型例子）。（3）解剖变异与连通：气管、主支气管与肺连通，阈值法和简单的区域方法很容易把它们并入肺区域。（4）扫描协议差异：本文使用的 198 例数据中，原始层厚从 0.5 mm 到 3.0 mm 不等，其中 2.5 mm 及以上占 63%，重采样到 1 mm 后层数会膨胀 2~2.5 倍，给训练采样和指标评价带来偏差。（5）类别不平衡：肺在体素中只占约 10%，直接以像素准确率为优化目标会偏向背景。

## 1.4 总体方案与技术路线

难度摆在这里，本文把总体路线定为“数据—模型—后处理—评估—部署”，见图 1-1。几个关键选择如下。

（1）数据：LIDC-IDRI 经 DICOM 解析、HU 换算、1 mm 重采样和肺窗归一化后缓存成 npy；lungmask 产生 3 类参考掩膜；划分训练/验证/测试集以病例为单位，防止同一病例的相邻层泄漏。

（2）模型：主干用 U-Net，在 6 GB 显存的 RTX 4050 笔记本 GPU 上训练；比较 2D 与 2.5D 输入，并在 U-Net 上加边界感知双头分支 BANet；训练用混合精度、余弦退火和早停。

（3）采样与增强：每个 epoch 对每个病例固定取 8 张含前景切片，这样病例之间不因层数不同而权重失衡；增强只用水平翻转（3 类时同步交换左右肺标签）、±15° 旋转、缩放、平移、Gamma 与噪声等医学上说得通的变换。

（4）后处理：逐类保留最大连通域，再做三维填洞，把散在的假阳性去掉。

（5）评估：Dice、IoU、HD95、ASSD、边界 F1、相对体积差 RVD 和像素准确率，另做配对 Wilcoxon 检验与 3 个随机种子的稳定性实验。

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

LIDC-IDRI（Lung Image Database Consortium and Image Database Resource Initiative）由七个学术中心与八家医学影像公司共同建立，包含 1018 例胸部 CT 及四位放射科医师的结节标注[32]，是肺结节检测和肺部影像分析领域引用最多的公开数据集。本文通过 NCI Imaging Data Commons（IDC）的公开镜像获取数据：下载 200 个 CT 序列，对应 198 例患者（有 2 例患者各有 2 个序列），原始 DICOM 共 17.45 GB。

需要指出的是，LIDC-IDRI 并没有肺实质掩膜，只有结节的 XML 标注。为了完成像素级监督训练，本文使用 Hofmanninger 等提出的 lungmask 模型（R231，在多个数据集上训练的 U-Net）自动生成参考掩膜[12]。lungmask 的原始输出是三类标签：1 表示右肺、2 表示左肺、0 表示背景。为了得到“左右肺分开”的训练目标，我们保留了其原始标签而没有二值化。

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

每张切片训练时在线增强：水平翻转（p=0.5）、随机旋转 ±15°、随机缩放 0.9~1.1、平移 ±5%、Gamma 0.8~1.25、亮度扰动、高斯噪声和随机 Cutout。几何变换对图像用双线性插值、对掩膜用最近邻插值，避免把标注值改坏。

这里有一个容易被忽略的细节：二分类任务中水平翻转在解剖上是成立的（左右肺都算前景）；但在三分类（右肺 1、左肺 2）任务中，翻转之后必须把标签 1 与 2 互换，否则等于告诉网络“镜像后的左肺也叫右肺”。本文第一版三分类模型就因此出现过左右肺互相混淆，验证集前景 Dice 只有 0.8309；修正标签交换后同一个网络的 epoch-1 验证 Dice 就从 0.44 升到 0.93，最终达到 0.9791（见 4.4 节）。我们没有使用上下翻转或 90° 旋转，因为这些变换不符合胸部 CT 的解剖方向先验。

## 2.7 本章小结

这一章交代了 LIDC-IDRI 数据、lungmask 参考掩膜的生成与质控、DICOM 读取与 HU 换算、1 mm 重采样和肺窗归一化、按病例的数据划分以及数据增强。层厚差异对采样策略的影响、三类任务里水平翻转要交换左右标签这个细节，都在前面专门说了。

# 第3章 肺实质分割模型设计

## 3.1 U-Net 基线模型

### 3.1.1 网络整体结构

U-Net 由编码器、解码器和跳跃连接组成[1]，如图 3-1 所示。编码器由多个“卷积—批归一化—ReLU”模块和 2×2 最大池化堆叠而成，逐级降低分辨率并增加通道数；解码器通过上采样逐步恢复分辨率，并在每一层与编码器的同尺度特征做拼接。本文的 U-Net 取 base=32、depth=4：输入 512×512，经过 4 次下采样到 32×32，最深层通道数 512，参数量为 7.85 M。输出通道数 C=3 时对应三分类（背景、右肺、左肺），C=1 时对应二分类（肺、背景）。

@@FIG docs/figures/fig_unet_arch.png|15|图3-1 U-Net 结构示意图（base=32, depth=4）

每个卷积层的计算如式 (3-1)，即用大小为 k×k 的卷积核在输入上滑动求和：

@@EQ CONV

卷积后接批归一化（Batch Normalization，BN），用来减小内部协变量偏移、加速收敛。BN 对每个通道做标准化后再做仿射变换：

@@EQ BN

激活函数取 ReLU，即 f(x)=max(0,x)。解码器的上采样用双线性插值再接 3×3 卷积，没有用转置卷积：参数更少，也能避开棋盘伪影。

编码器第 l 层的特征经跳跃连接与解码器同层拼接，浅层的高分辨率信息因此能直接参与解码：

@@EQ SKIP

### 3.1.2 输出与 Softmax

三分类时网络对每个像素输出 3 个 logits z，经过 Softmax 得到类别概率：

@@EQ SOFTMAX

预测类别取概率最大的类。二分类时将输出通道数设为 1，经过 Sigmoid 后以 0.5 为阈值。

## 3.2 2.5D 输入

单张 2D 切片丢失了层间的解剖连续性，逐层预测在 z 方向容易出现抖动。一种简单有效的折中是把相邻的 3 张切片（z−1、z、z+1）作为 3 个通道输入网络，即“2.5D”输入；在体数据边界处复制首/末层而不是补零。相比 3D 卷积，2.5D 显存开销小、实现简单，又能给网络提供层间上下文。第四章的结果显示，2.5D 输入使 HD95 从 1.262 mm 降到 1.193 mm（p=0.025）、边界 F1 提高 0.0037。

## 3.3 边界感知双头网络 BANet

误差分析显示，肺实质分割的主要错误是边界上 1~2 个像素的偏差，Dice 对此不敏感。为了让边界得到更强的约束，本文在 U-Net 解码器末端加了一个轻量的边界预测头，称作边界感知双头网络 BANet。

设解码器最后一层特征为 F（通道数 base=32）。边界分支依次是 3×3 卷积、BN、ReLU 和 1×1 卷积，输出单通道边界 logits：

@@EQ BNDHEAD

边界真值 B 由掩膜的形态学梯度生成，即先对真值掩膜做膨胀 D(·)、再做腐蚀 E(·)，两者之差为边界带：

@@EQ BNDTARGET

边界分支用带正类权重的二元交叉熵监督。边界特征还会经过 1×1 卷积和 Sigmoid 生成空间门控，用来加权主分割分支的特征：F′ = F⊙(1+gate)，再由 1×1 卷积输出分割 logits。也就是说，边界预测的结果会反馈到分割特征的表达上。BANet 只增加约 9.3 K 参数（7.849 M → 7.858 M，约 0.12%），显存开销基本可以忽略。

## 3.4 层间一致性正则（探索）

为进一步增强 z 方向的平滑性，本文还试过层间一致性正则（Inter-Slice Consistency，ISC）：同一个位置取三组相邻切片视图（中心分别为 z−1、z、z+1），除了逐视图的分割监督，再要求相邻视图的预测一致：

@@EQ ISC

其中 softDice 是可微的 Dice 相似度。这个正则相当于在 2D 网络中间接加入了 z 方向平滑的先验。不过三视图 × 2.5D 输入的训练成本太高（单个 epoch 约 11 分钟），长时间训练时还出现过驱动层面的不稳定，这部分没有进入最终报告的定量结果，只留作后续讨论。

## 3.5 损失函数

二分类任务采用 Dice 损失与二元交叉熵（BCE）的加权和。三分类任务采用交叉熵与多类 Soft Dice 损失之和。对 N 个像素、C 个类别，交叉熵为：

@@EQ CE

多类 Soft Dice 损失定义为：

@@EQ DICE

其中 p 为 Softmax 概率，y 为 one-hot 真值，ε 为平滑项。总损失为：

@@EQ TOTAL

二分类时把上式中的多类 Dice 换成二值 Dice（对前景类计算），CE 换成 BCE 即可。BANet 的总损失在分割损失之上再加边界项：L = L_seg + λ·L_bnd，λ 取 0.5。

## 3.6 训练策略

训练统一用 AdamW 优化器（weight decay=1e-4），初始学习率 1e-3，前 2 个 epoch 线性 warmup，随后余弦退火到 5e-5；开启自动混合精度（AMP），梯度裁剪阈值 1.0。输入 512×512，batch size 8（BANet+2.5D 显存不够，取 6），训练 15 个 epoch。每个 epoch 在验证子集（前 6 例）上算 Dice，保存验证集前景平均 Dice 最高的权重；连续 15 个 epoch 无提升就提前停止。每个 epoch 对每个病例随机取 8 张含前景切片。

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

Dice 和 IoU 衡量的是重叠程度，边界的小偏移它们感觉不出来。为看清边界质量，记 ∂P、∂G 为两掩膜的表面体素集合，d(x,∂G) 是点 x 到 ∂G 的欧氏距离（换算成 mm），双向表面距离的 95% 分位数即 HD95：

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

有必要交代第一版三分类模型的教训：当时验证集前景 Dice 只有 0.8309。看混淆矩阵发现约 18% 的右肺体素被判成了左肺，根子就在 2.6 节说的“水平翻转没有交换左右标签”。改过来重训后（unet3c_v2）达到 0.9791。一个看似细小的实现细节，对左右肺任务的影响就有这么大。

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

本文的结果受几方面限制。其一，参考掩膜是 lungmask 自动标注的，不是人工金标准；模型学到的其实是“复现 lungmask”，Dice 0.98 反映的是与伪标签的一致度，会高估临床精度，真要用于临床还得靠人工精修的金标准校准。其二，按常用的肺野口径，肺内血管和支气管都算在左右肺掩膜里；若要严格区分“只含气的肺实质”，需要额外标注或密度阈值后处理。其三，主要用的是 2D/2.5D 切片级网络，没有和 3D 卷积或 nnU-Net 等强基线全面比较；其四，数据基本来自单一的公开数据集，跨中心、跨协议的泛化能力仍待验证。

即便如此，结果至少说明：在 6 GB 显存的消费级显卡上，合理的预处理、数据采样和模型设计能够拿到接近 0.98 的肺实质分割质量，边界类指标也能灵敏地反映不同改进。

## 4.9 本章小结

本章在 test 30 例上系统比较了阈值法、U-Net 2D/2.5D、BANet、BANet+2.5D、TTA 与后处理等配置，给出了 Dice、IoU、HD95、ASSD、边界 F1、RVD、像素准确率等指标与配对 Wilcoxon 检验、3 种子稳定性实验。最终三分类模型前景平均 Dice 0.9791，二分类 BANet+后处理 Dice 0.9858、HD95 1.138 mm，均满足并超过了任务“精确度 0.8 以上”的要求。

# 第5章 系统实现与测试

## 5.1 系统总体架构

系统分为数据层、模型层、应用层三块。数据层管 DICOM/NIfTI 读取、预处理、质控和划分；模型层管 U-Net/BANet 的训练、推理和评估；应用层提供 Gradio 演示和单病例命令行推理。所有模块都是 Python 脚本，实验配置用 config/splits 等 JSON 文件保存，便于复现。

目录分工大致如下：src/data 放 DICOM 读取、重采样、预处理、数据集与数据增强；src/models 放 U-Net 与 BANet；src/engine 放损失、指标、训练循环、后处理与质控；src/infer 放 TTA；app 放 Gradio 演示；scripts 里是从数据准备到训练、评估、推理的编号脚本。

## 5.2 主要功能模块

（1）数据预处理：scripts/01_preprocess.py 把 DICOM 序列或 NIfTI 统一转成 1 mm 各向同性的 npy 缓存，同时输出 qc_report.csv。核心函数 preprocess_case 依次做读入、重采样、肺窗归一化和落盘。

（2）数据集与模型模块：LungSliceDataset 按病例采样并实现在线增强；UNet 与 BANet 为网络定义；DiceBCELoss、MulticlassDiceCELoss 为损失函数。

（3）训练与评估模块：scripts/06_train.py（二分类）与 15_train_mc.py（三分类）执行训练；07_eval.py 与 16_eval_mc.py 在给定划分上计算全部指标并把逐病例结果保存为 CSV/JSON。

（4）推理：scripts/17_predict.py 支持拿一份新 CT（DICOM 目录或 .nii/.nii.gz）做端到端推理，输出 mask.nii.gz（0=背景，1=右肺，2=左肺，1 mm）、summary.json 和 preview.png。流程是读入 → 1 mm 重采样 → 肺窗归一化 → 3 类 U-Net 推理 → 逐类后处理 → 保存掩膜与体积。

（5）演示：app/demo_mc.py 用 Gradio 做了一个交互页面，可以选择病例、拖动切片，马上看到右肺（红）和左肺（蓝）的分割结果、Dice 和体积。

## 5.3 系统测试

（1）单元测试：项目带了 94 个 pytest 用例，涵盖指标（含 Dice、HD95、ASSD 的手算校验）、DICOM 读取与预处理、数据增强、损失、后处理和 BANet 等，全部通过。

（2）端到端推理：拿 LIDC-IDRI-0007 的原始 DICOM 序列（145 层）跑 17_predict.py，得到 362×400×400 的三分类掩膜，与参考掩膜比较 Dice 0.9821（右 0.9824、左 0.9817），单例约 16 s（RTX 4050）。换同一病例的 NIfTI 输入，结果一样。

（3）界面演示：运行 app/demo_mc.py 后在浏览器打开交互页面（图 4-3 就是它的渲染效果），可以换不同病例和切片查看分割结果。

## 5.4 本章小结

本章介绍了系统的总体架构、主要功能模块以及单元测试与端到端测试结果。系统覆盖了从 CT 读取到分割、后处理、评估和推理部署的完整流程，能够满足课程设计的演示与验收要求。

# 第6章 总结与展望

## 6.1 工作总结

这项工作按课程设计任务，围绕“基于深度学习的肺部 CT 肺实质区域分割”做了一套从数据获取到系统演示的完整系统。主要工作和结果如下。

（1）搭了 198 例 LIDC-IDRI 数据的处理流水线：DICOM 读取与 HU 换算、1 mm 重采样、肺窗归一化和三维质控，得到 64,725 张 1 mm 切片，按病例划成 136/29/30。

（2）建立了三分类（背景/右肺/左肺）参考掩膜和 3 类 U-Net。测试集前景平均 Dice 0.9791、像素准确率 0.9957，右肺和左肺分别是 0.9796 和 0.9786，达到“自动分割左右肺实质、精确度 0.8 以上”的要求。

（3）二分类任务上比较了阈值法、U-Net 2D、U-Net 2.5D、BANet 与 BANet+2.5D，并做了配对 Wilcoxon 检验和 3 个种子的稳定性实验。最终 BANet+后处理为 Dice 0.9858、HD95 1.138 mm、ASSD 0.545 mm，阈值法是 0.9647 / 41.24 mm / 7.16 mm。

（4）做了三维后处理、Gradio 交互演示和单病例推理脚本，94 个单元测试与端到端测试都通过。

## 6.2 创新点

本文的主要创新点有：（1）设计并实现了边界感知双头网络 BANet，只增加 0.12% 的参数，就让 HD95 相对 U-Net 2D 降低约 0.097 mm、ASSD 降低约 0.091 mm、RVD 从 −0.56% 改善到 −0.14%。（2）将 2.5D 上下文与三分类左右肺分割结合，系统比较了它们与边界感知的互补性，并发现两类改进作用于同一误差源、组合没有额外增益。（3）详细分析了扫描层厚、标签噪声、左右标签翻转等数据侧问题，并给出了对应的工程处理方案。

## 6.3 不足与展望

不足也有不少。训练掩膜来自 lungmask 自动标注，没有人工精修的金标准，0.98 的 Dice 只是与伪标签的一致度；后面可以挑少量病例人工精修，用来校准并估计标签噪声。模型以 2D/2.5D 为主，没有和 3D U-Net、nnU-Net 等强基线全面比较；肺内血管、支气管的细分，以及气胸、胸腔积液等病理状态下的鲁棒性也还没充分研究。

后续可以往几个方向走：引入 3D 卷积或 Transformer 并在更大数据上预训练；用半监督或噪声鲁棒损失缓解伪标签噪声；加入边界距离图与拓扑约束；做一个面向临床的分割—定量分析系统。

# 参考文献

[1] Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015, LNCS 9351: 234–241.
[2] Çiçek Ö, Abdulkadir A, Lienkamp S, et al. 3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation. MICCAI 2016: 424–432.
[3] Milletari F, Navab N, Ahmadi S A. V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation. International Conference on 3D Vision (3DV), 2016.
[4] Zhou Z, Siddiquee M M R, Tajbakhsh N, et al. UNet++: A Nested U-Net Architecture for Medical Image Segmentation. DLMIA 2018.
[5] Oktay O, Schlemper J, Le Folgoc L, et al. Attention U-Net: Learning Where to Look for the Pancreas. MIDL 2018, arXiv:1804.03999.
[6] Isensee F, Jaeger P F, Kohl S A A, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 2021, 18: 203–211.
[7] Chen J, Lu Y, Yu Q, et al. TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation. arXiv:2102.04306, 2021.
[8] Hatamizadeh A, Tang Y, Nath V, et al. UNETR: Transformers for 3D Medical Image Segmentation. WACV 2022.
[9] Cao H, Wang Y, Chen J, et al. Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation. ECCV 2021 Workshops.
[10] Shit S, Paetzold J C, Sekuboyina A, et al. clDice — a Novel Topology-Preserving Loss Function for Tubular Structure Segmentation. CVPR 2021.
[11] Kervadec H, Bouchtiba J, Desrosiers C, et al. Boundary loss for highly unbalanced segmentation. MIDL 2019.
[12] Hofmanninger J, Prayer F, Pan J, et al. Automatic lung segmentation in routine imaging is primarily a data diversity problem, not a methodology problem. European Radiology Experimental, 2020, 4: 50.
[13] KIRILLOV A, MINTUN E, RAVI N, et al. Segment anything[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2023: 4015-4026.
[14] MA J, HE Y, LI F, et al. Segment anything in medical images[J]. Nature Communications, 2024, 15: 654. DOI: 10.1038/s41467-024-44824-z.
[15] ZHAO T, GU Y, YANG J, et al. BiomedParse: a biomedical foundation model for image parsing of everything everywhere all at once[EB/OL]. arXiv:2405.12971, 2024.
[16] CHENG J, YE J, DENG Z, et al. SAM-Med2D[EB/OL]. arXiv:2308.16184, 2023.
[17] MA J, YANG Z, KIM S, et al. MedSAM2: segment anything in 3D medical images and videos[EB/OL]. arXiv:2504.03600, 2025.
[18] ROY S, KOEHLER G, ULRICH C, et al. MedNeXt: transformer-driven scaling of ConvNets for medical image segmentation[C]//Medical Image Computing and Computer Assisted Intervention (MICCAI). Cham: Springer, 2023: 405-415. DOI: 10.1007/978-3-031-43901-8_39.
[19] WANG Z, ZHENG J Q, ZHANG Y, et al. Mamba-UNet: UNet-like pure visual Mamba for medical image segmentation[EB/OL]. arXiv:2402.05079, 2024.
[20] MA J, LI F, WANG B. U-Mamba: enhancing long-range dependency for biomedical image segmentation[EB/OL]. arXiv:2401.04722, 2024.
[21] ISENSEE F, WALD T, ULRICH C, et al. nnU-Net revisited: a call for rigorous validation in 3D medical image segmentation[C]//Medical Image Computing and Computer Assisted Intervention (MICCAI). Cham: Springer, 2024: 488-498.
[22] WASSERTHAL J, BREIT H C, MEYER M T, et al. TotalSegmentator: robust segmentation of 104 anatomic structures in CT images[J]. Radiology: Artificial Intelligence, 2023, 5(5): e230024. DOI: 10.1148/ryai.230024.
[23] ZHOU Y, MEI S, WANG J, et al. Development and validation of a deep learning-based framework for automated lung CT segmentation and acute respiratory distress syndrome prediction: a multicenter cohort study[J]. eClinicalMedicine, 2024, 75: 102772. DOI: 10.1016/j.eclinm.2024.102772.
[24] DWIVEDI K, SHARKEY M, ALABED S, et al. External validation, radiological evaluation, and development of deep learning automatic lung segmentation in contrast-enhanced chest CT[J]. European Radiology, 2024, 34(4): 2727-2737.
[25] AMINI E, KLEIN R. Lung lobe segmentation: performance of open-source MOOSE, TotalSegmentator, and LungMask models compared to a local in-house model[J]. European Radiology Experimental, 2025, 9(1): 86.
[26] 黄贺贺. 基于深度学习的肺结节自动检测算法研究[D]. 镇江: 江苏科技大学, 2024.
[27] 蔡颖慧. 基于深度学习的鲁棒肺实质分割方法与肺部三维重建研究[D]. 常州: 常州大学, 2024.
[28] SHAKER A M, MAAZ M, RASHEED H A, et al. UNETR++: delving into efficient and accurate 3D medical image segmentation[J]. IEEE Transactions on Medical Imaging, 2024, 43(9): 3377-3390. DOI: 10.1109/TMI.2024.3398728.
[29] HE Y, GUO P, TANG Y, et al. VISTA3D: a unified segmentation foundation model for 3D medical imaging[C]//Advances in Neural Information Processing Systems (NeurIPS). 2024.
[30] KASHYAP M, WANG X, PANJWANI N, et al. Automated deep learning-based detection and segmentation of lung tumors at CT imaging[J]. Radiology, 2025, 314(1): e233029. DOI: 10.1148/radiol.233029.
[31] RAFAEL-PALOU X, JIMENEZ-PASTOR A, MARTÍ-BONMATÍ L, et al. Advancing deep learning-based segmentation for multiple lung cancer lesions in real-world multicenter CT scans[J]. European Radiology Experimental, 2025, 9: 78. DOI: 10.1186/s41747-025-00617-7.
[32] Armato S G III, McLennan G, Bidaut L, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans. Medical Physics, 2011, 38(2): 915–931.
[33] Setio A A A, Traverso A, de Bel T, et al. Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images: the LUNA16 challenge. Medical Image Analysis, 2017, 42: 1–13.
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
