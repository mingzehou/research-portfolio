---
name: alpha
description: 从微生物丰度矩阵计算 Alpha 多样性指标。用户要求 Shannon、Simpson、Chao1、物种丰富度、观察特征数或均匀度时使用。
---

# Alpha 多样性

读取用户主动选择的丰度矩阵，自动识别矩阵方向，按样本计算观察特征数、Shannon、Simpson、Inverse Simpson、Chao1 和 Pielou 均匀度，并输出逐样本表、分组摘要、图形和结构化日志。本 Skill 负责指数计算；组间显著性使用“Alpha 多样性组间检验” Skill。
