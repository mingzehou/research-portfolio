---
name: ordination
description: 对丰度矩阵执行 PCoA 与 NMDS 排序分析。用户提出主坐标分析、非度量多维尺度分析、Bray-Curtis 排序或样本群落结构可视化时使用。
---

# PCoA 与 NMDS

读取用户主动选择的丰度矩阵，自动识别矩阵方向和样本分组，计算样本距离并输出 PCoA、NMDS、排序坐标、距离矩阵和结构化日志。排序分离表示距离结构，不自动等同于组间差异显著；显著性应使用 Beta 多样性 Skill 的 PERMANOVA 结果判断。
