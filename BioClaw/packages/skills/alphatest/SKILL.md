---
name: alphatest
description: 对 Alpha 多样性指数进行组间非参数检验。用户要求比较 Shannon、Simpson、Chao1 或丰富度在不同分组之间是否显著时使用。
---

# Alpha 多样性组间检验

读取用户主动选择的 Alpha 指数表，或从丰度矩阵现场计算指数。两个分组执行 Mann–Whitney U 检验，三个及以上分组执行 Kruskal–Wallis 检验；所有两两比较使用 BH 方法校正，并同时报告效应量。统计显著不等于生物学重要，结果需要结合样本量、测序深度和实验设计解释。
