---
name: abundance
description: Create stacked composition and relative-abundance charts from long or wide tabular data. Use for microbiome taxa, metabolite classes, functional categories, genotype composition, and other part-to-whole comparisons across samples.
---

# 组成丰度堆叠图

接受 `sample/category/value` 长表，或“首列样本、其余列为类别”的宽表。校验非负数值，可按样本转换为相对丰度；保留丰度最高的前 N 个类别，其余合并为 `Other`。输出堆叠图、整理后的组成表、类别汇总、参数和日志。

可重新设置配色、类别数量、是否归一化、标题、标签、字体、尺寸、DPI、图例和网格。示例见 `assets/example-abundance.csv`。

