---
name: genemap
description: Draw gene and sequence feature maps from simplified annotation tables, GFF/GFF3, or GenBank files. Use for plasmids, genomic regions, operons, gene models, domains, regulatory elements, and publication-ready locus diagrams.
---

# 基因与序列结构图

接受简化注释表、GFF/GFF3 或 GenBank。统一提取序列名、起止位置、方向、标签和特征类型，自动分配重叠轨道后绘制方向箭头与坐标尺。输出结构图、标准化特征表、参数和日志。

简化表至少包含 `start`、`end`；可选 `sequence`、`strand`、`label`、`feature` 和 `color`。支持修改配色、标题、标签、字体、尺寸、DPI 和坐标显示。示例见 `assets/example-genemap.csv`。

