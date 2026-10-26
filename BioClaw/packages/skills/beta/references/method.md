# 方法说明

- 默认将每个样本转换为相对丰度，并计算 Bray–Curtis 距离。
- PERMANOVA 使用距离平方矩阵的 Gower 中心化，报告 pseudo-F、R² 和置换 p 值。
- 两两 PERMANOVA 使用相同置换次数，并对 p 值执行 BH 校正。
- 组内离散度使用 PCoA 正坐标空间中样本到组中心的距离，并以 Kruskal–Wallis 作提示性检验。
- 若离散度检验显著，PERMANOVA 的组间位置差异解释应更谨慎；复杂实验设计需要分层置换或专门统计模型。
