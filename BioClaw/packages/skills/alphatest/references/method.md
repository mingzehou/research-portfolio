# 方法说明

- 两组总体比较使用双侧 Mann–Whitney U，效应量报告秩二列相关。
- 三组及以上总体比较使用 Kruskal–Wallis，效应量报告 epsilon-squared。
- 两两比较统一使用 Mann–Whitney U，并对 p 值执行 Benjamini–Hochberg 校正。
- 每组至少保留两个有效值；缺失的指标值不参与统计。
- 多样性差异可能受测序深度、批次和协变量影响，本 Skill 不自动替代分层或多因素模型。
