# 方法边界

- 默认使用不假定方差相等的 Welch t 检验；等级数据或明显偏态数据可选 Mann–Whitney U。
- P 值按本次所有有效特征使用 Benjamini–Hochberg 方法校正。
- 非负数据计算 log2FC；含负值的数据保留均值差，避免伪造倍数变化。
- 原始 RNA-seq 计数需要负二项模型，本 Skill 不替代 DESeq2、edgeR 或 limma-voom。
