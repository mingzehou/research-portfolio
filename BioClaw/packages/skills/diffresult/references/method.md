# 标准输出

标准表包含 `feature`、`comparison`、`estimate`、`effect_type`、`log2FC`、`pvalue`、`padj` 和 `status`。普通 Fold Change 在全部为正时转换为 log2FC；只有 P 值时重新计算 BH 校正值。整理结果不改变原统计方法，也不会把筛选阈值描述成重新检验。
