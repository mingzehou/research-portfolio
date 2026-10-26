# 方法说明

对每条染色体的变异位置排序。窗口起点为 `0, step_size, 2 × step_size ...`，每个窗口统计 `[start, start + window_size)` 内的变异数。

- `count`：显示每个窗口的原始变异数。
- `per_mb`：将窗口计数除以窗口实际覆盖的 Mb 数；末端不足完整窗口时按实际长度换算。

重叠窗口允许 `step_size < window_size`。VCF 只读取 CHROM 和 POS，并从 `##contig=<ID=...,length=...>` 提取染色体长度，不读取或输出完整基因型。
