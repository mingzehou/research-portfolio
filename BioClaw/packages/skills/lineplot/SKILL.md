---
name: lineplot
description: Create publication-ready trend and time-series plots from tabular data with optional groups, replicates, markers, and uncertainty bands. Use for growth curves, longitudinal measurements, dose responses, and ordered condition series.
---

# 趋势图与时间序列

1. 读取 CSV、TSV 或 Excel 表格，识别时间/顺序列、数值列和可选分组列。
2. 有重复观测时按组汇总均值，并按参数绘制 SD、SE 或 95% CI。
3. 数值时间按数值排序，文本时间按首次出现顺序排序。
4. 输出 PNG、SVG、PDF、汇总表、参数与结构化日志。

输入至少包含一个顺序列和一个数值列，可选分组和重复编号列。使用 `assets/example-lineplot.csv` 查看示例。通过同一动作修改配色、标题、坐标轴、字体、尺寸、DPI、点标记、图例、网格和误差带，并用新参数重新运行。

