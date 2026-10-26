---
name: roc
description: Evaluate binary prediction scores with ROC and precision-recall curves, AUC, average precision, thresholds, and multiple model groups. Use for classifiers, biomarkers, diagnostic scores, and risk-model comparisons.
---

# ROC 与 PR 曲线

读取真实标签和连续预测分数，支持单模型或含 `model` 列的长表。自动识别常见阳性标签，也可显式指定；输出 ROC/PR 双面板、AUC 与 AP 指标、曲线坐标、参数和日志。只接受同时包含正负样本的数据。

可调整配色、标题、字体、尺寸、DPI、图例和网格。示例见 `assets/example-roc.csv`。

