---
name: enrichresult
description: 清洗并统一 ORA、GSEA、clusterProfiler、g:Profiler 和常见 GO/KEGG/Reactome 富集结果字段。用户要求整理富集表、统一 GeneRatio/P 值/FDR 或准备气泡图和多组比较输入时使用；不重新进行富集检验。
---

# 富集结果整理

自动映射条目 ID、描述、来源、比较、方法、P 值、校正 P 值、比例、计数、效应和命中基因。缺少校正 P 值时对本次有效条目执行 BH 校正；保留实际来源，物种及数据库版本以输入元数据为准。输出标准表、显著表、概览图、字段映射、参数与结构化日志。
