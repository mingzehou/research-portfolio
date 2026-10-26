---
name: gsea
description: 使用完整的带符号基因排序列表和 GMT 基因集执行本地预排序 GSEA，输出 ES、NES、置换 P 值、BH 校正和 leading edge。用户提供连续排序统计量并要求 GSEA 时使用；只有显著基因列表时改用 ORA。
---

# 预排序 GSEA

要求完整、去重、带方向的连续排序分数。根据用户 GMT 计算加权运行富集分数，通过固定随机种子的基因集置换估计同方向零分布、NES 与名义 P 值，再对本次条目做 BH 校正。输出正负富集条目、leading edge 和代表性运行曲线。该实现是 BioClaw 本地预排序方法，不冒充 Broad GSEA Desktop 的精确复刻。
