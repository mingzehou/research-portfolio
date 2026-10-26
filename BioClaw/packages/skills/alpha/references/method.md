# 方法说明

- Shannon 使用自然对数；Simpson 报告 `1-D`；Inverse Simpson 报告 `1/D`。
- Chao1 使用基于 singleton 和 doubleton 的偏差校正估计式。
- Pielou 均匀度为 Shannon 除以观察特征数的自然对数。
- 丰富度类指标对测序深度和稀释策略敏感，不同批次数据不应只凭指数高低直接下结论。
- 组间显著性不在本 Skill 中推断，应使用 M03 并结合多重检验校正。
