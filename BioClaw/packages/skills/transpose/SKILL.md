---
name: transpose
description: 识别科研矩阵中行和列分别代表样本、基因或其他特征，并在用户确认的目标方向下保留或转置矩阵。用户提到行列反了、样本在行、基因在列、矩阵转置或下游 Skill 要求 features-by-samples 时使用。
---

# Transpose

检查矩阵方向并生成目标方向的独立结果文件，原始文件保持不变。

- `features_by_samples`：行是基因、OTU、蛋白或其他特征，列是样本。
- `samples_by_features`：行是样本，列是特征。
- 自动模式依据首列标题、行列标签和数值密度判断当前方向。

自动判断属于启发式结果。运行前核对目标方向，运行后查看 `orientation.json` 中的依据和置信度。
