# 基因家族结构综合图方法

## ZIP 文件结构

- `tree.nwk`（必需）：标准 Newick 树，末端名称作为所有面板的主键。
- `genes.csv`（必需）：`gene_id,group`。
- `motifs.csv`（可选）：`gene_id,start,end,motif`，坐标位于蛋白序列上。
- `domains.csv`（可选）：`gene_id,start,end,domain,protein_length`。
- `structures.csv`（可选）：`gene_id,start,end,feature,gene_length`；`feature` 可为 exon、CDS、UTR 等。

## 对齐与尺度

所有面板严格使用树末端顺序。motif 与 domain 面板使用蛋白坐标，gene structure 面板使用独立的基因跨度坐标，不混用单位。

## 输入检查

- 忽略表中不在树上的记录并给出警告。
- 必需表缺失、树末端名称重复、坐标为负或超出声明长度时停止运行。
- 可选表缺失时保留其余面板并记录警告。
