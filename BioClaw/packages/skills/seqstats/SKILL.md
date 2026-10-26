---
name: seqstats
description: Compute FASTA and FASTQ sequence statistics and quality-control plots without external command-line tools. Use for quick inspection of nucleotide or protein files, read-length distributions, GC content, N50, ambiguous bases, and FASTQ quality.
---

# FASTA/FASTQ 序列统计

自动识别 FASTA、FASTQ 及其 gzip 压缩文件，流式读取序列，计算记录数、总长度、最短/最长/平均长度、N50、GC、N 比例和可用的 FASTQ 平均质量。输出质量控制面板、逐记录统计表、汇总 JSON、参数和日志。

该 Skill 不执行比对或物种注释。可通过参数限制最大读取记录数，并调整标题、配色、字体、尺寸和 DPI。示例见 `assets/example-sequences.fasta`。

