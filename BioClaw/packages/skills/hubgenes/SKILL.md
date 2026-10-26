---
name: hubgenes
description: Rank candidate hub genes from a weighted biological network using degree, strength, betweenness, closeness, and PageRank centrality. Use when users ask for Hub 基因筛选、网络核心基因、关键节点排名、PPI/共表达网络中心性分析, or hub-node visualization.
---

# Hub Gene Screening

Use `scripts/render_hubgenes.py` through the BioClaw action `render_hubgenes`.

## Workflow

1. Read an edge list and identify source, target, and optional weight columns.
2. Remove self-loops, merge duplicate edges, and apply the requested weight threshold.
3. Calculate declared centrality metrics on the real network.
4. Convert metrics to percentile ranks and calculate a transparent composite hub score.
5. Return the ranked table, top-gene table, normalized edges, network figure, parameters, logs, and provenance.

## Interpretation

Treat high-scoring nodes as candidate network hubs, not experimentally validated regulators. Compare metrics rather than relying on one centrality alone. Read `references/method.md` when explaining scores or disconnected networks.

## Natural-language edits

Map requests for a different top-N, metric combination, threshold, title, palette, label visibility, figure size, font size, or DPI to action parameters and re-run with the same input.

## Guardrails

- Preserve weight sign in exported data; use absolute weight only where connection strength or distance requires it.
- Record all filtering and duplicate-edge handling.
- Do not claim causal or regulatory relationships from centrality alone.
