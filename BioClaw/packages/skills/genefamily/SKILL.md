---
name: genefamily
description: Create an aligned gene-family structure figure combining a phylogenetic tree, subfamily annotations, conserved motifs, protein domains, and exon-intron structures. Use when users ask for 基因家族结构综合图、基因家族进化树加结构图、motif/domain/exon comparison, or an aligned gene family architecture visualization.
---

# Gene Family Structure

Use `scripts/render_genefamily.py` through the BioClaw host action `render_genefamily`.

## Workflow

1. Read the selected ZIP package without extracting arbitrary paths.
2. Parse `tree.nwk` and align every panel to the tree terminal order.
3. Validate gene identifiers and interval bounds across `genes.csv`, `motifs.csv`, `domains.csv`, and `structures.csv`.
4. Render the tree, subfamily strip, motif architecture, protein domains, and exon-intron structures as one aligned figure.
5. Return the standard BioClaw result with image formats, normalized tables, parameters, logs, and provenance.

## Input package

Require `tree.nwk` and `genes.csv`. Treat `motifs.csv`, `domains.csv`, and `structures.csv` as optional panels. See `references/method.md` for schemas. Use the example ZIP as a template.

## Natural-language edits

Translate requests to change the title, palette, figure size, font size, DPI, label visibility, legends, line widths, and enabled panels into action parameters. Re-run using the same package.

## Guardrails

- Do not infer missing phylogenetic relationships, motifs, domains, or exon coordinates.
- Do not silently discard identifiers absent from the tree; record warnings.
- Reject negative coordinates and intervals beyond declared protein or gene length.
- Treat the tree as user-supplied evidence; do not invent evolutionary significance.
