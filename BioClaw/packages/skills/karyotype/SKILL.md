---
name: karyotype
description: Render chromosome karyotype and ideogram figures from chromosome lengths, centromere coordinates, and optional cytogenetic or genomic bands. Use when users ask for a 核型图、染色体核型、染色体模式图、ideogram、centromere map, or chromosome band visualization.
---

# Chromosome Karyotype

Use the deterministic renderer in `scripts/render_karyotype.py` through the BioClaw host action `render_karyotype`.

## Workflow

1. Read the selected table and identify chromosome, length, centromere, and optional band columns.
2. Validate chromosome lengths and interval bounds before plotting.
3. Keep chromosome lengths on one shared scale; never normalize every chromosome to the same height.
4. Render optional bands and centromeres using their real genomic coordinates.
5. Return the standard BioClaw result with PNG, SVG, PDF, normalized table, chromosome summary, parameters, logs, and provenance.

## Input

Accept CSV, TSV, TXT, Excel, and ODS tables. Require one row per band or one row per chromosome. Require chromosome and chromosome length. Treat centromere and band columns as optional. See `references/method.md` for aliases and validation rules.

## Natural-language edits

Translate requests such as changing the title, chromosome or centromere colors, figure size, font size, DPI, band labels, length labels, and chromosome width into action parameters. Re-run the same action and preserve the original input file.

## Guardrails

- Do not invent missing centromere coordinates or chromosome lengths.
- Reject negative coordinates, reversed intervals that cannot be repaired, and intervals outside their chromosome.
- State clearly when the figure is an ideogram without centromere information.
- Base every reported count on normalized output tables rather than the image.
