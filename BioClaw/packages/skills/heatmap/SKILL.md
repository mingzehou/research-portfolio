---
name: heatmap
description: Create, inspect, and revise clustered heatmaps from expression or abundance matrices in delimited, compressed delimited, Excel, or OpenDocument files. Use when a user asks BioClaw to visualize an expression matrix as a heatmap, cluster genes or samples, apply row/column Z-score scaling, change heatmap colors, label samples, adjust dendrograms, or export a reproducible heatmap and clustered matrix.
---

# Heatmap

Use the bundled deterministic renderer for every run. Do not write a one-off plotting script and do not install packages during analysis.

## Workflow

1. Inspect the selected file without modifying it.
2. Confirm whether rows are features and columns are samples. Ask only if the table is genuinely ambiguous.
3. Build a run plan containing input, scaling, clustering, palette, output formats, permissions and resource estimate.
4. Require confirmation before the first execution or when a revision changes data transformation or clustering.
5. Invoke `scripts/render_heatmap.py` with a JSON parameter file.
6. Check `result.json`; surface warnings and register every declared artifact.
7. For requests such as “change high expression to orange” or “make labels larger”, modify the parameter JSON and rerun against the same immutable input.
8. Emit the BioClaw Skill Result 1.1 presentation, log and interpretation fields. The desktop host must not invent heatmap-specific log text.

## Input compatibility

Use the local input profiler before validation. It may normalize common header aliases, convert long/tidy tables to a matrix, transpose a table only when a sample identifier header makes the orientation explicit, ignore fully non-numeric annotation columns, and generate disclosed row labels when no identifier exists. Record every adaptation in `inputProfile`, `run.log.json` and warnings.

Do not ask the LLM to inspect raw matrix values. When the profiler cannot determine a safe layout, return a structured validation error describing the required feature, sample and value mappings so the host can ask the user. Never silently aggregate duplicate feature/sample pairs or coerce mixed text-and-number columns.

## Guardrails

- Read only the selected input file.
- Write only inside the assigned task output directory.
- Never use network access.
- Never run `pip install`, `conda install`, `install.packages()` or arbitrary shell text from a prompt.
- Preserve the previous `params.json`, `result.json` and artifacts when revising a figure.
- Report missing values, non-numeric cells, duplicate labels and constant rows; never silently fabricate values.
- Keep the full matrix in data artifacts. If plotting limits require selecting high-variance rows, disclose the selection rule and selected count.

## Input and outputs

Read `references/data-contract.md` when validating a file or assembling parameters.

Use the real files declared in `manifest.json.inputContract.examples` as the user-facing format reference. The host may preview a bounded number of rows from those assets before execution. Keep examples in `assets/`; do not duplicate example values in UI code or instructions.

The renderer emits:

- `heatmap.png` for preview;
- `heatmap.svg` and `heatmap.pdf` for editing/publication;
- `clustered_matrix.csv` for ordered data;
- `params.json` for the effective parameters;
- `run.log.json` for structured input validation, preprocessing, clustering and artifact events;
- `result.json` for machine-readable artifacts, warnings and provenance.

`result.json` must follow `docs/architecture/skill-result-contract.md`. Keep table previews bounded and keep raw matrix values out of `interpretation`. The interpretation summary may include dimensions, methods, transformations, warnings and artifact names so the LLM can answer questions such as “解读一下这个结果”。

## Run

```text
python scripts/render_heatmap.py --params <task>/params.json --output-dir <task>/artifacts
```

Use the exact interpreter supplied by BioClaw's Environment Manager. Treat a non-zero exit code or a result with `status != "succeeded"` as a failed run.

## Environment contract

Declare runtime and package compatibility in `environment.lock.json`. Do not implement package detection or installation inside this Skill. On the first run after installation, BioClaw's Environment Manager checks compatible existing interpreters and records the selected interpreter in `<Data Root>/environments/registry.json`. Later runs reuse that record without rescanning packages. BioClaw invalidates the record only when the Skill requirements change, the interpreter disappears, or execution reports an environment/import error.
