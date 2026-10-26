# Data and parameter contract

## Matrix

- Formats: `.csv`, `.tsv`, `.tab`, `.txt`, their `.gz` compressed variants, `.xlsx`, `.xlsm`, `.xls` and `.ods`.
- Wide matrices may use common feature headers such as `gene`, `gene_id`, `feature`, `symbol`, `OTU`, `ASV`, `基因` or `特征`; otherwise a unique non-numeric first column is used.
- Long/tidy tables are detected from feature, sample and value headers and pivoted locally. Duplicate feature/sample pairs require explicit preprocessing rather than silent aggregation.
- A wide table whose identifier header clearly denotes samples is transposed locally.
- Fully non-numeric annotation columns are ignored with a warning. Mixed numeric/non-numeric columns remain an error.
- If no clear label column exists, the Skill creates explicit row labels and records that adaptation as a warning; it never changes numeric values.
- Empty cells are invalid by default. `missing_strategy: row-mean` may be used only after explicit confirmation.
- At least 2 features and 2 samples are required.

## Parameters

```json
{
  "input_path": "D:/BioClaw/data/expr_matrix.csv",
  "layout": "auto",
  "header_row": "auto",
  "index_column": "auto",
  "feature_column": null,
  "sample_column": null,
  "value_column": null,
  "sheet_name": 0,
  "scaling": "row-zscore",
  "cluster_rows": true,
  "cluster_columns": true,
  "metric": "euclidean",
  "method": "ward",
  "palette": "blue-white-red",
  "center": 0,
  "figure_width": 12,
  "figure_height": 9,
  "row_label_size": 8,
  "column_label_size": 10,
  "max_plot_rows": 500,
  "output_stem": "heatmap"
}
```

Allowed palettes: `blue-white-red`, `blue-white-orange`, `viridis`, `magma`.

When rows exceed `max_plot_rows`, plot the rows with highest variance while keeping `clustered_matrix.csv` complete. Record this in `warnings` and `selection` in `result.json`.
