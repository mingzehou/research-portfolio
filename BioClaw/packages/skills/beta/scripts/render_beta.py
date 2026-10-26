#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, resolve_palette, save_figure, setup_theme, write_json
from microbiome_common import bh_adjust, distance_matrix, pairwise_groups, pcoa, read_abundance, transform_abundance


SKILL_ID = "bioclaw.beta"
VERSION = "1.0.1"
DEFAULTS = {
    "orientation": "auto", "transform": "relative", "distance_metric": "braycurtis",
    "permutations": 499, "random_seed": 42, "pairwise": True, "palette": "bioclaw",
    "title": None, "figure_width": 16, "figure_height": 6.3, "font_scale": 0.82,
    "dpi": 300, "show_labels": False, "header_row": "auto", "sheet_name": 0,
}


def permanova_stat(distance: np.ndarray, labels: np.ndarray) -> tuple[float, float, float, int, int]:
    n = len(labels)
    levels = list(dict.fromkeys(labels.tolist()))
    if len(levels) < 2 or n <= len(levels):
        raise ValueError("PERMANOVA 至少需要两个分组，且总样本数必须大于分组数")
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ np.square(distance) @ centering
    design = np.column_stack([(labels == level).astype(float) for level in levels])
    hat = design @ np.linalg.pinv(design.T @ design) @ design.T
    ss_between = float(np.trace(hat @ gram))
    ss_total = float(np.trace(gram))
    ss_within = max(ss_total - ss_between, 0.0)
    df_between = len(levels) - 1
    df_within = n - len(levels)
    pseudo_f = (ss_between / df_between) / max(ss_within / df_within, 1e-12)
    r_squared = ss_between / ss_total if ss_total > 0 else 0.0
    return pseudo_f, r_squared, ss_between, df_between, df_within


def permanova(distance: pd.DataFrame, groups: pd.Series, permutations: int, rng: np.random.Generator) -> dict:
    labels = groups.reindex(distance.index).astype(str).to_numpy()
    observed, r_squared, ss_between, df_between, df_within = permanova_stat(distance.to_numpy(), labels)
    exceed = 0
    for _ in range(permutations):
        permuted = rng.permutation(labels)
        statistic, *_ = permanova_stat(distance.to_numpy(), permuted)
        exceed += statistic >= observed - 1e-12
    return {
        "test": "PERMANOVA", "groups": len(np.unique(labels)), "samples": len(labels),
        "pseudo_f": observed, "r_squared": r_squared, "ss_between": ss_between,
        "df_between": df_between, "df_within": df_within, "permutations": permutations,
        "p_value": (exceed + 1) / (permutations + 1),
    }


def pairwise_permanova(distance: pd.DataFrame, groups: pd.Series, permutations: int, rng: np.random.Generator) -> pd.DataFrame:
    records = []
    for group_a, group_b in pairwise_groups(groups):
        samples = groups[groups.isin([group_a, group_b])].index.tolist()
        result = permanova(distance.loc[samples, samples], groups.loc[samples], permutations, rng)
        records.append({"group_a": group_a, "group_b": group_b, **result})
    frame = pd.DataFrame(records)
    frame["p_adjusted"] = bh_adjust(frame["p_value"].tolist())
    frame["significant_0_05"] = frame["p_adjusted"] < 0.05
    return frame


def dispersion_table(coordinates: pd.DataFrame, groups: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for group in groups.unique():
        samples = groups[groups == group].index
        subset = coordinates.loc[samples]
        centroid = subset.mean(axis=0).to_numpy()
        distances = np.linalg.norm(subset.to_numpy() - centroid, axis=1)
        for sample, value in zip(samples, distances):
            rows.append({"sample": sample, "group": group, "distance_to_centroid": float(value)})
    table = pd.DataFrame(rows)
    arrays = [group["distance_to_centroid"].to_numpy() for _, group in table.groupby("group")]
    statistic, p_value = stats.kruskal(*arrays)
    test = pd.DataFrame([{"test": "Kruskal-Wallis on distance to centroid", "groups": len(arrays), "statistic": statistic, "p_value": p_value}])
    return table, test


def plot_beta(coordinates: pd.DataFrame, explained: np.ndarray, distance: pd.DataFrame, dispersion: pd.DataFrame, params: dict, output_dir: Path) -> list[dict]:
    setup_theme(params["font_scale"])
    fig = plt.figure(figsize=(float(params["figure_width"]), float(params["figure_height"])), constrained_layout=True)
    grid = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.2, 1.0], wspace=0.08)
    scatter_ax = fig.add_subplot(grid[0, 0])
    heat_ax = fig.add_subplot(grid[0, 1])
    dispersion_ax = fig.add_subplot(grid[0, 2])
    groups = list(dict.fromkeys(coordinates["group"].tolist()))
    palette = resolve_palette(params["palette"], max(len(groups), 3))
    colors = {group: palette[index % len(palette)] for index, group in enumerate(groups)}
    for group in groups:
        subset = coordinates[coordinates["group"] == group]
        scatter_ax.scatter(subset["PCoA1"], subset["PCoA2"], s=72, color=colors[group], edgecolor="white", linewidth=0.8, alpha=0.9, label=group)
        scatter_ax.scatter(subset["PCoA1"].mean(), subset["PCoA2"].mean(), s=155, marker="X", color=colors[group], edgecolor="#17263b", linewidth=0.7)
        if params["show_labels"]:
            for row in subset.itertuples():
                scatter_ax.annotate(row.sample, (row.PCoA1, row.PCoA2), xytext=(3, 3), textcoords="offset points", fontsize=6.2)
    scatter_ax.set_xlabel(f"PCoA1 ({explained[0]:.1%})")
    scatter_ax.set_ylabel(f"PCoA2 ({explained[1]:.1%})")
    scatter_ax.set_title("Community structure", loc="left", fontweight="bold", fontsize=12)
    scatter_ax.legend(frameon=False, fontsize=7.8, title="Group", title_fontsize=8)
    scatter_ax.grid(color="#e8eef5", linewidth=0.7)
    sns.despine(ax=scatter_ax)

    order = coordinates.sort_values(["group", "sample"])["sample"].tolist()
    sns.heatmap(distance.loc[order, order], cmap="mako", square=True, cbar_kws={"label": params["distance_metric"], "shrink": 0.68}, xticklabels=False, yticklabels=False, ax=heat_ax)
    heat_ax.set_title("Sample distance matrix", loc="left", fontweight="bold", fontsize=12)
    heat_ax.set_xlabel(f"{len(order)} samples ordered by group")
    heat_ax.set_ylabel("")

    sns.boxplot(
        data=dispersion, x="group", y="distance_to_centroid", hue="group", order=groups,
        palette=palette, dodge=False, width=0.55, fliersize=0, ax=dispersion_ax,
    )
    if dispersion_ax.get_legend() is not None:
        dispersion_ax.get_legend().remove()
    sns.stripplot(data=dispersion, x="group", y="distance_to_centroid", order=groups, color="#24364d", alpha=0.65, jitter=0.15, size=4, ax=dispersion_ax)
    dispersion_ax.set_title("Within-group dispersion", loc="left", fontweight="bold", fontsize=12)
    dispersion_ax.set_xlabel("")
    dispersion_ax.set_ylabel("Distance to centroid")
    dispersion_ax.tick_params(axis="x", rotation=15)
    dispersion_ax.grid(axis="y", color="#e8eef5", linewidth=0.7)
    sns.despine(ax=dispersion_ax)
    fig.suptitle(params["title"] or "Beta diversity analysis", x=0.03, ha="left", fontsize=16, fontweight="bold")
    return save_figure(fig, output_dir, "beta-diversity", params["dpi"])


def run(params_path: Path, output_dir: Path) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入 Beta 多样性 Skill v{VERSION}。")]
    matrix, groups, profile = read_abundance(source, params, warnings)
    if groups.nunique() < 2:
        raise ValueError("Beta 多样性组间分析需要至少两个分组；可使用 Group_01 形式命名样本")
    transformed = transform_abundance(matrix, params["transform"])
    distance = distance_matrix(transformed, params["distance_metric"])
    coordinates_all, explained, eigenvalues = pcoa(distance)
    coordinates = pd.DataFrame({"sample": matrix.index, "group": groups.reindex(matrix.index).values, "PCoA1": coordinates_all["PCoA1"].values, "PCoA2": coordinates_all["PCoA2"].values})
    rng = np.random.default_rng(int(params["random_seed"]))
    global_result = permanova(distance, groups, int(params["permutations"]), rng)
    global_table = pd.DataFrame([global_result])
    pairwise = pairwise_permanova(distance, groups, int(params["permutations"]), rng) if params["pairwise"] else pd.DataFrame()
    dispersion, dispersion_test = dispersion_table(coordinates_all, groups)
    logs += [
        log_entry("validation", "丰度矩阵检查完成", f"识别 {matrix.shape[0]} 个样本、{matrix.shape[1]} 个特征和 {groups.nunique()} 个分组。"),
        log_entry("analysis", "PERMANOVA 完成", f"pseudo-F={global_result['pseudo_f']:.3f}，R²={global_result['r_squared']:.3f}，置换 p={global_result['p_value']:.4g}。"),
    ]
    images = plot_beta(coordinates, explained, distance, dispersion, params, output_dir)

    coordinate_path = output_dir / "beta_pcoa_coordinates.csv"
    distance_path = output_dir / "beta_distance_matrix.csv"
    permanova_path = output_dir / "permanova.csv"
    pairwise_path = output_dir / "pairwise_permanova.csv"
    dispersion_path = output_dir / "beta_dispersion.csv"
    dispersion_test_path = output_dir / "beta_dispersion_test.csv"
    params_out = output_dir / "params.json"
    coordinates.to_csv(coordinate_path, index=False)
    distance.to_csv(distance_path, index=True, index_label="sample")
    global_table.to_csv(permanova_path, index=False)
    if not pairwise.empty:
        pairwise.to_csv(pairwise_path, index=False)
    dispersion.to_csv(dispersion_path, index=False)
    dispersion_test.to_csv(dispersion_test_path, index=False)
    effective = {key: value for key, value in params.items() if key != "input_path"}
    write_json(params_out, effective)
    logs.append(log_entry("completion", "运行成功完成", "Beta 多样性图、距离矩阵、PERMANOVA、离散度和排序坐标均已保存。"))
    artifacts = images + [
        artifact(coordinate_path, "table", "Beta PCoA 坐标", "text/csv"), artifact(distance_path, "table", "Beta 距离矩阵", "text/csv"),
        artifact(permanova_path, "table", "PERMANOVA", "text/csv"), artifact(dispersion_path, "table", "组内离散度", "text/csv"),
        artifact(dispersion_test_path, "table", "离散度检验", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json"),
    ]
    if not pairwise.empty:
        artifacts.append(artifact(pairwise_path, "table", "两两 PERMANOVA", "text/csv"))
    views = [
        {"id": "preview", "label": "预览", "kind": "image", "artifact": "beta-diversity.png"},
        {"id": "permanova", "label": "PERMANOVA", "kind": "table", "artifact": permanova_path.name, "table": dataframe_preview(global_table)},
        {"id": "coordinates", "label": "排序坐标", "kind": "table", "artifact": coordinate_path.name, "table": dataframe_preview(coordinates)},
        {"id": "dispersion", "label": "离散度", "kind": "table", "artifact": dispersion_path.name, "table": dataframe_preview(dispersion)},
    ]
    if not pairwise.empty:
        views.insert(2, {"id": "pairwise", "label": "两两比较", "kind": "table", "artifact": pairwise_path.name, "table": dataframe_preview(pairwise)})
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="Beta 多样性",
        input_summary={"name": source.name, "samples": matrix.shape[0], "features": matrix.shape[1], "groups": groups.nunique()},
        parameters=effective, warnings=warnings, artifacts=artifacts, views=views,
        summary=f"基于 {params['distance_metric']} 距离完成 {groups.nunique()} 组、{matrix.shape[0]} 个样本的 Beta 多样性分析；PERMANOVA pseudo-F={global_result['pseudo_f']:.3f}，R²={global_result['r_squared']:.3f}，p={global_result['p_value']:.4g}。",
        facts=[
            {"label": "样本数", "value": str(matrix.shape[0])}, {"label": "分组数", "value": str(groups.nunique())},
            {"label": "PERMANOVA p", "value": f"{global_result['p_value']:.4g}"}, {"label": "PERMANOVA R²", "value": f"{global_result['r_squared']:.3f}"},
        ],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": profile, "negativeEigenvalueFraction": float(abs(eigenvalues[eigenvalues < 0].sum()) / max(abs(eigenvalues).sum(), 1e-12))},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.params.resolve(strict=True), args.output_dir.resolve())
        print(json.dumps({"status": result["status"], "artifacts": len(result["artifacts"])}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
