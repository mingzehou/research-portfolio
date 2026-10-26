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
import pandas as pd
import seaborn as sns
from sklearn.manifold import MDS

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, resolve_palette, save_figure, setup_theme, write_json
from microbiome_common import distance_matrix, pcoa, read_abundance, transform_abundance


SKILL_ID = "bioclaw.ordination"
VERSION = "1.0.1"
DEFAULTS = {
    "orientation": "auto", "transform": "relative", "distance_metric": "braycurtis",
    "analysis": "both", "nmds_dimensions": 2, "nmds_max_iter": 500,
    "random_seed": 42, "palette": "bioclaw", "title": None,
    "figure_width": 13, "figure_height": 6.5, "font_scale": 0.9,
    "dpi": 300, "show_labels": False, "header_row": "auto", "sheet_name": 0,
}


def add_group_scatter(ax, frame: pd.DataFrame, x: str, y: str, palette, show_labels: bool) -> None:
    groups = list(dict.fromkeys(frame["group"].tolist()))
    colors = {group: palette[index % len(palette)] for index, group in enumerate(groups)}
    for group in groups:
        subset = frame[frame["group"] == group]
        ax.scatter(subset[x], subset[y], s=75, alpha=0.9, color=colors[group], edgecolor="white", linewidth=0.9, label=group)
        if len(subset) >= 3:
            ax.scatter(subset[x].mean(), subset[y].mean(), s=170, marker="X", color=colors[group], edgecolor="#17263b", linewidth=0.8)
        if show_labels:
            for row in subset.itertuples():
                ax.annotate(row.sample, (getattr(row, x), getattr(row, y)), xytext=(4, 4), textcoords="offset points", fontsize=6.5, color="#405269")
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=8, title="Group", title_fontsize=8)
    ax.axhline(0, color="#d8e0ea", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#d8e0ea", linewidth=0.8, zorder=0)
    ax.grid(color="#e9eef5", linewidth=0.7, alpha=0.8)
    sns.despine(ax=ax)


def run(params_path: Path, output_dir: Path) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入 PCoA 与 NMDS Skill v{VERSION}。")]

    matrix, groups, profile = read_abundance(source, params, warnings)
    transformed = transform_abundance(matrix, params["transform"])
    distance = distance_matrix(transformed, params["distance_metric"])
    pcoa_coordinates, explained, eigenvalues = pcoa(distance)
    coordinates = pd.DataFrame({
        "sample": matrix.index,
        "group": groups.reindex(matrix.index).values,
        "PCoA1": pcoa_coordinates["PCoA1"].values,
        "PCoA2": pcoa_coordinates["PCoA2"].values,
    })
    negative_fraction = float(abs(eigenvalues[eigenvalues < 0].sum()) / max(abs(eigenvalues).sum(), 1e-12))
    if negative_fraction > 0.05:
        warnings.append(f"距离矩阵含 {negative_fraction:.1%} 的负特征值贡献，PCoA 解释需谨慎")
    logs.append(log_entry("validation", "丰度矩阵检查完成", f"识别 {matrix.shape[0]} 个样本、{matrix.shape[1]} 个特征和 {groups.nunique()} 个分组。"))

    stress = None
    if params["analysis"] in {"both", "nmds"}:
        model = MDS(
            n_components=int(params["nmds_dimensions"]), metric=False,
            dissimilarity="precomputed", random_state=int(params["random_seed"]),
            n_init=6, max_iter=int(params["nmds_max_iter"]), eps=1e-5,
        )
        nmds = model.fit_transform(distance.to_numpy())
        coordinates["NMDS1"] = nmds[:, 0]
        coordinates["NMDS2"] = nmds[:, 1]
        stress = float(model.stress_)
        logs.append(log_entry("analysis", "NMDS 迭代完成", f"非度量排序已收敛或达到迭代上限，原始 stress={stress:.4f}。"))

    setup_theme(params["font_scale"])
    panels = 2 if params["analysis"] == "both" else 1
    fig, axes = plt.subplots(1, panels, figsize=(float(params["figure_width"]), float(params["figure_height"])), squeeze=False)
    palette = resolve_palette(params["palette"], max(groups.nunique(), 3))
    active_axes = axes[0]
    cursor = 0
    if params["analysis"] in {"both", "pcoa"}:
        ax = active_axes[cursor]
        add_group_scatter(ax, coordinates, "PCoA1", "PCoA2", palette, bool(params["show_labels"]))
        ax.set_xlabel(f"PCoA1 ({explained[0]:.1%})")
        ax.set_ylabel(f"PCoA2 ({explained[1]:.1%})")
        ax.set_title("PCoA", loc="left", fontweight="bold", fontsize=13)
        cursor += 1
    if params["analysis"] in {"both", "nmds"}:
        ax = active_axes[cursor]
        add_group_scatter(ax, coordinates, "NMDS1", "NMDS2", palette, bool(params["show_labels"]))
        ax.set_xlabel("NMDS1")
        ax.set_ylabel("NMDS2")
        ax.set_title(f"NMDS · stress {stress:.3f}", loc="left", fontweight="bold", fontsize=13)
    fig.suptitle(params["title"] or "Microbiome ordination", x=0.06, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.06, 0.93, f"{params['distance_metric']} distance · {params['transform']} transform", color="#66788e", fontsize=9)
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.9))
    images = save_figure(fig, output_dir, "ordination", params["dpi"])

    coordinate_path = output_dir / "ordination_coordinates.csv"
    distance_path = output_dir / "distance_matrix.csv"
    eigen_path = output_dir / "pcoa_eigenvalues.csv"
    params_path_out = output_dir / "params.json"
    coordinates.to_csv(coordinate_path, index=False)
    distance.to_csv(distance_path, index=True, index_label="sample")
    pd.DataFrame({"axis": [f"Axis{i + 1}" for i in range(len(explained))], "explained_fraction": explained}).to_csv(eigen_path, index=False)
    effective = {key: value for key, value in params.items() if key != "input_path"}
    write_json(params_path_out, effective)
    logs += [
        log_entry("analysis", "PCoA 计算完成", f"前两轴解释正特征值变异的 {explained[:2].sum():.1%}。"),
        log_entry("completion", "运行成功完成", "排序图、坐标表、距离矩阵、特征值和参数均已保存。"),
    ]
    artifacts = images + [
        artifact(coordinate_path, "table", "排序坐标", "text/csv"),
        artifact(distance_path, "table", "样本距离矩阵", "text/csv"),
        artifact(eigen_path, "table", "PCoA 特征值", "text/csv"),
        artifact(params_path_out, "parameters", "有效参数", "application/json"),
    ]
    distance_preview = distance.rename_axis("sample").reset_index()
    result = finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="PCoA 与 NMDS",
        input_summary={"name": source.name, "samples": matrix.shape[0], "features": matrix.shape[1]},
        parameters=effective, warnings=warnings, artifacts=artifacts,
        views=[
            {"id": "preview", "label": "预览", "kind": "image", "artifact": "ordination.png"},
            {"id": "coordinates", "label": "排序坐标", "kind": "table", "artifact": coordinate_path.name, "table": dataframe_preview(coordinates)},
            {"id": "distance", "label": "距离矩阵", "kind": "table", "artifact": distance_path.name, "table": dataframe_preview(distance_preview)},
        ],
        summary=f"基于 {params['distance_metric']} 距离完成 {matrix.shape[0]} 个样本的 PCoA{(' 与 NMDS' if stress is not None else '')}；PCoA 前两轴解释 {explained[:2].sum():.1%} 的正特征值变异。",
        facts=[
            {"label": "样本数", "value": str(matrix.shape[0])}, {"label": "特征数", "value": str(matrix.shape[1])},
            {"label": "PCoA 前两轴", "value": f"{explained[:2].sum():.1%}"}, {"label": "NMDS stress", "value": "未运行" if stress is None else f"{stress:.4f}"},
        ],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": profile, "distanceMetric": params["distance_metric"], "negativeEigenvalueFraction": negative_fraction},
    )
    return result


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
