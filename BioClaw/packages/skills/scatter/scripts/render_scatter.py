#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, numeric_series, resolve_column, write_json

SKILL_ID, VERSION = "bioclaw.scatter", "1.1.0"
DEFAULTS = {"x_column": "auto", "y_column": "auto", "group_column": "auto", "label_column": "auto", "trendline": True, "palette": "bioclaw", "point_size": 54, "title": None, "x_label": None, "y_label": None, "figure_width": 9, "figure_height": 6.5, "font_scale": 1.0, "dpi": 300, "show_grid": True, "show_legend": True, "show_labels": False, "header_row": "auto", "sheet_name": 0}

def columns(frame: pd.DataFrame, params: dict) -> tuple[str, str, str | None, str | None]:
    x = resolve_column(frame, params["x_column"], {"x", "xvalue", "变量1", "横坐标"}, required=False)
    y = resolve_column(frame, params["y_column"], {"y", "yvalue", "变量2", "纵坐标"}, required=False)
    numeric = [str(column) for column in frame.columns if pd.to_numeric(frame[column], errors="coerce").notna().mean() >= .8]
    x = x or (numeric[0] if numeric else None); y = y or next((item for item in numeric if item != x), None)
    if not x or not y: raise ValueError("Could not identify two numeric columns; set x_column and y_column explicitly")
    group = resolve_column(frame, params["group_column"], {"group", "class", "category", "treatment", "分组", "组别", "处理"}, required=False)
    label = resolve_column(frame, params["label_column"], {"label", "name", "sample", "sampleid", "gene", "id", "名称", "样本", "基因"}, required=False)
    return x, y, group, label

def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True, exist_ok=True)
    input_path = Path(params["input_path"]).resolve(strict=True); warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入散点图 Skill v{VERSION}。")]
    frame, profile = load_table(input_path, params, warnings); x, y, group, label = columns(frame, params)
    extras = list(dict.fromkeys(([group] if group else []) + ([label] if label else [])))
    plot = frame[[x, y] + extras].copy(); plot[x] = numeric_series(plot, x); plot[y] = numeric_series(plot, y)
    logs.append(log_entry("input", "输入数据已识别", f"使用 {x} 作为横坐标、{y} 作为纵坐标" + (f"，按 {group} 分组。" if group else "。")))
    sns.set_theme(style="white", font_scale=float(params["font_scale"])); fig, ax = plt.subplots(figsize=(float(params["figure_width"]), float(params["figure_height"])))
    group_count = int(plot[group].nunique()) if group else 1
    palette = sns.color_palette(["#075fe4", "#00a77c", "#f07822", "#8d5bd7", "#e84c4c"], n_colors=group_count) if params["palette"] == "bioclaw" else params["palette"]
    sns.scatterplot(data=plot, x=x, y=y, hue=group, palette=palette if group else None, s=float(params["point_size"]), alpha=.86, edgecolor="white", linewidth=.75, ax=ax)
    if params["trendline"]: sns.regplot(data=plot, x=x, y=y, scatter=False, color="#26384f", line_kws={"linewidth": 1.6, "alpha": .82}, ax=ax)
    if params["show_labels"] and label:
        if len(plot)>50: warnings.append("Only the first 50 point labels are displayed")
        for _, row in plot.head(50).iterrows(): ax.annotate(str(row[label]),(row[x],row[y]),xytext=(3,3),textcoords="offset points",fontsize=7)
    correlation=plot[[x,y]].corr().iloc[0,1];ax.text(.02,.97,f"Pearson r = {correlation:.2f}",transform=ax.transAxes,va="top",fontsize=10,color="#536176",bbox={"boxstyle":"round,pad=.35","facecolor":"white","edgecolor":"#dce4ee"})
    if group and not params["show_legend"] and ax.get_legend(): ax.get_legend().remove()
    ax.set_xlabel(params["x_label"] or x,fontweight="semibold");ax.set_ylabel(params["y_label"] or y,fontweight="semibold")
    ax.set_title(params["title"] or f"{y} vs {x}",loc="left",fontsize=14,fontweight="bold",pad=14);ax.grid(bool(params["show_grid"]),color="#e9eef5",linewidth=.8);sns.despine(ax=ax); fig.tight_layout()
    images=[]
    for ext, media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:
        path=output_dir/f"scatter.{ext}"; fig.savefig(path, dpi=int(params["dpi"]) if ext=="png" else None, bbox_inches="tight"); images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig); data_path=output_dir/"plot_data.csv"; plot.to_csv(data_path,index=False)
    params_path_out=output_dir/"params.json"; write_json(params_path_out,{k:v for k,v in params.items() if k!="input_path"})
    logs += [log_entry("rendering","图形已生成",f"绘制 {len(plot)} 个观测并输出三种图形格式。"), log_entry("completion","运行成功完成","绘图数据、参数和日志已写入结果目录。")]
    duration=int((perf_counter()-started)*1000); artifacts=images+[artifact(data_path,"table","绘图数据","text/csv"),artifact(params_path_out,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="散点图",input_summary={"name":input_path.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"scatter.png"},{"id":"data","label":"数据","kind":"table","artifact":data_path.name,"table":dataframe_preview(plot)}],summary=f"散点图展示 {x} 与 {y} 的 {len(plot)} 个观测，Pearson r={correlation:.2f}"+(f"，颜色表示 {group}。" if group else "。"),facts=[{"label":"横坐标","value":x},{"label":"纵坐标","value":y},{"label":"观测数","value":str(len(plot))},{"label":"Pearson r","value":f"{correlation:.2f}"}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--params",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); args=parser.parse_args()
    try: result=run(args.params.resolve(strict=True),args.output_dir.resolve()); print(json.dumps({"status":result["status"],"artifacts":len(result["artifacts"])})); return 0
    except Exception as error: print(json.dumps({"status":"failed","error":str(error)},ensure_ascii=False),file=sys.stderr); return 1
if __name__ == "__main__": raise SystemExit(main())
