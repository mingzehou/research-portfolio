#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,numeric_series,resolve_column,resolve_palette,write_json

SKILL_ID,VERSION="bioclaw.distribution","1.0.0"
DEFAULTS={"value_column":"auto","group_column":"auto","plot_type":"both","bins":20,"palette":"bioclaw","title":None,"x_label":None,"y_label":None,"figure_width":9,"figure_height":6.5,"font_scale":1.0,"dpi":300,"show_grid":True,"show_legend":True,"show_labels":True,"header_row":"auto","sheet_name":0}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[]
    logs=[log_entry("initialization","运行已开始",f"已载入直方图与密度图 Skill v{VERSION}。")];frame,profile=load_table(source,params,warnings);value=resolve_column(frame,params["value_column"],{"value","measurement","score","expression","abundance","数值","表达量","丰度"});group=resolve_column(frame,params["group_column"],{"group","condition","treatment","class","分组","组别","处理"},required=False)
    data=frame[[value]+([group] if group else [])].copy();data[value]=numeric_series(data,value,allow_missing=True);missing=int(data[value].isna().sum());data=data.dropna(subset=[value]);
    if missing:warnings.append(f"Ignored {missing} missing value(s)")
    if len(data)<3:raise ValueError("At least three numeric observations are required")
    groups=int(data[group].nunique()) if group else 1;palette=resolve_palette(params["palette"],groups);sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])))
    hist=params["plot_type"] in {"histogram","both"};kde=params["plot_type"] in {"density","both"};sns.histplot(data=data,x=value,hue=group,bins=int(params["bins"]),kde=kde,stat="density" if kde else "count",common_norm=False,element="step",alpha=.34 if kde else .65,palette=palette if group else None,ax=ax) if hist else sns.kdeplot(data=data,x=value,hue=group,fill=True,common_norm=False,alpha=.28,palette=palette if group else None,ax=ax)
    ax.set_xlabel(params["x_label"] or value,fontweight="semibold");ax.set_ylabel(params["y_label"] or ("Density" if kde else "Count"),fontweight="semibold");ax.set_title(params["title"] or "Value distribution",loc="left",fontsize=14,fontweight="bold",pad=14);ax.tick_params(labelbottom=bool(params["show_labels"]),labelleft=bool(params["show_labels"]));ax.grid(bool(params["show_grid"]),axis="y",color="#e9eef5",linewidth=.8);sns.despine(ax=ax)
    legend=ax.get_legend();
    if legend and not params["show_legend"]:legend.remove()
    fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:path=output_dir/f"distribution.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"plot_data.csv";data.to_csv(data_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("analysis","分布数据已整理",f"保留 {len(data)} 个有效观测、{groups} 个分组。"),log_entry("completion","运行成功完成","图形、绘图数据和参数已保存。")]
    artifacts=images+[artifact(data_path,"table","绘图数据","text/csv"),artifact(effective,"parameters","有效参数","application/json")];duration=int((perf_counter()-started)*1000)
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="直方图与密度图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"distribution.png"},{"id":"data","label":"数据","kind":"table","artifact":data_path.name,"table":dataframe_preview(data)}],summary=f"绘制了 {len(data)} 个有效观测的 {params['plot_type']} 分布图，共 {groups} 个分组。",facts=[{"label":"有效观测","value":str(len(data))},{"label":"分组数","value":str(groups)},{"label":"图形类型","value":params["plot_type"]}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
