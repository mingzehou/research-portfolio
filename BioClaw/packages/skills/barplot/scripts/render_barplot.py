#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,numeric_series,resolve_column,resolve_palette,write_json

SKILL_ID,VERSION="bioclaw.barplot","1.0.0"
DEFAULTS={"category_column":"auto","value_column":"auto","group_column":"auto","error_bar":"se","orientation":"vertical","palette":"bioclaw","title":None,"x_label":None,"y_label":None,"figure_width":9,"figure_height":6.5,"font_scale":1.0,"dpi":300,"show_values":False,"show_grid":True,"show_legend":True,"header_row":"auto","sheet_name":0}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[]
    logs=[log_entry("initialization","运行已开始",f"已载入柱状图与误差线 Skill v{VERSION}。")];frame,profile=load_table(source,params,warnings)
    category=resolve_column(frame,params["category_column"],{"category","condition","treatment","class","类别","处理","条件"});value=resolve_column(frame,params["value_column"],{"value","measurement","mean","abundance","expression","数值","均值","丰度"})
    group=resolve_column(frame,params["group_column"],{"group","genotype","series","组别","分组","基因型"},required=False);data=frame[[category,value]+([group] if group else [])].copy();data[value]=numeric_series(data,value,allow_missing=True);data=data.dropna(subset=[value])
    keys=[category]+([group] if group else []);summary=data.groupby(keys,dropna=False)[value].agg(["mean","std","count"]).reset_index();kind=params["error_bar"]
    summary["error"]=0.0 if kind=="none" else summary["std"].fillna(0) if kind=="sd" else summary["std"].fillna(0)/np.sqrt(summary["count"].clip(lower=1));summary["error"]=summary["error"]*(1.96 if kind=="ci95" else 1)
    categories=list(summary[category].astype(str).unique());groups=list(summary[group].astype(str).unique()) if group else [None];colors=resolve_palette(params["palette"],len(groups));sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])))
    x=np.arange(len(categories));width=.8/max(1,len(groups))
    horizontal=params["orientation"]=="horizontal"
    for i,g in enumerate(groups):
        part=summary[summary[group].astype(str)==g] if group else summary;part=part.set_index(part[category].astype(str)).reindex(categories);pos=x-.4+width/2+i*width
        bars=ax.barh(pos,part["mean"],width,xerr=part["error"],capsize=4,label=g,color=colors[i],edgecolor="white",linewidth=.8) if horizontal else ax.bar(pos,part["mean"],width,yerr=part["error"],capsize=4,label=g,color=colors[i],edgecolor="white",linewidth=.8)
        if params["show_values"]:
            for bar,val in zip(bars,part["mean"]):
                if horizontal:ax.text(bar.get_width(),bar.get_y()+bar.get_height()/2,f" {val:.2g}",ha="left",va="center",fontsize=8)
                else:ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{val:.2g}",ha="center",va="bottom",fontsize=8)
    if horizontal:
        ax.set_yticks(x,categories);ax.set_xlabel(params["x_label"] or f"Mean {value}",fontweight="semibold");ax.set_ylabel(params["y_label"] or category,fontweight="semibold")
    else:
        ax.set_xticks(x,categories);ax.set_xlabel(params["x_label"] or category,fontweight="semibold");ax.set_ylabel(params["y_label"] or f"Mean {value}",fontweight="semibold")
    ax.set_title(params["title"] or "Group comparison",loc="left",fontsize=14,fontweight="bold",pad=14);ax.grid(bool(params["show_grid"]),axis="x" if horizontal else "y",color="#e9eef5",linewidth=.8);sns.despine(ax=ax)
    if group and not params["show_legend"] and ax.get_legend():ax.get_legend().remove()
    fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:path=output_dir/f"barplot.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"summary.csv";summary.to_csv(data_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("analysis","分组汇总完成",f"生成 {len(summary)} 个柱，误差类型为 {kind}。"),log_entry("completion","运行成功完成","图形、汇总表和参数已保存。")]
    artifacts=images+[artifact(data_path,"table","分组汇总","text/csv"),artifact(effective,"parameters","有效参数","application/json")];duration=int((perf_counter()-started)*1000)
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="柱状图与误差线",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"barplot.png"},{"id":"data","label":"汇总","kind":"table","artifact":data_path.name,"table":dataframe_preview(summary)}],summary=f"按 {category}"+(f" 和 {group}" if group else "")+f" 汇总了 {len(data)} 条观测并绘制 {kind} 误差线。",facts=[{"label":"观测数","value":str(len(data))},{"label":"柱数","value":str(len(summary))},{"label":"误差类型","value":kind}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
