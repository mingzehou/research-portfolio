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
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_axes,finish_result,load_table,log_entry,numeric_series,resolve_column,resolve_palette,save_figure,setup_theme,write_json

SKILL_ID,VERSION="bioclaw.lineplot","1.0.0"
DEFAULTS={"x_col":"auto","y_col":"auto","group_col":"auto","error_band":"se","palette":"bioclaw","title":None,"x_label":None,"y_label":None,"width":9,"height":5.5,"font_scale":1.0,"dpi":300,"show_points":True,"show_legend":True,"show_grid":True}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True)
    source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入趋势图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);x=resolve_column(frame,params["x_col"],{"time","day","date","hour","week","stage","dose","condition","时间","天数","阶段"})
    y=resolve_column(frame,params["y_col"],{"value","measurement","height","heightcm","expression","abundance","response","数值","测量值"})
    group=resolve_column(frame,params["group_col"],{"group","treatment","condition","genotype","series","组别","处理"},required=False)
    data=pd.DataFrame({"x":frame[x],"value":numeric_series(frame,y),"group":frame[group].astype(str) if group else "All"}).dropna(subset=["x","value"])
    if data.empty: raise ValueError("No valid x/value rows were found")
    numeric_x=pd.to_numeric(data.x,errors="coerce");x_numeric=bool(numeric_x.notna().all());data["x_plot"]=numeric_x if x_numeric else pd.Categorical(data.x,categories=pd.unique(data.x),ordered=True).codes
    summary=data.groupby(["group","x","x_plot"],observed=True,sort=False).value.agg(["mean","std","count"]).reset_index().sort_values(["group","x_plot"]);summary["std"]=summary["std"].fillna(0);summary["se"]=summary["std"]/np.sqrt(summary["count"].clip(lower=1));summary["ci95"]=1.96*summary["se"]
    setup_theme(params["font_scale"]);fig,ax=plt.subplots(figsize=(float(params["width"]),float(params["height"])));groups=list(summary.group.unique());colors=resolve_palette(params["palette"],len(groups));band=params["error_band"]
    for color,name in zip(colors,groups):
        part=summary[summary.group==name];xs=part.x_plot.to_numpy(float);ys=part["mean"].to_numpy(float);ax.plot(xs,ys,color=color,lw=2.2,marker="o" if params["show_points"] else None,ms=5,label=name)
        if band!="none": err=part[band].to_numpy(float);ax.fill_between(xs,ys-err,ys+err,color=color,alpha=.16,linewidth=0)
    if not x_numeric:
        positions=summary.drop_duplicates("x_plot").sort_values("x_plot");ax.set_xticks(positions.x_plot,positions.x.astype(str),rotation=30,ha="right")
    finish_axes(ax,title=params["title"] or "Trend over ordered conditions",x_label=params["x_label"] or x,y_label=params["y_label"] or y,show_grid=params["show_grid"])
    if len(groups)>1 and params["show_legend"]: ax.legend(frameon=False,title=group or "Group",bbox_to_anchor=(1.02,1),loc="upper left")
    elif ax.get_legend(): ax.get_legend().remove()
    fig.tight_layout();images=save_figure(fig,output_dir,"lineplot",params["dpi"]);table=output_dir/"trend_summary.csv";summary.drop(columns="x_plot").to_csv(table,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"})
    logs += [log_entry("aggregation","重复观测已汇总",f"{len(data)} 条观测汇总为 {len(summary)} 个时间-分组点；误差类型为 {band}。"),log_entry("completion","运行成功完成","趋势图、汇总表与参数均已保存。")]
    artifacts=images+[artifact(table,"table","趋势汇总","text/csv"),artifact(effective,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="趋势图与时间序列",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"lineplot.png"},{"id":"data","label":"数据","kind":"table","artifact":table.name,"table":dataframe_preview(summary.drop(columns="x_plot"))}],summary=f"从 {len(data)} 条观测生成 {len(groups)} 条趋势线，误差带为 {band}。",facts=[{"label":"顺序列","value":x},{"label":"数值列","value":y},{"label":"分组数","value":str(len(groups))},{"label":"误差带","value":band}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000),extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())

