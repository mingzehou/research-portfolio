#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_axes,finish_result,load_table,log_entry,numeric_series,resolve_column,resolve_palette,save_figure,setup_theme,write_json

SKILL_ID,VERSION="bioclaw.abundance","1.0.0"
DEFAULTS={"sample_col":"auto","category_col":"auto","value_col":"auto","normalize":True,"top_n":10,"palette":"husl","title":None,"x_label":None,"y_label":None,"width":10,"height":6,"font_scale":.95,"dpi":300,"show_legend":True,"show_grid":False}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入组成丰度 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);sample=resolve_column(frame,params["sample_col"],{"sample","sampleid","id","样本","样本名"});category=resolve_column(frame,params["category_col"],{"taxon","taxa","species","genus","category","feature","class","类别","物种"},required=False);value=resolve_column(frame,params["value_col"],{"abundance","relativeabundance","value","count","reads","丰度","相对丰度"},required=False)
    if category and value: data=pd.DataFrame({"sample":frame[sample].astype(str),"category":frame[category].astype(str),"value":numeric_series(frame,value)})
    else:
        numeric=[c for c in frame.columns if c!=sample and pd.to_numeric(frame[c],errors="coerce").notna().any()]
        if len(numeric)<2: raise ValueError("Expected category/value columns or at least two numeric category columns")
        data=frame[[sample]+numeric].melt(id_vars=sample,var_name="category",value_name="value").rename(columns={sample:"sample"});data["value"]=pd.to_numeric(data.value,errors="coerce")
    data=data.dropna(subset=["value"]);data=data.groupby(["sample","category"],sort=False,as_index=False).value.sum()
    if (data.value<0).any(): raise ValueError("Abundance values must be non-negative")
    totals=data.groupby("sample").value.transform("sum");
    if (totals<=0).any(): raise ValueError("Every sample must have a positive total abundance")
    if params["normalize"]: data["value"]=data.value/totals
    top=list(data.groupby("category").value.sum().nlargest(int(params["top_n"])).index);data.loc[~data.category.isin(top),"category"]="Other";data=data.groupby(["sample","category"],sort=False,as_index=False).value.sum();pivot=data.pivot(index="sample",columns="category",values="value").fillna(0);order=[c for c in top if c in pivot.columns]+(["Other"] if "Other" in pivot.columns else []);pivot=pivot[order]
    setup_theme(params["font_scale"]);fig,ax=plt.subplots(figsize=(float(params["width"]),float(params["height"])));colors=resolve_palette(params["palette"],len(order));pivot.plot(kind="bar",stacked=True,color=colors,width=.78,ax=ax,edgecolor="white",linewidth=.25)
    finish_axes(ax,title=params["title"] or "Composition across samples",x_label=params["x_label"] or "Sample",y_label=params["y_label"] or ("Relative abundance" if params["normalize"] else "Abundance"),show_grid=params["show_grid"]);ax.tick_params(axis="x",rotation=35); 
    if params["normalize"]: ax.set_ylim(0,1);ax.yaxis.set_major_formatter(lambda v,p:f"{v:.0%}")
    if params["show_legend"]:ax.legend(frameon=False,title="Category",bbox_to_anchor=(1.02,1),loc="upper left")
    elif ax.get_legend():ax.get_legend().remove()
    fig.tight_layout();images=save_figure(fig,output_dir,"abundance",params["dpi"]);table=output_dir/"composition.csv";data.to_csv(table,index=False);category_table=output_dir/"category_summary.csv";data.groupby("category",as_index=False).value.sum().sort_values("value",ascending=False).to_csv(category_table,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"})
    logs += [log_entry("normalization","组成表已整理",f"共 {pivot.shape[0]} 个样本、{pivot.shape[1]} 个展示类别；归一化={params['normalize']}。"),log_entry("completion","运行成功完成","丰度图和整理表均已保存。")]
    artifacts=images+[artifact(table,"table","整理后的组成表","text/csv"),artifact(category_table,"table","类别汇总","text/csv"),artifact(effective,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="组成丰度堆叠图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"abundance.png"},{"id":"data","label":"数据","kind":"table","artifact":table.name,"table":dataframe_preview(data)}],summary=f"绘制了 {pivot.shape[0]} 个样本和 {pivot.shape[1]} 个类别的{'相对' if params['normalize'] else '绝对'}丰度组成。",facts=[{"label":"样本数","value":str(pivot.shape[0])},{"label":"展示类别","value":str(pivot.shape[1])},{"label":"归一化","value":str(params["normalize"])}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000),extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())

