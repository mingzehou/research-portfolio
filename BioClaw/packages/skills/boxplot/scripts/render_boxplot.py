#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,numeric_series,resolve_column,write_json

SKILL_ID,VERSION="bioclaw.boxplot","1.1.0"
DEFAULTS={"group_column":"auto","value_column":"auto","plot_type":"box","show_points":True,"palette":"bioclaw","title":None,"x_label":None,"y_label":None,"figure_width":8,"figure_height":6.5,"font_scale":1.0,"dpi":300,"show_grid":True,"show_legend":True,"show_labels":True,"header_row":"auto","sheet_name":0}

def normalize(frame:pd.DataFrame,params:dict,warnings:list[str])->tuple[pd.DataFrame,str]:
    group=resolve_column(frame,params["group_column"],{"group","class","category","treatment","condition","分组","组别","处理","条件"},required=False)
    value=resolve_column(frame,params["value_column"],{"value","measurement","expression","abundance","intensity","数值","表达量","丰度"},required=False)
    if group and value:
        data=frame[[group,value]].copy(); data.columns=["group","value"]; data["value"]=numeric_series(data,"value",allow_missing=True); layout="long"
    else:
        numeric=[]
        for column in frame.columns:
            converted=pd.to_numeric(frame[column],errors="coerce")
            if converted.notna().sum()>=2: numeric.append(column)
        if len(numeric)<2: raise ValueError("Could not identify group/value columns or at least two numeric group columns")
        data=frame[numeric].apply(pd.to_numeric,errors="coerce").melt(var_name="group",value_name="value"); layout="wide-to-long"
    missing=int(data["value"].isna().sum()); data=data.dropna(subset=["value"])
    if missing: warnings.append(f"Ignored {missing} missing value(s) while plotting")
    if data["group"].nunique()<1 or len(data)<2: raise ValueError("Not enough valid grouped values to draw a distribution plot")
    return data,layout

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter(); params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True,exist_ok=True)
    source=Path(params["input_path"]).resolve(strict=True); warnings=[]; logs=[log_entry("initialization","运行已开始",f"已载入箱线图与小提琴图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings); data,layout=normalize(frame,params,warnings); groups=int(data["group"].nunique())
    logs.append(log_entry("input","分组数据已整理",f"识别为 {layout} 布局，共 {len(data)} 个有效值、{groups} 个分组。"))
    sns.set_theme(style="white",font_scale=float(params["font_scale"])); fig,ax=plt.subplots(figsize=(max(float(params["figure_width"]),groups*1.05),float(params["figure_height"]))); palette=sns.color_palette(["#0b63e5","#08a77d","#f17b2c","#8258d8","#e64d55"],n_colors=groups) if params["palette"]=="bioclaw" else params["palette"]
    if params["plot_type"]=="violin": sns.violinplot(data=data,x="group",y="value",hue="group",palette=palette,legend=False,inner="box",cut=0,ax=ax)
    else: sns.boxplot(data=data,x="group",y="value",hue="group",palette=palette,legend=False,width=.62,ax=ax)
    if params["show_points"]: sns.stripplot(data=data,x="group",y="value",color="#26384f",alpha=.42,size=3.7,jitter=.18,ax=ax)
    ax.set_xlabel(params["x_label"] or ""); ax.set_ylabel(params["y_label"] or "Value",fontweight="semibold"); ax.set_title(params["title"] or "Group distribution",loc="left",fontsize=14,fontweight="bold",pad=14);ax.tick_params(axis="x",rotation=25 if groups>6 else 0,labelbottom=bool(params["show_labels"]));ax.grid(bool(params["show_grid"]),axis="y",color="#e9eef5",linewidth=.8);sns.despine(ax=ax); fig.tight_layout()
    stem="violin" if params["plot_type"]=="violin" else "boxplot"; images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:
        path=output_dir/f"{stem}.{ext}"; fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight"); images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig); data_path=output_dir/"plot_data.csv"; data.to_csv(data_path,index=False); effective=output_dir/"params.json"; write_json(effective,{k:v for k,v in params.items() if k!="input_path"})
    logs += [log_entry("rendering","分布图已生成",f"已绘制 {groups} 个分组，并保留整理后的长表数据。"),log_entry("completion","运行成功完成","图形、数据、参数和日志已写入结果目录。")]
    duration=int((perf_counter()-started)*1000); artifacts=images+[artifact(data_path,"table","绘图数据","text/csv"),artifact(effective,"parameters","有效参数","application/json")]
    label="小提琴图" if params["plot_type"]=="violin" else "箱线图"
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title=label,input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":f"{stem}.png"},{"id":"data","label":"数据","kind":"table","artifact":data_path.name,"table":dataframe_preview(data)}],summary=f"{label}汇总了 {groups} 个分组的 {len(data)} 个有效观测。",facts=[{"label":"分组数","value":str(groups)},{"label":"有效观测","value":str(len(data))},{"label":"输入布局","value":layout}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
