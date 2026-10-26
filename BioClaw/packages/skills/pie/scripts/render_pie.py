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

SKILL_ID,VERSION="bioclaw.pie","1.0.0"
DEFAULTS={"category_column":"auto","value_column":"auto","plot_type":"donut","palette":"bioclaw","title":None,"figure_width":8,"figure_height":7,"font_scale":1.0,"dpi":300,"show_percent":True,"show_labels":False,"show_legend":True,"minimum_percent":2,"header_row":"auto","sheet_name":0}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入饼图与环形图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);category=resolve_column(frame,params["category_column"],{"category","class","type","name","group","类别","类型","名称"});value=resolve_column(frame,params["value_column"],{"value","count","abundance","percent","number","数值","数量","丰度","比例"});data=pd.DataFrame({"category":frame[category].astype(str),"value":numeric_series(frame,value,allow_missing=True)}).dropna();data=data.groupby("category",as_index=False).value.sum()
    if (data.value<0).any() or data.value.sum()<=0:raise ValueError("Pie chart values must be non-negative and sum to a positive number")
    total=float(data.value.sum());data["percent"]=data.value/total*100;cut=float(params["minimum_percent"]);small=data.percent<cut
    if small.any() and (~small).any():other=float(data.loc[small,"value"].sum());data=pd.concat([data.loc[~small],[pd.DataFrame({"category":["Other"],"value":[other],"percent":[other/total*100]})]],ignore_index=True);warnings.append(f"Merged {int(small.sum())} category(s) below {cut:g}% into Other")
    if len(data)>12:warnings.append("More than 12 categories may be easier to compare with a bar chart")
    sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])));colors=resolve_palette(params["palette"],len(data));labels=data.category if params["show_labels"] else None;autopct=(lambda p:f"{p:.1f}%" if p>=cut else "") if params["show_percent"] else None;pie_result=ax.pie(data.value,labels=labels,autopct=autopct,startangle=90,counterclock=False,colors=colors,pctdistance=.78 if params["plot_type"]=="donut" else .68,wedgeprops={"width":.46 if params["plot_type"]=="donut" else 1,"edgecolor":"white","linewidth":1.2});wedges=pie_result[0]
    if params["show_legend"]:ax.legend(wedges,[f"{row.category} ({row.percent:.1f}%)" for row in data.itertuples()],loc="center left",bbox_to_anchor=(1.02,.5),frameon=False)
    ax.set_title(params["title"] or "Composition",loc="left",fontsize=14,fontweight="bold",pad=14);ax.axis("equal");fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:path=output_dir/f"pie.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"composition.csv";data.to_csv(data_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("analysis","分类组成已汇总",f"共 {len(data)} 个显示类别，总值 {total:g}。"),log_entry("completion","运行成功完成","比例图、组成表和参数已保存。")]
    artifacts=images+[artifact(data_path,"table","组成比例","text/csv"),artifact(effective,"parameters","有效参数","application/json")];duration=int((perf_counter()-started)*1000)
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="饼图与环形图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"pie.png"},{"id":"data","label":"组成","kind":"table","artifact":data_path.name,"table":dataframe_preview(data)}],summary=f"汇总并展示了 {len(data)} 个类别的组成比例，总值为 {total:g}。",facts=[{"label":"类别数","value":str(len(data))},{"label":"总值","value":f"{total:g}"},{"label":"图形类型","value":params["plot_type"]}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
