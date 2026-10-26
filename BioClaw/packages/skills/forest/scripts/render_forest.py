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

SKILL_ID,VERSION="bioclaw.forest","1.0.0"
DEFAULTS={"label_col":"auto","estimate_col":"auto","lower_col":"auto","upper_col":"auto","group_col":"auto","pvalue_col":"auto","null_value":0,"log_scale":False,"sort_by":"input","palette":"bioclaw","title":None,"x_label":None,"width":9,"height":7,"font_scale":.95,"dpi":300,"show_grid":True}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入森林图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);label=resolve_column(frame,params["label_col"],{"trait","feature","variable","term","label","gene","study","性状","条目"});est=resolve_column(frame,params["estimate_col"],{"estimate","effect","or","rr","hr","beta","coef","效应值","估计值"});lower=resolve_column(frame,params["lower_col"],{"lower","lcl","ci_low","cilower","lower95","下限"});upper=resolve_column(frame,params["upper_col"],{"upper","ucl","ci_high","ciupper","upper95","上限"});group=resolve_column(frame,params["group_col"],{"group","category","class","组别","类别"},required=False);pvalue=resolve_column(frame,params["pvalue_col"],{"pvalue","pval","p","p值"},required=False)
    data=pd.DataFrame({"label":frame[label].astype(str),"estimate":numeric_series(frame,est),"lower":numeric_series(frame,lower),"upper":numeric_series(frame,upper),"group":frame[group].astype(str) if group else "All"});
    if pvalue:data["pvalue"]=numeric_series(frame,pvalue)
    data=data.dropna(subset=["estimate","lower","upper"])
    invalid=(data.lower>data.estimate)|(data.estimate>data.upper)
    if invalid.any():raise ValueError(f"{int(invalid.sum())} row(s) do not satisfy lower <= estimate <= upper")
    if params["log_scale"] and (data[["lower","estimate","upper"]]<=0).any().any():raise ValueError("Log-scale forest plots require positive estimates and intervals")
    if params["sort_by"]=="estimate":data=data.sort_values("estimate")
    data=data.reset_index(drop=True);y=np.arange(len(data));groups=list(data.group.unique());colors=dict(zip(groups,resolve_palette(params["palette"],len(groups))))
    setup_theme(params["font_scale"]);fig,ax=plt.subplots(figsize=(float(params["width"]),max(float(params["height"]),len(data)*.42+2)))
    for i,row in data.iterrows():ax.errorbar(row.estimate,y[i],xerr=[[row.estimate-row.lower],[row.upper-row.estimate]],fmt="o",color=colors[row.group],ecolor=colors[row.group],elinewidth=2,capsize=3,markersize=6)
    ax.axvline(float(params["null_value"]),color="#8794a7",ls="--",lw=1.2);ax.set_yticks(y,data.label);ax.invert_yaxis();
    if params["log_scale"]:ax.set_xscale("log")
    finish_axes(ax,title=params["title"] or "Effect estimates with confidence intervals",x_label=params["x_label"] or "Estimate (95% CI)",y_label="",show_grid=params["show_grid"]);ax.grid(False,axis="y")
    if len(groups)>1:
        from matplotlib.lines import Line2D
        ax.legend([Line2D([0],[0],marker="o",color=c,lw=0) for c in colors.values()],groups,frameon=False,title=group or "Group",bbox_to_anchor=(1.02,1),loc="upper left")
    for i,row in data.iterrows():
        if "pvalue" in data.columns and pd.notna(row.pvalue):ax.text(ax.get_xlim()[1],y[i],f"  P={row.pvalue:.3g}",va="center",fontsize=8,color="#526074")
    fig.tight_layout();images=save_figure(fig,output_dir,"forest",params["dpi"]);table=output_dir/"forest_data.csv";data.to_csv(table,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("validation","区间校验通过",f"{len(data)} 个条目的效应值均位于其区间内。"),log_entry("completion","运行成功完成","森林图、标准化结果与日志均已保存。")]
    artifacts=images+[artifact(table,"table","标准化效应结果","text/csv"),artifact(effective,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="森林图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"forest.png"},{"id":"data","label":"数据","kind":"table","artifact":table.name,"table":dataframe_preview(data)}],summary=f"绘制了 {len(data)} 个效应估计及置信区间，参考线为 {params['null_value']}。",facts=[{"label":"条目数","value":str(len(data))},{"label":"分组数","value":str(len(groups))},{"label":"参考线","value":str(params["null_value"])}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000),extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())

