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
from scipy.stats import beta,chi2
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,numeric_series,resolve_column,write_json

SKILL_ID,VERSION="bioclaw.qqplot","1.0.0"
DEFAULTS={"pvalue_column":"auto","confidence_band":True,"point_color":"bioclaw-blue","title":None,"figure_width":7,"figure_height":7,"font_scale":1.0,"dpi":300,"point_size":22,"show_grid":True,"show_labels":True,"header_row":"auto","sheet_name":0}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入 QQ 图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);pv=resolve_column(frame,params["pvalue_column"],{"p","pvalue","pval","p_value","p值"});values=numeric_series(frame,pv,allow_missing=True);valid=values[(values>0)&(values<=1)].sort_values().to_numpy();ignored=len(values)-len(valid)
    if ignored:warnings.append(f"Ignored {ignored} missing or invalid P value(s)")
    if len(valid)<10:raise ValueError("At least ten valid P values are required")
    n=len(valid);expected=(np.arange(1,n+1)-.5)/n;table=pd.DataFrame({"rank":np.arange(1,n+1),"expected_p":expected,"observed_p":valid,"expected_minus_log10":-np.log10(expected),"observed_minus_log10":-np.log10(valid)})
    observed_chi=chi2.isf(valid,1);lambda_gc=float(np.median(observed_chi)/chi2.ppf(.5,1));colors={"bioclaw-blue":"#075fe4","teal":"#00a77c","purple":"#8d5bd7","black":"#26384f"};sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])))
    if params["confidence_band"]:
        ranks=np.arange(1,n+1);low=beta.ppf(.025,ranks,n-ranks+1);high=beta.ppf(.975,ranks,n-ranks+1);ax.fill_between(-np.log10(expected),-np.log10(high),-np.log10(low),color="#dbe9fb",alpha=.8,label="95% confidence")
    ax.scatter(table.expected_minus_log10,table.observed_minus_log10,s=float(params["point_size"]),color=colors[params["point_color"]],alpha=.78,edgecolor="white",linewidth=.4);reference_limit=float(table.expected_minus_log10.max())*1.03;ax.plot([0,reference_limit],[0,reference_limit],ls="--",lw=1.1,color="#7f8da1");ax.set_xlim(-.03,reference_limit)
    if params["show_labels"]:ax.text(.04,.94,f"λGC = {lambda_gc:.3f}",transform=ax.transAxes,fontsize=10,bbox={"boxstyle":"round,pad=.35","facecolor":"white","edgecolor":"#dce4ee"})
    ax.set_xlabel("Expected -log10(P)",fontweight="semibold");ax.set_ylabel("Observed -log10(P)",fontweight="semibold");ax.set_title(params["title"] or "P-value Q-Q plot",loc="left",fontsize=14,fontweight="bold",pad=14);ax.grid(bool(params["show_grid"]),color="#e9eef5",linewidth=.8);sns.despine(ax=ax);fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:path=output_dir/f"qqplot.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"qq_data.csv";table.to_csv(data_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("analysis","期望与观测分位数已计算",f"使用 {n} 个有效 P 值；lambda GC={lambda_gc:.3f}。"),log_entry("completion","运行成功完成","QQ 图、排序数据和参数已保存。")]
    artifacts=images+[artifact(data_path,"table","QQ 数据","text/csv"),artifact(effective,"parameters","有效参数","application/json")];duration=int((perf_counter()-started)*1000)
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="QQ 图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"qqplot.png"},{"id":"data","label":"数据","kind":"table","artifact":data_path.name,"table":dataframe_preview(table)}],summary=f"使用 {n} 个有效 P 值绘制 QQ 图，lambda GC={lambda_gc:.3f}。",facts=[{"label":"有效 P 值","value":str(n)},{"label":"Lambda GC","value":f"{lambda_gc:.3f}"},{"label":"最小 P 值","value":f"{valid.min():.3g}"}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
