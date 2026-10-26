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
from matplotlib.colors import LinearSegmentedColormap
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,write_json

SKILL_ID,VERSION="bioclaw.correlation","1.0.0"
DEFAULTS={"method":"pearson","cluster":True,"annotate":True,"palette":"blue-white-red","title":None,"figure_width":9,"figure_height":8,"font_scale":1.0,"dpi":300,"show_labels":True,"header_row":"auto","sheet_name":0}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True)
    source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入相关性热图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);numeric=frame.apply(pd.to_numeric,errors="coerce");numeric=numeric.loc[:,numeric.notna().sum()>=3]
    if numeric.shape[1]<2:raise ValueError("At least two numeric columns with three observations are required")
    corr=numeric.corr(method=params["method"],min_periods=3);dropped=[str(c) for c in corr.columns[corr.isna().all()]];corr=corr.drop(index=dropped,columns=dropped)
    if corr.shape[0]<2:raise ValueError("Not enough variable pairs to calculate a correlation matrix")
    if dropped:warnings.append(f"Ignored {len(dropped)} constant or insufficient variable(s)")
    logs.append(log_entry("analysis","相关矩阵计算完成",f"使用 {params['method']} 方法计算 {corr.shape[0]} 个变量之间的相关性。"))
    cmap=LinearSegmentedColormap.from_list("bioclaw",["#0753c7","#ffffff","#e84c4c"]) if params["palette"]=="blue-white-red" else params["palette"]
    sns.set_theme(style="white",font_scale=float(params["font_scale"]));common={"cmap":cmap,"vmin":-1,"vmax":1,"center":0,"annot":bool(params["annotate"]),"fmt":".2f","linewidths":.5,"linecolor":"#f1f4f8","xticklabels":bool(params["show_labels"]),"yticklabels":bool(params["show_labels"])}
    if params["cluster"]: grid=sns.clustermap(corr,figsize=(float(params["figure_width"]),float(params["figure_height"])),**common);fig=grid.fig;ax=grid.ax_heatmap
    else: fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])));sns.heatmap(corr,square=True,ax=ax,**common)
    ax.set_title(params["title"] or f"{params['method'].title()} correlation",loc="left",fontsize=14,fontweight="bold",pad=14);ax.tick_params(axis="x",rotation=40);fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:
        path=output_dir/f"correlation.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"correlation_matrix.csv";corr.to_csv(data_path);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"})
    logs += [log_entry("rendering","相关性热图已生成","图形与完整相关矩阵均已保存。"),log_entry("completion","运行成功完成","结果已写入本地任务目录。")]
    artifacts=images+[artifact(data_path,"table","相关矩阵","text/csv"),artifact(effective,"parameters","有效参数","application/json")];duration=int((perf_counter()-started)*1000)
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="相关性热图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"correlation.png"},{"id":"data","label":"矩阵","kind":"table","artifact":data_path.name,"table":dataframe_preview(corr.reset_index(names="variable"))}],summary=f"使用 {params['method']} 方法计算了 {corr.shape[0]} 个变量的相关矩阵。",facts=[{"label":"变量数","value":str(corr.shape[0])},{"label":"方法","value":params["method"]},{"label":"聚类","value":"是" if params["cluster"] else "否"}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
