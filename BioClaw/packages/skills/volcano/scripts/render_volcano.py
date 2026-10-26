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
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,numeric_series,resolve_column,write_json

SKILL_ID,VERSION="bioclaw.volcano","1.1.0"
DEFAULTS={"fold_change_column":"auto","pvalue_column":"auto","label_column":"auto","fc_threshold":1.0,"pvalue_threshold":.05,"label_top":10,"palette":"blue-gray-red","title":None,"figure_width":9,"figure_height":7,"font_scale":1.0,"dpi":300,"show_grid":True,"show_legend":True,"show_thresholds":True,"show_labels":True,"header_row":"auto","sheet_name":0}

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True)
    source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入火山图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings)
    fc=resolve_column(frame,params["fold_change_column"],{"log2foldchange","log2fc","logfc","foldchange","lfc","倍数变化","差异倍数"})
    pv=resolve_column(frame,params["pvalue_column"],{"padj","adjustedpvalue","adjpvalue","fdr","qvalue","pvalue","pval","p值"})
    label=resolve_column(frame,params["label_column"],{"gene","geneid","symbol","feature","featureid","id","基因","基因id","特征"},required=False)
    data=pd.DataFrame({"feature":frame[label].astype(str) if label else [f"Feature_{i+1}" for i in range(len(frame))],"log2FC":numeric_series(frame,fc),"pvalue":numeric_series(frame,pv)})
    if ((data["pvalue"]<0)|(data["pvalue"]>1)).any():raise ValueError(f"Column '{pv}' must contain probabilities between 0 and 1")
    zeros=int((data["pvalue"]==0).sum());positive=data.loc[data["pvalue"]>0,"pvalue"]
    floor=float(positive.min()/10) if len(positive) else 1e-300
    if zeros:warnings.append(f"Replaced {zeros} zero P value(s) with {floor:.3g} for logarithmic plotting")
    data["plot_pvalue"]=data["pvalue"].clip(lower=max(floor,1e-300));data["minus_log10_p"]=-np.log10(data["plot_pvalue"])
    fc_cut=float(params["fc_threshold"]);p_cut=float(params["pvalue_threshold"])
    data["status"]="Not significant";data.loc[(data.log2FC>=fc_cut)&(data.pvalue<=p_cut),"status"]="Up";data.loc[(data.log2FC<=-fc_cut)&(data.pvalue<=p_cut),"status"]="Down"
    counts=data.status.value_counts();logs.append(log_entry("classification","阈值分类完成",f"使用 |log2FC| ≥ {fc_cut:g} 且 {pv} ≤ {p_cut:g}；上调 {counts.get('Up',0)}、下调 {counts.get('Down',0)}、其余 {counts.get('Not significant',0)}。"))
    colors={"blue-gray-red":{"Down":"#1267d6","Not significant":"#b8c0cc","Up":"#e34b42"},"green-gray-purple":{"Down":"#16a078","Not significant":"#b8c0cc","Up":"#8b55c6"}}[params["palette"]]
    sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])));sns.scatterplot(data=data,x="log2FC",y="minus_log10_p",hue="status",hue_order=["Down","Not significant","Up"],palette=colors,s=36,alpha=.78,linewidth=0,ax=ax)
    if params["show_thresholds"]: ax.axvline(-fc_cut,color="#8895a7",ls="--",lw=1);ax.axvline(fc_cut,color="#8895a7",ls="--",lw=1);ax.axhline(-np.log10(p_cut),color="#8895a7",ls="--",lw=1)
    if not params["show_legend"] and ax.get_legend(): ax.get_legend().remove()
    ax.set_xlabel("log2 fold change",fontweight="semibold");ax.set_ylabel(f"-log10({pv})",fontweight="semibold");ax.set_title(params["title"] or "Differential expression overview",loc="left",fontsize=14,fontweight="bold",pad=14);ax.grid(bool(params["show_grid"]),color="#edf1f6",linewidth=.7);sns.despine(ax=ax)
    significant=data[data.status!="Not significant"].nlargest(int(params["label_top"]),"minus_log10_p") if params["show_labels"] else data.head(0)
    for row in significant.itertuples():ax.annotate(row.feature,(row.log2FC,row.minus_log10_p),xytext=(3,3),textcoords="offset points",fontsize=7)
    fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:
        path=output_dir/f"volcano.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"classified_results.csv";data.drop(columns=["plot_pvalue"]).to_csv(data_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"})
    logs += [log_entry("rendering","火山图已生成",f"已标注最多 {params['label_top']} 个显著特征。"),log_entry("completion","运行成功完成","分类结果、阈值、图形和日志均已保存。")]
    duration=int((perf_counter()-started)*1000);artifacts=images+[artifact(data_path,"table","分类结果","text/csv"),artifact(effective,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="火山图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"volcano.png"},{"id":"data","label":"数据","kind":"table","artifact":data_path.name,"table":dataframe_preview(data.drop(columns=["plot_pvalue"]))}],summary=f"基于 {fc} 和 {pv} 对 {len(data)} 个特征分类：上调 {counts.get('Up',0)}，下调 {counts.get('Down',0)}。",facts=[{"label":"Fold change 列","value":fc},{"label":"显著性列","value":pv},{"label":"上调","value":str(counts.get('Up',0))},{"label":"下调","value":str(counts.get('Down',0))}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
