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

SKILL_ID,VERSION="bioclaw.enrichment","1.1.0"
DEFAULTS={"term_column":"auto","ratio_column":"auto","count_column":"auto","pvalue_column":"auto","top_n":15,"palette":"viridis","title":None,"x_label":None,"figure_width":10,"figure_height":8,"font_scale":1.0,"dpi":300,"show_grid":True,"show_legend":True,"show_labels":True,"header_row":"auto","sheet_name":0}

def ratio_values(series:pd.Series)->pd.Series:
    def parse(value):
        text=str(value).strip()
        if "/" in text:
            left,right=text.split("/",1);return float(left)/float(right)
        return float(text)
    return series.map(parse)

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入富集气泡图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);term=resolve_column(frame,params["term_column"],{"term","term_name","termname","description","pathway","name","go","通路","条目","描述"});ratio=resolve_column(frame,params["ratio_column"],{"generatio","gene_ratio","ratio","richfactor","rich_factor","富集比例"},required=False);count=resolve_column(frame,params["count_column"],{"count","genecount","gene_count","hits","overlap_count","overlapcount","基因数","数量"},required=False);pv=resolve_column(frame,params["pvalue_column"],{"padj","p.adjust","fdr","qvalue","pvalue","p值","校正p值"})
    if not ratio and not count:raise ValueError("A GeneRatio/rich factor or Count column is required")
    data=pd.DataFrame({"term":frame[term].astype(str),"pvalue":numeric_series(frame,pv)});data["ratio"]=ratio_values(frame[ratio]) if ratio else numeric_series(frame,count);data["count"]=numeric_series(frame,count) if count else data["ratio"]
    valid=(data.pvalue>0)&(data.pvalue<=1)&(data["ratio"]>=0)&(data["count"]>=0);ignored=int((~valid).sum());data=data.loc[valid].copy();
    if ignored:warnings.append(f"Ignored {ignored} invalid enrichment row(s)")
    data["minus_log10_p"]=-np.log10(data.pvalue.clip(lower=1e-300));data=data.sort_values(["pvalue","ratio"]).head(int(params["top_n"])).sort_values("ratio")
    if data.empty:raise ValueError("No valid enrichment rows remain after validation")
    cmap={"blue-red":"coolwarm"}.get(params["palette"],params["palette"]);sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])))
    sizes=50+260*(data["count"]-data["count"].min())/(max(data["count"].max()-data["count"].min(),1e-12));scatter=ax.scatter(data["ratio"],range(len(data)),s=sizes,c=data["minus_log10_p"],cmap=cmap,alpha=.88,edgecolor="white",linewidth=.7);ax.set_yticks(range(len(data)),data.term if params["show_labels"] else [""]*len(data));ax.set_xlabel(params["x_label"] or ("Gene ratio" if ratio else "Gene count"),fontweight="semibold");ax.set_ylabel("");ax.set_title(params["title"] or "Functional enrichment",loc="left",fontsize=14,fontweight="bold",pad=14);ax.grid(bool(params["show_grid"]),axis="x",color="#e9eef5",linewidth=.8);sns.despine(ax=ax)
    if params["show_legend"]:cbar=fig.colorbar(scatter,ax=ax,pad=.02);cbar.set_label(f"-log10({pv})")
    fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:path=output_dir/f"enrichment.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"plotted_terms.csv";data.to_csv(data_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("analysis","富集条目已筛选",f"按 {pv} 选择并绘制 {len(data)} 个条目。"),log_entry("completion","运行成功完成","图形、排序数据和参数已保存。")]
    artifacts=images+[artifact(data_path,"table","绘图条目","text/csv"),artifact(effective,"parameters","有效参数","application/json")];duration=int((perf_counter()-started)*1000)
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="富集气泡图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"enrichment.png"},{"id":"data","label":"条目","kind":"table","artifact":data_path.name,"table":dataframe_preview(data)}],summary=f"根据 {pv} 排序并绘制了 {len(data)} 个富集条目；气泡大小表示计数，颜色表示显著性。",facts=[{"label":"绘制条目","value":str(len(data))},{"label":"显著性列","value":pv},{"label":"最小 P 值","value":f"{data.pvalue.min():.3g}"}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
