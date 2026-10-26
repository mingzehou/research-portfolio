#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,re,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,numeric_series,resolve_column,write_json

SKILL_ID,VERSION="bioclaw.manhattan","1.0.0"
DEFAULTS={"chromosome_column":"auto","position_column":"auto","pvalue_column":"auto","label_column":"auto","significance_threshold":1e-5,"label_top":5,"palette":"bioclaw","title":None,"figure_width":13,"figure_height":6.5,"font_scale":1.0,"dpi":300,"point_size":18,"show_threshold":True,"show_labels":True,"show_grid":True,"header_row":"auto","sheet_name":0}

def chr_key(value):
    text=re.sub(r"^(chr|chromosome)","",str(value),flags=re.I);return (0,int(text)) if text.isdigit() else (1,text)

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入曼哈顿图 Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);chrom=resolve_column(frame,params["chromosome_column"],{"chr","chrom","chromosome","染色体"});pos=resolve_column(frame,params["position_column"],{"bp","pos","position","basepair","位置","物理位置"});pv=resolve_column(frame,params["pvalue_column"],{"p","pvalue","pval","p_value","p值"});label=resolve_column(frame,params["label_column"],{"snp","marker","id","variant","标记","位点"},required=False)
    data=pd.DataFrame({"chromosome":frame[chrom].astype(str),"position":numeric_series(frame,pos),"pvalue":numeric_series(frame,pv),"label":frame[label].astype(str) if label else [f"Marker_{i+1}" for i in range(len(frame))]});valid=(data.position>=0)&(data.pvalue>0)&(data.pvalue<=1);ignored=int((~valid).sum());data=data.loc[valid].copy();
    if ignored:warnings.append(f"Ignored {ignored} invalid marker(s)")
    order=sorted(data.chromosome.unique(),key=chr_key);offset=0;ticks=[];parts=[]
    for chromosome in order:
        part=data[data.chromosome==chromosome].sort_values("position").copy();part["plot_position"]=part.position+offset;parts.append(part);ticks.append((chromosome,(part.plot_position.min()+part.plot_position.max())/2));offset=float(part.plot_position.max())+max(float(part.position.max())*.06,1)
    data=pd.concat(parts,ignore_index=True);data["minus_log10_p"]=-np.log10(data.pvalue.clip(lower=1e-300));palettes={"bioclaw":["#075fe4","#55a5ef"],"blue-gray":["#234e85","#8aa0b8"],"green-purple":["#16a078","#8b55c6"]};colors=palettes.get(params["palette"],sns.color_palette("viridis",2));sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])))
    for i,chromosome in enumerate(order):part=data[data.chromosome==chromosome];ax.scatter(part.plot_position,part.minus_log10_p,s=float(params["point_size"]),color=colors[i%2],alpha=.82,linewidth=0)
    threshold=float(params["significance_threshold"])
    if params["show_threshold"]:ax.axhline(-np.log10(threshold),color="#e84c4c",ls="--",lw=1.1,label=f"P={threshold:g}")
    if params["show_labels"]:
        for row in data.nsmallest(int(params["label_top"]),"pvalue").itertuples():ax.annotate(row.label,(row.plot_position,row.minus_log10_p),xytext=(2,4),textcoords="offset points",fontsize=7,rotation=25)
    ax.set_xticks([tick for _,tick in ticks],[name for name,_ in ticks]);ax.set_xlabel("Chromosome",fontweight="semibold");ax.set_ylabel("-log10(P)",fontweight="semibold");ax.set_title(params["title"] or "Genome-wide association",loc="left",fontsize=14,fontweight="bold",pad=14);ax.grid(bool(params["show_grid"]),axis="y",color="#e9eef5",linewidth=.8);sns.despine(ax=ax);fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:path=output_dir/f"manhattan.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"ordered_markers.csv";data.drop(columns=["plot_position"]).to_csv(data_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});significant=int((data.pvalue<=threshold).sum());logs += [log_entry("analysis","GWAS 位点已排序",f"识别 {len(order)} 条染色体、{len(data)} 个有效位点。"),log_entry("completion","运行成功完成",f"阈值内位点 {significant} 个，图形和数据已保存。")]
    artifacts=images+[artifact(data_path,"table","排序位点","text/csv"),artifact(effective,"parameters","有效参数","application/json")];duration=int((perf_counter()-started)*1000)
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="曼哈顿图",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"manhattan.png"},{"id":"data","label":"位点","kind":"table","artifact":data_path.name,"table":dataframe_preview(data.drop(columns=["plot_position"]))}],summary=f"在 {len(order)} 条染色体上绘制 {len(data)} 个位点，其中 {significant} 个 P 值不高于 {threshold:g}。",facts=[{"label":"染色体数","value":str(len(order))},{"label":"有效位点","value":str(len(data))},{"label":"阈值内位点","value":str(significant)}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
