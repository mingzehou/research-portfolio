#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import Circle, PathPatch
import numpy as np
import pandas as pd

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, numeric_series, resolve_column, resolve_palette, save_figure, setup_theme, write_json

SKILL_ID="bioclaw.pathwaychord"; VERSION="1.0.0"
DEFAULTS={"gene_column":"auto","pathway_column":"auto","weight_column":"auto","gene_group_column":"auto","min_weight":0,"top_pathways":8,"top_genes":28,"palette":"tab10","title":None,"figure_width":13,"figure_height":9,"font_scale":0.9,"dpi":300,"show_gene_labels":True,"show_pathway_labels":True,"curve_alpha":0.38,"header_row":"auto","sheet_name":0}


def read_links(source, params, warnings):
    frame,profile=load_table(source,params,warnings)
    gene=resolve_column(frame,params["gene_column"],{"gene","gene_id","symbol","feature","基因","基因id"})
    pathway=resolve_column(frame,params["pathway_column"],{"pathway","term","description","go_term","category","通路","功能","条目"})
    weight=resolve_column(frame,params["weight_column"],{"weight","score","count","strength","contribution","权重","得分"},required=False)
    group=resolve_column(frame,params["gene_group_column"],{"gene_group","group","type","class","基因分组","分组"},required=False)
    data=pd.DataFrame({"gene":frame[gene].astype(str).str.strip(),"pathway":frame[pathway].astype(str).str.strip(),"weight":numeric_series(frame,weight,allow_missing=True) if weight else 1.0,"gene_group":frame[group].astype(str).str.strip() if group else "Gene"})
    if data["weight"].isna().any():
        count=int(data["weight"].isna().sum()); data.loc[data["weight"].isna(),"weight"]=1.0; warnings.append(f"{count} 条关联缺少权重，已按 1 处理")
    return data,profile


def normalize_links(data, params, warnings):
    data=data[(data["gene"].str.len()>0)&(data["pathway"].str.len()>0)&np.isfinite(data["weight"])].copy()
    if (data["weight"]<0).any(): raise ValueError("弦图权重必须为非负数；请在输入前转换负权重")
    before=len(data); data=data.groupby(["gene","pathway"],as_index=False).agg(weight=("weight","sum"),gene_group=("gene_group","first"))
    if len(data)<before: warnings.append(f"已将 {before-len(data)} 条重复基因—通路关联合并并累加权重")
    data=data[data["weight"]>=float(params["min_weight"])].copy()
    if data.empty: raise ValueError("过滤后没有可绘制的基因—通路关联")
    pathway_order=data.groupby("pathway")["weight"].sum().sort_values(ascending=False).head(int(params["top_pathways"])).index
    data=data[data["pathway"].isin(pathway_order)].copy()
    gene_order=data.groupby("gene")["weight"].sum().sort_values(ascending=False).head(int(params["top_genes"])).index
    data=data[data["gene"].isin(gene_order)].copy()
    if data["pathway"].nunique()<2 or data["gene"].nunique()<3: raise ValueError("弦图至少需要 2 个通路和 3 个基因")
    return data.sort_values(["pathway","gene"]).reset_index(drop=True)


def summaries(data):
    pathways=data.groupby("pathway",as_index=False).agg(genes=("gene","nunique"),links=("gene","size"),total_weight=("weight","sum")).sort_values(["total_weight","genes"],ascending=False).reset_index(drop=True)
    genes=data.groupby("gene",as_index=False).agg(pathways=("pathway","nunique"),links=("pathway","size"),total_weight=("weight","sum"),gene_group=("gene_group","first")).sort_values(["total_weight","pathways"],ascending=False).reset_index(drop=True)
    return genes,pathways


def arc_positions(labels, start_deg, end_deg):
    angles=np.deg2rad(np.linspace(start_deg,end_deg,len(labels)))
    return {label:np.array([np.cos(angle),np.sin(angle)]) for label,angle in zip(labels,angles)}


def plot_chord(data, genes, pathways, params, output_dir):
    setup_theme(params["font_scale"]); fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])))
    pathway_labels=pathways["pathway"].tolist(); gene_labels=genes["gene"].tolist(); pathway_pos=arc_positions(pathway_labels,-66,66); gene_pos=arc_positions(gene_labels,114,246)
    palette=resolve_palette(params["palette"],max(len(pathway_labels),3)); pathway_colors={label:palette[index%len(palette)] for index,label in enumerate(pathway_labels)}
    groups=sorted(genes["gene_group"].fillna("Gene").unique()); group_palette=resolve_palette("Set2",max(len(groups),3)); group_colors={group:group_palette[index%len(group_palette)] for index,group in enumerate(groups)}; gene_groups=dict(zip(genes["gene"],genes["gene_group"]))
    maximum=max(float(data["weight"].max()),1e-9)
    for row in data.itertuples():
        start=gene_pos[row.gene]; end=pathway_pos[row.pathway]; control1=start*0.48; control2=end*0.48
        path=MplPath([start,control1,control2,end],[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4])
        ax.add_patch(PathPatch(path,facecolor="none",edgecolor=pathway_colors[row.pathway],lw=0.6+3.0*np.sqrt(float(row.weight)/maximum),alpha=float(params["curve_alpha"]),capstyle="round",zorder=1))
    for gene,position in gene_pos.items():
        ax.add_patch(Circle(position,0.023,facecolor="white",edgecolor=group_colors[gene_groups[gene]],linewidth=2.1,zorder=4))
        if params["show_gene_labels"]:
            label_pos=position*1.08; ax.text(label_pos[0],label_pos[1],gene,ha="right",va="center",fontsize=7.2,color="#26374c")
    for pathway,position in pathway_pos.items():
        ax.add_patch(Circle(position,0.03,facecolor=pathway_colors[pathway],edgecolor="white",linewidth=1,zorder=4))
        if params["show_pathway_labels"]:
            label_pos=position*1.08; ax.text(label_pos[0],label_pos[1],pathway,ha="left",va="center",fontsize=7.5,color="#26374c",fontweight="medium")
    ax.plot(np.cos(np.deg2rad(np.linspace(110,250,150))),np.sin(np.deg2rad(np.linspace(110,250,150))),color="#d7e0eb",lw=1.2,zorder=0)
    ax.plot(np.cos(np.deg2rad(np.linspace(-70,70,150))),np.sin(np.deg2rad(np.linspace(-70,70,150))),color="#d7e0eb",lw=1.2,zorder=0)
    ax.set_title(params["title"] or "Gene–pathway relationships",loc="left",fontsize=15,fontweight="bold",pad=18); ax.text(0,1.01,f"{len(gene_labels)} genes · {len(pathway_labels)} pathways · {len(data)} links",transform=ax.transAxes,ha="left",va="bottom",fontsize=9,color="#65758b")
    handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor="white",markeredgecolor=color,markeredgewidth=2,markersize=7,label=group) for group,color in group_colors.items()]
    if handles: ax.legend(handles=handles,title="Gene group",loc="lower center",bbox_to_anchor=(0.5,-0.02),ncol=min(len(handles),4),frameon=False,fontsize=7.5,title_fontsize=8)
    ax.text(-1.09,0.98,"GENES",ha="right",va="bottom",fontsize=8,fontweight="bold",color="#74849a"); ax.text(1.09,0.98,"PATHWAYS",ha="left",va="bottom",fontsize=8,fontweight="bold",color="#74849a")
    ax.set_aspect("equal"); ax.set_xlim(-1.62,1.72); ax.set_ylim(-1.18,1.18); ax.axis("off"); fig.tight_layout(); return save_figure(fig,output_dir,"pathwaychord",params["dpi"])


def run(params_path,output_dir):
    started_at=datetime.now(timezone.utc).isoformat(); started=perf_counter(); params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True,exist_ok=True); source=Path(params["input_path"]).resolve(strict=True); warnings=[]
    logs=[log_entry("initialization","运行已开始",f"已载入基因—通路弦图 Skill v{VERSION}。")]
    links,profile=read_links(source,params,warnings); original_links=len(links); links=normalize_links(links,params,warnings); genes,pathways=summaries(links); images=plot_chord(links,genes,pathways,params,output_dir)
    link_path=output_dir/"gene_pathway_links.csv"; gene_path=output_dir/"gene_summary.csv"; pathway_path=output_dir/"pathway_summary.csv"; effective_path=output_dir/"params.json"
    links.to_csv(link_path,index=False); genes.to_csv(gene_path,index=False); pathways.to_csv(pathway_path,index=False); effective={k:v for k,v in params.items() if k!="input_path"}; write_json(effective_path,effective)
    logs += [log_entry("input","关联表读取完成",f"读取 {original_links} 条原始关联，筛选后展示 {len(links)} 条。"),log_entry("analysis","弦图布局完成",f"展示 {len(genes)} 个基因和 {len(pathways)} 个通路。"),log_entry("completion","运行成功完成","弦图、规范化关联和两类摘要表均已保存。")]
    artifacts=images+[artifact(link_path,"table","基因—通路关联","text/csv"),artifact(gene_path,"table","基因摘要","text/csv"),artifact(pathway_path,"table","通路摘要","text/csv"),artifact(effective_path,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="基因—通路弦图",input_summary={"name":source.name,"originalLinks":original_links},parameters=effective,warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"pathwaychord.png"},{"id":"links","label":"关联数据","kind":"table","artifact":link_path.name,"table":dataframe_preview(links)},{"id":"genes","label":"基因摘要","kind":"table","artifact":gene_path.name,"table":dataframe_preview(genes)},{"id":"pathways","label":"通路摘要","kind":"table","artifact":pathway_path.name,"table":dataframe_preview(pathways)}],summary=f"展示 {len(genes)} 个基因、{len(pathways)} 个通路和 {len(links)} 条基因—通路关联；连接权重总和为 {links['weight'].sum():.2f}。",facts=[{"label":"基因数","value":str(len(genes))},{"label":"通路数","value":str(len(pathways))},{"label":"关联数","value":str(len(links))},{"label":"权重总和","value":f"{links['weight'].sum():.2f}"}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000),extra={"inputProfile":profile})


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--params",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); args=parser.parse_args()
    try: result=run(args.params.resolve(strict=True),args.output_dir.resolve()); print(json.dumps({"status":result["status"],"artifacts":len(result["artifacts"])},ensure_ascii=False)); return 0
    except Exception as exc: print(json.dumps({"status":"failed","error":str(exc)},ensure_ascii=False),file=sys.stderr); return 1


if __name__=="__main__": raise SystemExit(main())
