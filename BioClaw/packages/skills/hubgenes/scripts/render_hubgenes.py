#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, numeric_series, resolve_column, resolve_palette, save_figure, setup_theme, write_json

SKILL_ID="bioclaw.hubgenes"; VERSION="1.0.0"
DEFAULTS={"source_column":"auto","target_column":"auto","weight_column":"auto","directed":False,"min_abs_weight":0,"top_n":12,"ranking_metrics":["degree","strength","betweenness","pagerank"],"palette":"bioclaw","title":None,"figure_width":12,"figure_height":8,"font_scale":0.9,"dpi":300,"show_labels":True,"label_limit":20,"layout_seed":42,"header_row":"auto","sheet_name":0}


def read_edges(source, params, warnings):
    frame, profile=load_table(source, params, warnings)
    src=resolve_column(frame,params["source_column"],{"source","from","node1","gene1","protein1","起点","基因1"})
    dst=resolve_column(frame,params["target_column"],{"target","to","node2","gene2","protein2","终点","基因2"})
    weight=resolve_column(frame,params["weight_column"],{"weight","score","correlation","corr","strength","权重","相关系数"},required=False)
    data=pd.DataFrame({"source":frame[src].astype(str).str.strip(),"target":frame[dst].astype(str).str.strip(),"weight":numeric_series(frame,weight,allow_missing=True) if weight else 1.0})
    if data["weight"].isna().any():
        count=int(data["weight"].isna().sum()); data.loc[data["weight"].isna(),"weight"]=1.0; warnings.append(f"{count} 条边缺少权重，已按 1 处理")
    return data, profile


def normalize_edges(data, params, warnings):
    data=data[(data["source"].str.len()>0)&(data["target"].str.len()>0)].copy()
    loops=data["source"]==data["target"]
    if loops.any(): warnings.append(f"已删除 {int(loops.sum())} 条自环"); data=data[~loops]
    data=data[np.isfinite(data["weight"])].copy()
    if not params["directed"]:
        pairs=data.apply(lambda row: sorted([row["source"],row["target"]]),axis=1,result_type="expand")
        data["source"],data["target"]=pairs[0],pairs[1]
    before=len(data); data=data.groupby(["source","target"],as_index=False)["weight"].mean()
    if len(data)<before: warnings.append(f"已将 {before-len(data)} 条重复边合并为有符号权重均值")
    threshold=float(params["min_abs_weight"]); filtered=int((data["weight"].abs()<threshold).sum()); data=data[data["weight"].abs()>=threshold].copy()
    if filtered: warnings.append(f"按阈值过滤 {filtered} 条边")
    if data.empty: raise ValueError("过滤后没有可分析的网络边")
    data["strength"]=data["weight"].abs(); data["distance"]=1/data["strength"].clip(lower=1e-12)
    return data


def build_graph(edges, directed):
    graph=nx.DiGraph() if directed else nx.Graph()
    for row in edges.itertuples(): graph.add_edge(row.source,row.target,weight=float(row.weight),strength=float(row.strength),distance=float(row.distance))
    return graph


def percentile(series):
    return series.rank(method="average",pct=True)


def centralities(graph, metrics):
    undirected=graph.to_undirected() if graph.is_directed() else graph
    result=pd.DataFrame(index=sorted(graph.nodes()))
    result["degree"]=pd.Series(nx.degree_centrality(graph))
    strength=dict(graph.degree(weight="strength")); maximum=max(strength.values()) or 1.0
    result["strength"]=pd.Series({node:value/maximum for node,value in strength.items()})
    result["betweenness"]=pd.Series(nx.betweenness_centrality(graph,weight="distance",normalized=True))
    result["closeness"]=pd.Series(nx.closeness_centrality(undirected,distance="distance"))
    result["pagerank"]=pd.Series(nx.pagerank(graph,weight="strength"))
    for metric in metrics: result[f"{metric}_percentile"]=percentile(result[metric])
    result["hub_score"]=result[[f"{metric}_percentile" for metric in metrics]].mean(axis=1)
    result.index.name="gene"; result=result.reset_index().sort_values(["hub_score","degree","strength"],ascending=False).reset_index(drop=True); result.insert(0,"rank",np.arange(1,len(result)+1))
    return result


def plot_network(graph, scores, params, output_dir):
    setup_theme(params["font_scale"]); fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])))
    score_map=dict(zip(scores["gene"],scores["hub_score"])); ranks=dict(zip(scores["gene"],scores["rank"])); top=set(scores.head(int(params["top_n"]))["gene"])
    positions=nx.spring_layout(graph,seed=int(params["layout_seed"]),weight="strength",k=max(0.35,1/np.sqrt(max(graph.number_of_nodes(),1))))
    edges=list(graph.edges(data=True)); edge_colors=["#ef6a6a" if data["weight"]<0 else "#9aacc0" for _,_,data in edges]; widths=[0.6+2.2*min(data["strength"],1) for _,_,data in edges]
    nx.draw_networkx_edges(graph,positions,ax=ax,edge_color=edge_colors,width=widths,alpha=0.48,arrows=graph.is_directed(),arrowsize=10)
    colors=resolve_palette(params["palette"],5); nodes=list(graph.nodes()); node_colors=[colors[0] if node in top else "#cbd6e3" for node in nodes]; sizes=[160+950*score_map[node]**2 if node in top else 65+180*score_map[node] for node in nodes]
    nx.draw_networkx_nodes(graph,positions,ax=ax,node_color=node_colors,node_size=sizes,edgecolors="white",linewidths=0.7)
    if params["show_labels"]:
        label_nodes=[node for node in scores.head(int(params["label_limit"]))["gene"] if node in graph]
        nx.draw_networkx_labels(graph,positions,labels={node:node for node in label_nodes},font_size=7,font_color="#1d2b3d",ax=ax)
    ax.set_title(params["title"] or "Candidate hub genes",loc="left",fontsize=15,fontweight="bold",pad=18)
    ax.text(0,1.01,f"{graph.number_of_nodes()} nodes · {graph.number_of_edges()} edges · top {min(len(top),len(scores))} highlighted",transform=ax.transAxes,ha="left",va="bottom",fontsize=9,color="#65758b")
    ax.text(0.99,0.01,"Edge: red = negative, gray = positive",transform=ax.transAxes,ha="right",va="bottom",fontsize=7.5,color="#718197")
    ax.axis("off"); fig.tight_layout(); return save_figure(fig,output_dir,"hubgenes",params["dpi"])


def run(params_path,output_dir):
    started_at=datetime.now(timezone.utc).isoformat(); started=perf_counter(); params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True,exist_ok=True); source=Path(params["input_path"]).resolve(strict=True); warnings=[]
    logs=[log_entry("initialization","运行已开始",f"已载入 Hub 基因筛选 Skill v{VERSION}。")]
    edges,profile=read_edges(source,params,warnings); logs.append(log_entry("input","网络边表读取完成",f"读取 {len(edges)} 条原始边。")); edges=normalize_edges(edges,params,warnings); graph=build_graph(edges,params["directed"])
    if graph.number_of_nodes()<3: raise ValueError("网络至少需要 3 个节点")
    components=nx.number_weakly_connected_components(graph) if graph.is_directed() else nx.number_connected_components(graph); logs.append(log_entry("validation","网络结构检查完成",f"规范化后包含 {graph.number_of_nodes()} 个节点、{graph.number_of_edges()} 条边和 {components} 个连通分量。"))
    scores=centralities(graph,params["ranking_metrics"]); top=scores.head(min(int(params["top_n"]),len(scores))).copy(); images=plot_network(graph,scores,params,output_dir)
    score_path=output_dir/"hub_gene_ranking.csv"; top_path=output_dir/"top_hub_genes.csv"; edge_path=output_dir/"normalized_edges.csv"; effective_path=output_dir/"params.json"; scores.to_csv(score_path,index=False); top.to_csv(top_path,index=False); edges.to_csv(edge_path,index=False); effective={k:v for k,v in params.items() if k!="input_path"}; write_json(effective_path,effective)
    logs += [log_entry("analysis","中心性与综合排名完成","各指标已转换为百分位后计算综合 Hub 分数。"),log_entry("completion","运行成功完成","网络图、完整排名、Top Hub 表和标准化边表均已保存。")]
    artifacts=images+[artifact(score_path,"table","Hub 基因完整排名","text/csv"),artifact(top_path,"table","候选 Hub 基因","text/csv"),artifact(edge_path,"table","标准化网络边","text/csv"),artifact(effective_path,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="Hub 基因筛选",input_summary={"name":source.name,"nodes":graph.number_of_nodes(),"edges":graph.number_of_edges()},parameters=effective,warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"hubgenes.png"},{"id":"ranking","label":"完整排名","kind":"table","artifact":score_path.name,"table":dataframe_preview(scores)},{"id":"top","label":"Hub 基因","kind":"table","artifact":top_path.name,"table":dataframe_preview(top)},{"id":"edges","label":"网络边","kind":"table","artifact":edge_path.name,"table":dataframe_preview(edges)}],summary=f"在 {graph.number_of_nodes()} 个节点和 {graph.number_of_edges()} 条边中筛选 {len(top)} 个候选 Hub 基因；排名第一为 {top.iloc[0]['gene']}。",facts=[{"label":"节点数","value":str(graph.number_of_nodes())},{"label":"边数","value":str(graph.number_of_edges())},{"label":"候选 Hub","value":str(len(top))},{"label":"最高排名","value":str(top.iloc[0]["gene"])}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000),extra={"inputProfile":profile,"connectedComponents":components})


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--params",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); args=parser.parse_args()
    try: result=run(args.params.resolve(strict=True),args.output_dir.resolve()); print(json.dumps({"status":result["status"],"artifacts":len(result["artifacts"])},ensure_ascii=False)); return 0
    except Exception as exc: print(json.dumps({"status":"failed","error":str(exc)},ensure_ascii=False),file=sys.stderr); return 1


if __name__=="__main__": raise SystemExit(main())
