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

SKILL_ID="bioclaw.modules"; VERSION="1.0.0"
DEFAULTS={"source_column":"auto","target_column":"auto","weight_column":"auto","min_abs_weight":0,"method":"louvain","resolution":1.0,"layout_seed":42,"palette":"tab10","title":None,"figure_width":13,"figure_height":8,"font_scale":0.9,"dpi":300,"show_labels":True,"label_limit":24,"header_row":"auto","sheet_name":0}


def read_edges(source, params, warnings):
    frame, profile=load_table(source,params,warnings)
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
    pairs=data.apply(lambda row: sorted([row["source"],row["target"]]),axis=1,result_type="expand")
    data["source"],data["target"]=pairs[0],pairs[1]
    before=len(data); data=data.groupby(["source","target"],as_index=False)["weight"].mean()
    if len(data)<before: warnings.append(f"已将 {before-len(data)} 条重复边合并为有符号权重均值")
    threshold=float(params["min_abs_weight"]); filtered=int((data["weight"].abs()<threshold).sum()); data=data[data["weight"].abs()>=threshold].copy()
    if filtered: warnings.append(f"按阈值过滤 {filtered} 条边")
    if data.empty: raise ValueError("过滤后没有可分析的网络边")
    data["strength"]=data["weight"].abs()
    return data


def build_graph(edges):
    graph=nx.Graph()
    for row in edges.itertuples(): graph.add_edge(row.source,row.target,weight=float(row.weight),strength=float(row.strength))
    return graph


def detect_modules(graph, params):
    if params["method"]=="louvain":
        communities=nx.community.louvain_communities(graph,weight="strength",resolution=float(params["resolution"]),seed=int(params["layout_seed"]))
    else:
        communities=nx.community.greedy_modularity_communities(graph,weight="strength",resolution=float(params["resolution"]))
    communities=sorted((set(group) for group in communities),key=lambda group:(-len(group),-sum(graph.degree(node,weight="strength") for node in group),sorted(group)[0]))
    return {node:f"Module_{index}" for index,group in enumerate(communities,1) for node in group}


def module_tables(graph, edges, membership):
    records=[]
    for node in sorted(graph.nodes()):
        module=membership[node]; neighbors=[neighbor for neighbor in graph.neighbors(node) if membership[neighbor]==module]
        records.append({"gene":node,"module":module,"module_size":sum(value==module for value in membership.values()),"within_module_degree":len(neighbors),"within_module_strength":sum(graph[node][neighbor]["strength"] for neighbor in neighbors)})
    nodes=pd.DataFrame(records).sort_values(["module","within_module_strength","gene"],ascending=[True,False,True]).reset_index(drop=True)
    annotated=edges.copy(); annotated["source_module"]=annotated["source"].map(membership); annotated["target_module"]=annotated["target"].map(membership); annotated["edge_type"]=np.where(annotated["source_module"]==annotated["target_module"],"within","between")
    summaries=[]
    for module,group in nodes.groupby("module",sort=False):
        members=set(group["gene"]); internal=annotated[(annotated["source"].isin(members))&(annotated["target"].isin(members))]
        summaries.append({"module":module,"nodes":len(group),"internal_edges":len(internal),"total_strength":float(internal["strength"].sum()),"representative_gene":group.iloc[0]["gene"],"members":";".join(sorted(members))})
    summary=pd.DataFrame(summaries).sort_values(["nodes","total_strength"],ascending=False).reset_index(drop=True)
    return nodes,summary,annotated


def plot_modules(graph, nodes, summary, membership, params, output_dir):
    setup_theme(params["font_scale"]); fig=plt.figure(figsize=(float(params["figure_width"]),float(params["figure_height"])),constrained_layout=True); grid=fig.add_gridspec(1,2,width_ratios=[3.5,1.15],wspace=0.08); ax=fig.add_subplot(grid[0,0]); bar_ax=fig.add_subplot(grid[0,1])
    palette=resolve_palette(params["palette"],max(len(summary),3)); module_order=summary["module"].tolist(); colors={module:palette[index%len(palette)] for index,module in enumerate(module_order)}
    positions=nx.spring_layout(graph,seed=int(params["layout_seed"]),weight="strength",k=max(0.34,1/np.sqrt(max(graph.number_of_nodes(),1))))
    edge_colors=[colors[membership[a]] if membership[a]==membership[b] else "#b7c1cf" for a,b in graph.edges()]; widths=[0.7+2*min(graph[a][b]["strength"],1) for a,b in graph.edges()]
    nx.draw_networkx_edges(graph,positions,ax=ax,edge_color=edge_colors,width=widths,alpha=0.42)
    node_order=list(graph.nodes()); nx.draw_networkx_nodes(graph,positions,ax=ax,nodelist=node_order,node_color=[colors[membership[node]] for node in node_order],node_size=150,edgecolors="white",linewidths=0.8)
    if params["show_labels"]:
        ranked=nodes.sort_values(["within_module_strength","within_module_degree"],ascending=False).head(int(params["label_limit"])); label_set=set(ranked["gene"])
        nx.draw_networkx_labels(graph,positions,labels={node:node for node in label_set},font_size=6.8,font_color="#18283b",ax=ax)
    ax.set_title(params["title"] or "Biological network modules",loc="left",fontsize=15,fontweight="bold",pad=18); ax.text(0,1.01,f"{graph.number_of_nodes()} nodes · {graph.number_of_edges()} edges · {len(summary)} modules",transform=ax.transAxes,ha="left",va="bottom",fontsize=9,color="#65758b"); ax.axis("off")
    display=summary.iloc[::-1]; bar_ax.barh(display["module"],display["nodes"],color=[colors[module] for module in display["module"]],height=0.62)
    for y,value in enumerate(display["nodes"]): bar_ax.text(value+max(summary["nodes"])*0.04,y,str(value),va="center",fontsize=8,color="#33445a")
    bar_ax.set_title("Module size",loc="left",fontsize=10,fontweight="bold"); bar_ax.set_xlabel("Nodes",fontsize=8); bar_ax.spines[["top","right","left"]].set_visible(False); bar_ax.tick_params(axis="y",labelsize=8,length=0); bar_ax.tick_params(axis="x",labelsize=7); bar_ax.grid(axis="x",alpha=0.18); bar_ax.set_xlim(0,max(summary["nodes"])*1.28)
    return save_figure(fig,output_dir,"modules",params["dpi"])


def run(params_path,output_dir):
    started_at=datetime.now(timezone.utc).isoformat(); started=perf_counter(); params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True,exist_ok=True); source=Path(params["input_path"]).resolve(strict=True); warnings=[]
    logs=[log_entry("initialization","运行已开始",f"已载入网络模块识别 Skill v{VERSION}。")]
    edges,profile=read_edges(source,params,warnings); edges=normalize_edges(edges,params,warnings); graph=build_graph(edges)
    if graph.number_of_nodes()<4: raise ValueError("网络至少需要 4 个节点")
    logs.append(log_entry("validation","网络结构检查完成",f"规范化后包含 {graph.number_of_nodes()} 个节点和 {graph.number_of_edges()} 条边。"))
    membership=detect_modules(graph,params); nodes,summary,annotated=module_tables(graph,edges,membership); images=plot_modules(graph,nodes,summary,membership,params,output_dir)
    node_path=output_dir/"module_membership.csv"; summary_path=output_dir/"module_summary.csv"; edge_path=output_dir/"normalized_edges.csv"; effective_path=output_dir/"params.json"
    nodes.to_csv(node_path,index=False); summary.to_csv(summary_path,index=False); annotated.to_csv(edge_path,index=False); effective={k:v for k,v in params.items() if k!="input_path"}; write_json(effective_path,effective)
    logs += [log_entry("analysis","模块识别完成",f"{params['method']} 方法识别出 {len(summary)} 个网络模块。"),log_entry("completion","运行成功完成","模块网络图、节点归属表、模块摘要和标准化边表均已保存。")]
    artifacts=images+[artifact(node_path,"table","节点模块归属","text/csv"),artifact(summary_path,"table","模块摘要","text/csv"),artifact(edge_path,"table","标准化网络边","text/csv"),artifact(effective_path,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="网络模块识别",input_summary={"name":source.name,"nodes":graph.number_of_nodes(),"edges":graph.number_of_edges()},parameters=effective,warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"modules.png"},{"id":"membership","label":"模块归属","kind":"table","artifact":node_path.name,"table":dataframe_preview(nodes)},{"id":"summary","label":"模块摘要","kind":"table","artifact":summary_path.name,"table":dataframe_preview(summary)},{"id":"edges","label":"网络边","kind":"table","artifact":edge_path.name,"table":dataframe_preview(annotated)}],summary=f"在 {graph.number_of_nodes()} 个节点和 {graph.number_of_edges()} 条边中识别出 {len(summary)} 个网络模块；最大模块含 {int(summary.iloc[0]['nodes'])} 个节点。",facts=[{"label":"节点数","value":str(graph.number_of_nodes())},{"label":"边数","value":str(graph.number_of_edges())},{"label":"模块数","value":str(len(summary))},{"label":"最大模块","value":str(int(summary.iloc[0]["nodes"]))}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000),extra={"inputProfile":profile,"method":params["method"],"resolution":params["resolution"]})


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--params",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); args=parser.parse_args()
    try: result=run(args.params.resolve(strict=True),args.output_dir.resolve()); print(json.dumps({"status":result["status"],"artifacts":len(result["artifacts"])},ensure_ascii=False)); return 0
    except Exception as exc: print(json.dumps({"status":"failed","error":str(exc)},ensure_ascii=False),file=sys.stderr); return 1


if __name__=="__main__": raise SystemExit(main())
