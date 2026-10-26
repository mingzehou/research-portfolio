#!/usr/bin/env python3
from __future__ import annotations
import argparse,itertools,json,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import pandas as pd
import seaborn as sns
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,resolve_column,resolve_palette,write_json

SKILL_ID,VERSION="bioclaw.setplot","1.0.0"
DEFAULTS={"item_column":"auto","set_column":"auto","plot_type":"auto","max_intersections":15,"palette":"bioclaw","title":None,"figure_width":10,"figure_height":7,"font_scale":1.0,"dpi":300,"show_labels":True,"header_row":"auto","sheet_name":0}

def intersections(sets:dict[str,set[str]])->pd.DataFrame:
    rows=[];names=list(sets)
    universe=set().union(*sets.values())
    for item in universe:
        members=tuple(name for name in names if item in sets[name]);rows.append({"item":item,"intersection":" & ".join(members),"degree":len(members),**{name:int(name in members) for name in names}})
    detail=pd.DataFrame(rows);summary=detail.groupby(["intersection","degree"]+names,as_index=False).size().sort_values(["size","degree"],ascending=[False,False]);return summary

def draw_venn(ax,sets,colors,show_labels):
    names=list(sets);positions=[(.42,.55),(.58,.55),(.50,.40)];radius=.25
    for i,name in enumerate(names):
        ax.add_patch(Circle(positions[i],radius,facecolor=colors[i],edgecolor=colors[i],alpha=.34,linewidth=2))
        if show_labels:
            label_y=positions[i][1]+radius+.06 if i<2 else positions[i][1]-radius-.06
            ax.text(positions[i][0],label_y,name,ha="center",fontweight="bold")
    patterns=[]
    for degree in range(1,len(names)+1):
        for combo in itertools.combinations(names,degree):
            values=set.intersection(*(sets[name] for name in combo));values-=set.union(*(sets[name] for name in names if name not in combo)) if degree<len(names) else set();patterns.append((combo,len(values)))
    slots={1:[(.31,.57),(.69,.57),(.50,.27)],2:[(.50,.62),(.42,.43),(.58,.43)],3:[(.50,.50)]}
    used={1:0,2:0,3:0}
    for combo,count in patterns:
        pos=slots[len(combo)][used[len(combo)]];used[len(combo)]+=1
        if show_labels:ax.text(*pos,str(count),ha="center",va="center",fontsize=12,fontweight="bold")
    ax.set_xlim(0,1);ax.set_ylim(.08,.92);ax.set_aspect("equal");ax.axis("off")

def draw_upset(fig,summary,names,colors,max_count):
    show=summary.head(max_count).reset_index(drop=True);grid=fig.add_gridspec(2,1,height_ratios=[3,1.35],hspace=.08);top=fig.add_subplot(grid[0]);matrix=fig.add_subplot(grid[1],sharex=top);x=range(len(show));top.bar(x,show["size"],color="#075fe4");top.set_ylabel("Intersection size");top.grid(axis="y",color="#e9eef5");top.tick_params(axis="x",labelbottom=False)
    for col,name in enumerate(names):
        y=len(names)-1-col;matrix.text(-.7,y,name,ha="right",va="center",fontsize=9)
        for i,row in show.iterrows():
            active=bool(row[name]);matrix.scatter(i,y,s=42,color="#17304f" if active else "#d7dee8")
        active_x=[i for i,row in show.iterrows() if row[name]]
    for i,row in show.iterrows():
        ys=[len(names)-1-j for j,name in enumerate(names) if row[name]]
        if len(ys)>1:matrix.plot([i,i],[min(ys),max(ys)],color="#17304f",lw=1.5)
    matrix.set_ylim(-.7,len(names)-.3);matrix.set_xticks(list(x),[str(i+1) for i in x]);matrix.set_xlabel("Intersections");matrix.set_yticks([]);sns.despine(ax=top);sns.despine(ax=matrix,left=True)

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入 Venn 与 UpSet Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);item=resolve_column(frame,params["item_column"],{"item","element","gene","id","feature","元素","基因","特征"});set_col=resolve_column(frame,params["set_column"],{"set","group","list","collection","集合","分组","列表"});data=frame[[item,set_col]].dropna().astype(str).drop_duplicates();sets={name:set(part[item]) for name,part in data.groupby(set_col)}
    if len(sets)<2:raise ValueError("At least two sets are required")
    summary=intersections(sets);mode=params["plot_type"];mode=("venn" if len(sets)<=3 else "upset") if mode=="auto" else mode
    if mode=="venn" and len(sets)>3:raise ValueError("Venn mode supports at most three sets; choose upset")
    sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig=plt.figure(figsize=(float(params["figure_width"]),float(params["figure_height"])));colors=resolve_palette(params["palette"],len(sets))
    if mode=="venn":draw_venn(fig.add_subplot(111),sets,colors,bool(params["show_labels"]))
    else:draw_upset(fig,summary,list(sets),colors,int(params["max_intersections"]))
    fig.suptitle(params["title"] or ("Set overlap" if mode=="venn" else "Intersection overview"),x=.05,y=.98,ha="left",fontsize=14,fontweight="bold");fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:path=output_dir/f"setplot.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);data_path=output_dir/"intersections.csv";summary.to_csv(data_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("analysis","集合交集已计算",f"识别 {len(sets)} 个集合和 {data[item].nunique()} 个唯一元素。"),log_entry("completion","运行成功完成",f"已生成 {mode} 图和交集表。")]
    artifacts=images+[artifact(data_path,"table","交集表","text/csv"),artifact(effective,"parameters","有效参数","application/json")];duration=int((perf_counter()-started)*1000)
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="Venn 与 UpSet",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"setplot.png"},{"id":"data","label":"交集","kind":"table","artifact":data_path.name,"table":dataframe_preview(summary)}],summary=f"识别 {len(sets)} 个集合、{data[item].nunique()} 个唯一元素，并生成 {mode} 图。",facts=[{"label":"集合数","value":str(len(sets))},{"label":"唯一元素","value":str(data[item].nunique())},{"label":"图形类型","value":mode}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
