#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,re,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_table,log_entry,numeric_series,resolve_column,resolve_palette,save_figure,setup_theme,write_json

SKILL_ID,VERSION="bioclaw.genemap","1.0.0"
DEFAULTS={"sequence_col":"auto","start_col":"auto","end_col":"auto","strand_col":"auto","label_col":"auto","feature_col":"auto","color_col":"auto","palette":"bioclaw","title":None,"width":12,"height":5,"font_scale":.9,"dpi":300,"show_labels":True,"show_coordinates":True}

def attributes(text:str)->dict[str,str]:
    result={}
    for item in text.strip().strip(";").split(";"):
        if "=" in item:k,v=item.split("=",1);result[k.strip()]=v.strip()
        elif " " in item:k,v=item.split(" ",1);result[k.strip()]=v.strip().strip('"')
    return result

def read_gff(path:Path)->pd.DataFrame:
    rows=[]
    for line in path.read_text(encoding="utf-8",errors="replace").splitlines():
        if not line or line.startswith("#"):continue
        fields=line.split("\t")
        if len(fields)<9:continue
        attrs=attributes(fields[8]);rows.append({"sequence":fields[0],"start":int(fields[3]),"end":int(fields[4]),"strand":fields[6],"label":attrs.get("Name") or attrs.get("gene") or attrs.get("locus_tag") or attrs.get("ID") or fields[2],"feature":fields[2],"color":None})
    return pd.DataFrame(rows)

def read_genbank(path:Path)->pd.DataFrame:
    try:from Bio import SeqIO
    except ImportError as exc:raise ValueError("GenBank input requires the biopython package") from exc
    rows=[]
    for record in SeqIO.parse(path,"genbank"):
        for feature in record.features:
            if feature.type=="source":continue
            q=feature.qualifiers;label=(q.get("gene") or q.get("locus_tag") or q.get("product") or [feature.type])[0];strand=getattr(feature.location,"strand",None);rows.append({"sequence":record.id,"start":int(feature.location.start)+1,"end":int(feature.location.end),"strand":"-" if strand==-1 else "+","label":label,"feature":feature.type,"color":None})
    return pd.DataFrame(rows)

def read_annotations(source:Path,params,warnings):
    suffix=source.suffix.lower()
    if suffix in {".gff",".gff3"}:return read_gff(source),{"format":"gff"}
    if suffix in {".gb",".gbk",".genbank"}:return read_genbank(source),{"format":"genbank"}
    frame,profile=load_table(source,params,warnings);start=resolve_column(frame,params["start_col"],{"start","begin","from","起点","开始"});end=resolve_column(frame,params["end_col"],{"end","stop","to","终点","结束"});sequence=resolve_column(frame,params["sequence_col"],{"sequence","seqid","chromosome","chr","contig","序列","染色体"},required=False);strand=resolve_column(frame,params["strand_col"],{"strand","direction","方向"},required=False);label=resolve_column(frame,params["label_col"],{"label","gene","name","id","featureid","标签","基因"},required=False);feature=resolve_column(frame,params["feature_col"],{"feature","type","category","class","特征","类型"},required=False);color=resolve_column(frame,params["color_col"],{"color","colour","颜色"},required=False)
    data=pd.DataFrame({"sequence":frame[sequence].astype(str) if sequence else "Sequence","start":numeric_series(frame,start).astype(int),"end":numeric_series(frame,end).astype(int),"strand":frame[strand].astype(str) if strand else "+","label":frame[label].astype(str) if label else [f"Feature_{i+1}" for i in range(len(frame))],"feature":frame[feature].astype(str) if feature else "feature","color":frame[color].astype(str) if color else None});return data,profile

def assign_lanes(part:pd.DataFrame)->pd.DataFrame:
    lane_ends=[];lanes=[]
    for row in part.sort_values(["start","end"]).itertuples():
        lane=next((i for i,end in enumerate(lane_ends) if row.start>end),len(lane_ends))
        if lane==len(lane_ends):lane_ends.append(row.end)
        else:lane_ends[lane]=row.end
        lanes.append((row.Index,lane))
    result=part.copy();result["lane"]=0
    for index,lane in lanes:result.loc[index,"lane"]=lane
    return result

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入基因结构图 Skill v{VERSION}。")];data,profile=read_annotations(source,params,warnings)
    if data.empty:raise ValueError("No sequence features were found")
    data=data.dropna(subset=["start","end"]);swap=data.start>data.end
    if swap.any():data.loc[swap,["start","end"]]=data.loc[swap,["end","start"]].to_numpy();warnings.append(f"Swapped start/end for {int(swap.sum())} feature(s)")
    data["strand"]=data.strand.astype(str).map(lambda s:"-" if s.strip().lower() in {"-","-1","reverse","rev"} else "+");parts=[assign_lanes(p) for _,p in data.groupby("sequence",sort=False)];data=pd.concat(parts).sort_index();sequences=list(data.sequence.unique());features=list(data.feature.unique());palette=dict(zip(features,resolve_palette(params["palette"],len(features))));setup_theme(params["font_scale"]);height=max(float(params["height"]),2.4*len(sequences));fig,axes=plt.subplots(len(sequences),1,figsize=(float(params["width"]),height),squeeze=False)
    for ax,seq in zip(axes[:,0],sequences):
        part=data[data.sequence==seq];lo=float(part.start.min());hi=float(part.end.max());span=max(1,hi-lo);ax.hlines(-.55,lo,hi,color="#b8c3d2",lw=2)
        for row in part.itertuples():
            length=float(row.end-row.start);head=max(min(length*.35,span*.025),span*.006);color=row.color if isinstance(row.color,str) and re.fullmatch(r"#[0-9A-Fa-f]{6}",row.color) else palette[row.feature];y=float(row.lane)
            start=float(row.start if row.strand=="+" else row.end);dx=float(length if row.strand=="+" else -length);ax.arrow(start,y,dx,0,width=.34,head_width=.54,head_length=head,length_includes_head=True,facecolor=color,edgecolor="white",linewidth=.6)
            if params["show_labels"]:ax.text((row.start+row.end)/2,y+.38,row.label,ha="center",va="bottom",fontsize=8,rotation=0)
        ax.set_ylim(-1,max(1.4,float(part.lane.max())+1.15));ax.set_yticks([]);ax.set_title(str(seq),loc="left",fontweight="bold",fontsize=11);ax.grid(False);ax.spines[["left","right","top"]].set_visible(False)
        if params["show_coordinates"]:ax.set_xlabel("Coordinate (bp)")
        else:ax.set_xticks([]);ax.spines["bottom"].set_visible(False)
    fig.suptitle(params["title"] or "Gene and sequence feature map",fontsize=15,fontweight="bold",y=.99);fig.tight_layout();images=save_figure(fig,output_dir,"genemap",params["dpi"]);table=output_dir/"normalized_features.csv";data.to_csv(table,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("parsing","注释读取完成",f"识别 {len(sequences)} 条序列、{len(data)} 个特征。"),log_entry("layout","重叠轨道已分配",f"共使用 {int(data.lane.max())+1} 个局部轨道。"),log_entry("completion","运行成功完成","结构图、标准化注释和日志均已保存。")];artifacts=images+[artifact(table,"table","标准化特征表","text/csv"),artifact(effective,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="基因与序列结构图",input_summary={"name":source.name,"features":len(data),"sequences":len(sequences)},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"genemap.png"},{"id":"data","label":"数据","kind":"table","artifact":table.name,"table":dataframe_preview(data)}],summary=f"从 {profile.get('format','table')} 输入绘制 {len(sequences)} 条序列上的 {len(data)} 个特征。",facts=[{"label":"输入类型","value":str(profile.get("format","table"))},{"label":"序列数","value":str(len(sequences))},{"label":"特征数","value":str(len(data))},{"label":"特征类型","value":str(len(features))}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000),extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
