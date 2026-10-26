#!/usr/bin/env python3
from __future__ import annotations
import argparse,gzip,json,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_axes,finish_result,log_entry,resolve_palette,save_figure,setup_theme,write_json

SKILL_ID,VERSION="bioclaw.seqstats","1.0.0"
DEFAULTS={"max_records":1000000,"palette":"bioclaw","title":None,"width":11,"height":8,"font_scale":.9,"dpi":300,"show_grid":True}

def open_text(path:Path):return gzip.open(path,"rt",encoding="utf-8",errors="replace") if path.name.lower().endswith(".gz") else path.open("r",encoding="utf-8",errors="replace")
def records(path:Path):
    with open_text(path) as handle:
        first=handle.readline()
        if first.startswith(">"):
            name=first[1:].strip().split()[0];seq=[]
            for line in handle:
                if line.startswith(">"):
                    yield name,"".join(seq),None;name=line[1:].strip().split()[0];seq=[]
                else:seq.append(line.strip())
            if name:yield name,"".join(seq),None
        elif first.startswith("@"):
            header=first
            while header:
                seq=handle.readline().strip();plus=handle.readline();qual=handle.readline().strip()
                if not seq or not plus.startswith("+") or len(seq)!=len(qual):raise ValueError("Invalid FASTQ record: sequence and quality lengths must match")
                yield header[1:].strip().split()[0],seq,qual;header=handle.readline()
                while header and not header.strip():
                    header=handle.readline()
                if header and not header.startswith("@"):
                    raise ValueError("Invalid FASTQ record: header lines must start with @")
        else:raise ValueError("Input is not recognized as FASTA or FASTQ")

def n50(lengths:list[int])->int:
    half=sum(lengths)/2;total=0
    for value in sorted(lengths,reverse=True):
        total+=value
        if total>=half:return value
    return 0

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入序列统计 Skill v{VERSION}。")];rows=[];bases=Counter();fmt=None;truncated=False
    for index,(name,seq,quality) in enumerate(records(source)):
        if index>=int(params["max_records"]):truncated=True;break
        fmt=fmt or ("FASTQ" if quality is not None else "FASTA");upper=seq.upper();bases.update(upper);nucleotide=(sum(upper.count(c) for c in "ACGTUN")/max(1,len(upper)))>=.9;gc=(upper.count("G")+upper.count("C"))*100/max(1,sum(upper.count(c) for c in "ACGTU")) if nucleotide else np.nan;n_pct=upper.count("N")*100/max(1,len(upper));mean_q=float(np.mean([ord(c)-33 for c in quality])) if quality else np.nan;rows.append({"id":name,"length":len(upper),"gc_pct":gc,"n_pct":n_pct,"mean_quality":mean_q,"sequence_type":"nucleotide" if nucleotide else "protein"})
    if not rows:raise ValueError("No sequence records were found")
    if truncated:warnings.append(f"Only the first {params['max_records']} records were analyzed")
    data=pd.DataFrame(rows);lengths=data.length.astype(int).tolist();nucleotide_count=int((data.sequence_type=="nucleotide").sum());summary={"format":fmt,"records":len(data),"total_bases":int(data.length.sum()),"min_length":int(data.length.min()),"max_length":int(data.length.max()),"mean_length":float(data.length.mean()),"median_length":float(data.length.median()),"n50":int(n50(lengths)),"nucleotide_records":nucleotide_count,"mean_gc_pct":float(data.gc_pct.mean()) if data.gc_pct.notna().any() else None,"mean_quality":float(data.mean_quality.mean()) if data.mean_quality.notna().any() else None}
    setup_theme(params["font_scale"]);fig,axes=plt.subplots(2,2,figsize=(float(params["width"]),float(params["height"])));colors=resolve_palette(params["palette"],5);axes[0,0].hist(data.length,bins=min(30,max(5,int(np.sqrt(len(data))))),color=colors[0],edgecolor="white");finish_axes(axes[0,0],title="Sequence length",x_label="Length",y_label="Records",show_grid=params["show_grid"])
    if data.gc_pct.notna().any():axes[0,1].hist(data.gc_pct.dropna(),bins=min(25,max(5,int(np.sqrt(nucleotide_count)))),color=colors[1],edgecolor="white");finish_axes(axes[0,1],title="GC content",x_label="GC (%)",y_label="Records",show_grid=params["show_grid"])
    else:axes[0,1].axis("off");axes[0,1].text(.5,.5,"GC content is not applicable\nto protein sequences",ha="center",va="center",transform=axes[0,1].transAxes)
    base_labels=[b for b in "ACGTUN" if bases[b]>0];axes[1,0].bar(base_labels,[bases[b] for b in base_labels],color=colors[:len(base_labels)]);finish_axes(axes[1,0],title="Base composition",x_label="Base",y_label="Count",show_grid=params["show_grid"])
    axes[1,1].axis("off");quality=f"\nMean quality: {summary['mean_quality']:.2f}" if summary["mean_quality"] is not None else "";axes[1,1].text(.05,.9,f"Records: {summary['records']:,}\nTotal length: {summary['total_bases']:,}\nMean length: {summary['mean_length']:.1f}\nN50: {summary['n50']:,}\nMean GC: {summary['mean_gc_pct']:.2f}%"+(quality) if summary["mean_gc_pct"] is not None else f"Records: {summary['records']:,}\nTotal length: {summary['total_bases']:,}\nMean length: {summary['mean_length']:.1f}\nN50: {summary['n50']:,}"+quality,va="top",fontsize=13,fontweight="semibold",transform=axes[1,1].transAxes)
    fig.suptitle(params["title"] or f"{fmt} sequence quality overview",fontweight="bold",fontsize=15);fig.tight_layout();images=save_figure(fig,output_dir,"sequence_stats",params["dpi"]);table=output_dir/"record_stats.csv";data.to_csv(table,index=False);summary_path=output_dir/"summary.json";write_json(summary_path,summary);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"})
    logs += [log_entry("parsing","序列读取完成",f"识别为 {fmt}，读取 {len(data)} 条记录。"),log_entry("statistics","统计量已计算",f"总长度 {summary['total_bases']:,}，N50={summary['n50']:,}。"),log_entry("completion","运行成功完成","质量面板、逐记录表和汇总均已保存。")];artifacts=images+[artifact(table,"table","逐记录序列统计","text/csv"),artifact(summary_path,"other","序列统计摘要","application/json"),artifact(effective,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="FASTA/FASTQ 序列统计",input_summary={"name":source.name,"format":fmt,"records":len(data)},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"sequence_stats.png"},{"id":"data","label":"数据","kind":"table","artifact":table.name,"table":dataframe_preview(data)}],summary=f"读取 {len(data)} 条 {fmt} 记录，总长度 {summary['total_bases']:,}，N50 为 {summary['n50']:,}。",facts=[{"label":"格式","value":fmt},{"label":"记录数","value":str(len(data))},{"label":"总长度","value":str(summary["total_bases"])},{"label":"N50","value":str(summary["n50"])}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000))

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
