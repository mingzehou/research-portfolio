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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_result,load_numeric_matrix,log_entry,write_json

SKILL_ID,VERSION="bioclaw.pca","1.1.0"
DEFAULTS={"scaling":"standard","label_samples":False,"palette":"bioclaw","title":None,"figure_width":8.8,"figure_height":6.8,"font_scale":1.0,"dpi":300,"show_grid":True,"show_legend":True,"layout":"auto","header_row":"auto","index_column":"auto","feature_column":None,"sample_column":None,"value_column":None,"sheet_name":0}

def sample_group(value:str)->str:
    text=str(value); parts=text.replace("-","_").split("_")
    if len(parts)>1 and parts[-1].lstrip("Rr").isdigit(): return "_".join(parts[:-1])
    prefix="".join(character for character in text if not character.isdigit()).rstrip("_- ")
    return prefix or "Samples"

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True)
    source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入 PCA Skill v{VERSION}。")]
    matrix,profile=load_numeric_matrix(source,params,warnings);samples=matrix.transpose();constant=samples.nunique(axis=0)<=1
    if constant.any():warnings.append(f"Removed {int(constant.sum())} constant feature(s) before PCA");samples=samples.loc[:,~constant]
    if samples.shape[0]<3 or samples.shape[1]<2:raise ValueError("PCA requires at least 3 samples and 2 non-constant features")
    if params["scaling"]=="standard":values=StandardScaler(with_mean=True,with_std=True).fit_transform(samples);scaling="中心化并按特征标准差缩放"
    elif params["scaling"]=="center":values=StandardScaler(with_mean=True,with_std=False).fit_transform(samples);scaling="仅按特征中心化"
    else:values=samples.to_numpy(float);scaling="未缩放"
    component_count=min(samples.shape[0],samples.shape[1]);model=PCA(n_components=component_count);scores=model.fit_transform(values)
    score_frame=pd.DataFrame(scores[:,:2],index=samples.index,columns=["PC1","PC2"]).reset_index(names="sample");score_frame["group"]=score_frame["sample"].map(sample_group)
    loading_frame=pd.DataFrame(model.components_[:2].T,index=samples.columns,columns=["PC1_loading","PC2_loading"]).reset_index(names="feature")
    variance=pd.DataFrame({"component":[f"PC{i+1}" for i in range(component_count)],"explained_variance_ratio":model.explained_variance_ratio_})
    pc1,pc2=model.explained_variance_ratio_[:2]*100;logs.append(log_entry("analysis","PCA 计算完成",f"{samples.shape[0]} 个样本、{samples.shape[1]} 个有效特征；PC1={pc1:.2f}%，PC2={pc2:.2f}%。"))
    sns.set_theme(style="white",font_scale=float(params["font_scale"]));fig,ax=plt.subplots(figsize=(float(params["figure_width"]),float(params["figure_height"])));groups=score_frame["group"].nunique();palette=sns.color_palette(["#0b63e5","#08a77d","#f17b2c","#8258d8","#e64d55"],n_colors=groups) if params["palette"]=="bioclaw" else params["palette"]
    sns.scatterplot(data=score_frame,x="PC1",y="PC2",hue="group" if groups>1 else None,palette=palette if groups>1 else None,s=92,alpha=.9,edgecolor="white",linewidth=1.0,ax=ax)
    if params["label_samples"]:
        for row in score_frame.itertuples():ax.annotate(str(row.sample),(row.PC1,row.PC2),xytext=(4,4),textcoords="offset points",fontsize=8)
    if not params["show_legend"] and ax.get_legend(): ax.get_legend().remove()
    ax.axhline(0,color="#a9b5c4",lw=.8,ls="--");ax.axvline(0,color="#a9b5c4",lw=.8,ls="--");ax.set_xlabel(f"PC1 ({pc1:.2f}%)",fontweight="semibold");ax.set_ylabel(f"PC2 ({pc2:.2f}%)",fontweight="semibold");ax.set_title(params["title"] or "PCA sample overview",loc="left",fontsize=14,fontweight="bold",pad=14);ax.grid(bool(params["show_grid"]),color="#e9eef5",linewidth=.8);sns.despine(ax=ax);fig.tight_layout();images=[]
    for ext,media in [("png","image/png"),("svg","image/svg+xml"),("pdf","application/pdf")]:
        path=output_dir/f"pca.{ext}";fig.savefig(path,dpi=int(params["dpi"]) if ext=="png" else None,bbox_inches="tight");images.append(artifact(path,"image",ext.upper()+" 图形",media))
    plt.close(fig);score_path=output_dir/"pca_scores.csv";loading_path=output_dir/"pca_loadings.csv";variance_path=output_dir/"explained_variance.csv";score_frame.to_csv(score_path,index=False);loading_frame.to_csv(loading_path,index=False);variance.to_csv(variance_path,index=False)
    effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"});logs += [log_entry("rendering","PCA 得分图已生成","已输出样本得分、特征载荷与解释方差表。"),log_entry("completion","运行成功完成","结果可用于检查主要变异方向；生物学解释需结合实验分组。")]
    duration=int((perf_counter()-started)*1000);artifacts=images+[artifact(score_path,"table","样本得分","text/csv"),artifact(loading_path,"table","特征载荷","text/csv"),artifact(variance_path,"table","解释方差","text/csv"),artifact(effective,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="PCA 样本得分图",input_summary={"name":source.name,"rows":matrix.shape[0],"columns":matrix.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"pca.png"},{"id":"data","label":"得分","kind":"table","artifact":score_path.name,"table":dataframe_preview(score_frame)}],summary=f"PCA 使用 {samples.shape[0]} 个样本和 {samples.shape[1]} 个特征；PC1 与 PC2 共解释 {pc1+pc2:.2f}% 的方差。",facts=[{"label":"样本数","value":str(samples.shape[0])},{"label":"有效特征","value":str(samples.shape[1])},{"label":"PC1","value":f"{pc1:.2f}%"},{"label":"PC2","value":f"{pc2:.2f}%"},{"label":"缩放","value":scaling}],logs=logs,started_at=started_at,duration_ms=duration,extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
