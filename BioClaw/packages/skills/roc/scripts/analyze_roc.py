#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score,precision_recall_curve,roc_auc_score,roc_curve
from bioclaw_skill_sdk import artifact,dataframe_preview,finish_axes,finish_result,load_table,log_entry,numeric_series,resolve_column,resolve_palette,save_figure,setup_theme,write_json

SKILL_ID,VERSION="bioclaw.roc","1.0.0"
DEFAULTS={"label_col":"auto","score_col":"auto","model_col":"auto","positive_label":None,"palette":"bioclaw","title":None,"width":11,"height":5,"font_scale":.95,"dpi":300,"show_legend":True,"show_grid":True}

def positive_value(series:pd.Series,requested):
    values=list(pd.unique(series.astype(str)));lookup={v.lower():v for v in values}
    if requested is not None and str(requested) in values:return str(requested)
    for candidate in ("1","true","case","positive","yes","disease"):
        if candidate in lookup:return lookup[candidate]
    if len(values)==2:return sorted(values)[-1]
    raise ValueError(f"Expected two label values, found: {values}")

def run(params_path:Path,output_dir:Path)->dict:
    started_at,started=datetime.now(timezone.utc).isoformat(),perf_counter();params=DEFAULTS|json.loads(params_path.read_text(encoding="utf-8-sig"));output_dir.mkdir(parents=True,exist_ok=True);source=Path(params["input_path"]).resolve(strict=True);warnings=[];logs=[log_entry("initialization","运行已开始",f"已载入 ROC Skill v{VERSION}。")]
    frame,profile=load_table(source,params,warnings);label=resolve_column(frame,params["label_col"],{"label","class","truth","outcome","status","target","真实标签","结局"});score=resolve_column(frame,params["score_col"],{"score","probability","prob","prediction","risk","预测分数","概率"});model=resolve_column(frame,params["model_col"],{"model","method","classifier","marker","模型","方法"},required=False)
    data=pd.DataFrame({"label":frame[label].astype(str),"score":numeric_series(frame,score),"model":frame[model].astype(str) if model else "Model"}).dropna(subset=["score"]);positive=positive_value(data.label,params["positive_label"]);data["target"]=(data.label==positive).astype(int)
    models=list(data.model.unique());colors=resolve_palette(params["palette"],len(models));metrics=[];curves=[];setup_theme(params["font_scale"]);fig,(ax1,ax2)=plt.subplots(1,2,figsize=(float(params["width"]),float(params["height"])))
    for color,name in zip(colors,models):
        part=data[data.model==name];y=part.target.to_numpy();scores=part.score.to_numpy()
        if len(set(y))<2:raise ValueError(f"Model '{name}' does not contain both positive and negative samples")
        fpr,tpr,rt=roc_curve(y,scores);precision,recall,pt=precision_recall_curve(y,scores);auc=float(roc_auc_score(y,scores));ap=float(average_precision_score(y,scores));best=int((tpr-fpr).argmax());metrics.append({"model":name,"n":len(part),"positives":int(y.sum()),"negatives":int((1-y).sum()),"roc_auc":auc,"average_precision":ap,"youden_threshold":float(rt[best]),"sensitivity":float(tpr[best]),"specificity":float(1-fpr[best])});ax1.plot(fpr,tpr,color=color,lw=2.2,label=f"{name} (AUC={auc:.3f})");ax2.plot(recall,precision,color=color,lw=2.2,label=f"{name} (AP={ap:.3f})");curves += [{"model":name,"curve":"ROC","x":float(x),"y":float(yv)} for x,yv in zip(fpr,tpr)]+[{"model":name,"curve":"PR","x":float(x),"y":float(yv)} for x,yv in zip(recall,precision)]
    ax1.plot([0,1],[0,1],ls="--",color="#9aa6b7",lw=1);finish_axes(ax1,title="ROC curve",x_label="False positive rate",y_label="True positive rate",show_grid=params["show_grid"]);ax1.set(xlim=(0,1),ylim=(0,1.02));prevalence=float(data.drop_duplicates().target.mean());ax2.axhline(prevalence,ls="--",color="#9aa6b7",lw=1);finish_axes(ax2,title="Precision-recall curve",x_label="Recall",y_label="Precision",show_grid=params["show_grid"]);ax2.set(xlim=(0,1),ylim=(0,1.02));fig.suptitle(params["title"] or "Binary prediction performance",fontweight="bold",fontsize=15)
    if params["show_legend"]:ax1.legend(frameon=False,fontsize=8,loc="lower right");ax2.legend(frameon=False,fontsize=8,loc="lower left")
    fig.tight_layout();images=save_figure(fig,output_dir,"roc_pr",params["dpi"]);metrics_frame=pd.DataFrame(metrics);metrics_path=output_dir/"model_metrics.csv";metrics_frame.to_csv(metrics_path,index=False);curve_path=output_dir/"curve_coordinates.csv";pd.DataFrame(curves).to_csv(curve_path,index=False);effective=output_dir/"params.json";write_json(effective,{k:v for k,v in params.items() if k!="input_path"}|{"resolved_positive_label":positive});best=max(metrics,key=lambda x:x["roc_auc"])
    logs += [log_entry("labeling","二分类标签已确认",f"阳性标签为 '{positive}'，共比较 {len(models)} 个模型。"),log_entry("evaluation","模型指标已计算",f"最高 ROC AUC 为 {best['roc_auc']:.3f}（{best['model']}）。"),log_entry("completion","运行成功完成","ROC、PR、阈值和结构化结果均已保存。")]
    artifacts=images+[artifact(metrics_path,"table","模型性能指标","text/csv"),artifact(curve_path,"table","曲线坐标","text/csv"),artifact(effective,"parameters","有效参数","application/json")]
    return finish_result(output_dir=output_dir,skill_id=SKILL_ID,version=VERSION,title="ROC 与 PR 曲线",input_summary={"name":source.name,"rows":len(frame),"columns":frame.shape[1]},parameters={k:v for k,v in params.items() if k!="input_path"}|{"resolved_positive_label":positive},warnings=warnings,artifacts=artifacts,views=[{"id":"preview","label":"预览","kind":"image","artifact":"roc_pr.png"},{"id":"data","label":"指标","kind":"table","artifact":metrics_path.name,"table":dataframe_preview(metrics_frame)}],summary=f"比较了 {len(models)} 个模型；{best['model']} 的 ROC AUC 最高（{best['roc_auc']:.3f}）。",facts=[{"label":"阳性标签","value":positive},{"label":"模型数","value":str(len(models))},{"label":"最佳模型","value":best["model"]},{"label":"最高 AUC","value":f"{best['roc_auc']:.3f}"}],logs=logs,started_at=started_at,duration_ms=int((perf_counter()-started)*1000),extra={"inputProfile":profile})

def main()->int:
    p=argparse.ArgumentParser();p.add_argument("--params",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    try:r=run(a.params.resolve(strict=True),a.output_dir.resolve());print(json.dumps({"status":r["status"],"artifacts":len(r["artifacts"])}));return 0
    except Exception as e:print(json.dumps({"status":"failed","error":str(e)},ensure_ascii=False),file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())

