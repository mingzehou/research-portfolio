import { DownloadSimple, ArrowClockwise, CheckCircle, WarningCircle } from '@phosphor-icons/react';
import { download, date } from '../api';
import type { Run } from '../types';

export function Results({ run, rerun, busy }: { run: Run; rerun: (run: Run) => void; busy: boolean }) {
  const chart = run.artifacts.find(a => a.type === 'image/svg+xml');
  return <article className="result-panel">
    <div className="result-title"><span className={run.status === 'completed' ? 'success-label' : 'error-label'}>{run.status === 'completed' ? <CheckCircle weight="fill"/> : <WarningCircle/>}{run.status === 'completed' ? '分析完成' : '执行未完成'}</span><small>{date(run.created)}</small></div>
    <h3>{run.plan.skillName}</h3><p>{run.summary.message || run.error}</p>
    {run.status === 'completed' && <div className="result-stats"><span><b>{run.summary.rows}</b> 数据行</span><span><b>{run.summary.columns}</b> 数据列</span><span><b>{run.summary.missing}</b> 缺失值</span></div>}
    {chart && <img className="result-chart" src={'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(chart.content)} alt={run.plan.skillName+'分析结果'}/>}
    <div className="artifact-actions">{run.artifacts.map(a=><button className="button compact secondary" key={a.name} onClick={()=>download(a.name,a.content,a.type)}><DownloadSimple/>{a.name}</button>)}<button className="button compact ghost" onClick={()=>download(`run-${run.id.slice(0,8)}.json`,JSON.stringify(run,null,2))}>导出记录</button><button className="button compact ghost" disabled={busy} onClick={()=>rerun(run)}><ArrowClockwise/>重跑计划</button></div>
    <details><summary>运行日志与参数</summary><pre>{JSON.stringify(run.plan.parameters,null,2)}</pre>{run.logs.map((log,i)=><p className="log-line" key={i}><time>{date(log.at)}</time>{log.message}</p>)}<p className="fingerprint">计划 SHA-256 · {run.plan.digest}</p></details>
  </article>;
}
