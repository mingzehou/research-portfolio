import { useMemo, useState } from 'react';
import { ClockCounterClockwise, MagnifyingGlass } from '@phosphor-icons/react';
import { download } from '../api';
import { Results } from './Results';
import type { Run } from '../types';

type Filter = 'all' | 'completed' | 'failed';

export function History({ runs, rerun, busy }: { runs: Run[]; rerun: (run: Run) => void; busy: boolean }) {
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState<Filter>('all');
  const filtered = useMemo(() => {
    const term = query.trim().toLocaleLowerCase();
    return runs.filter(run => {
      const matchesFilter = filter === 'all' || (filter === 'completed' ? run.status === 'completed' : run.status !== 'completed');
      const matchesQuery = !term || [run.plan.skillName, run.plan.goal, run.summary.message, run.id].some(value => value?.toLocaleLowerCase().includes(term));
      return matchesFilter && matchesQuery;
    });
  }, [runs, query, filter]);

  function exportIndex() {
    const entries = filtered.map(({ id, created, status, plan, artifacts }) => ({
      id, created, status, goal: plan.goal, skill: plan.skillName,
      version: plan.version, parameters: plan.parameters, planDigest: plan.digest,
      inputs: plan.files.map(({ name, sha256 }) => ({ name, sha256 })),
      outputs: artifacts.map(({ name }) => name),
    }));
    download('bioclaw-run-index.json', JSON.stringify(entries, null, 2));
  }

  return <main className="content-page history-page">
    <h1>运行记录</h1>
    <p className="lead">按分析名称、研究目标或记录编号查找运行结果。</p>
    <div className="history-toolbar">
      <label className="search-field"><MagnifyingGlass size={18}/><input aria-label="搜索运行记录" placeholder="搜索分析、目标或记录编号" value={query} onChange={event => setQuery(event.target.value)}/></label>
      <div className="history-filters" role="group" aria-label="运行状态筛选">
        {([['all', '全部'], ['completed', '已完成'], ['failed', '未完成']] as const).map(([value, label]) => <button key={value} className={filter === value ? 'active' : ''} aria-pressed={filter === value} onClick={() => setFilter(value)}>{label}<span>{value === 'all' ? runs.length : runs.filter(run => value === 'completed' ? run.status === 'completed' : run.status !== 'completed').length}</span></button>)}
      </div>
    </div>
    <button className="button secondary compact" disabled={!filtered.length} onClick={exportIndex}>
      导出当前清单（{filtered.length}）
    </button>
    {filtered.length ? filtered.map(run => <Results key={run.id} run={run} rerun={rerun} busy={busy}/>) : <div className="empty-state"><ClockCounterClockwise size={40}/><h2>{runs.length ? '没有匹配的运行记录' : '还没有运行记录'}</h2><p>{runs.length ? '试试其他关键词或状态。' : '完成一次分析后，参数、结果与日志会保存在这里。'}</p>{!runs.length && <a className="button primary" href="#workbench">进入工作台</a>}</div>}
  </main>;
}
