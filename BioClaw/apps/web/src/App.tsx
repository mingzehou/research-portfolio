import { useCallback, useEffect, useState } from 'react';
import { ArrowUpRight, SquaresFour, ChatCircleText, Cube, BookOpen, ClockCounterClockwise, Plus, X, WarningCircle, Info, ArrowClockwise } from '@phosphor-icons/react';
import { api } from './api';
import { Home, About } from './components/Home';
import { Workbench } from './components/Workbench';
import { SkillLibrary } from './components/SkillLibrary';
import { Knowledge } from './components/Knowledge';
import { Results } from './components/Results';
import type { Health, Session, Skill, Workspace, Run } from './types';

const empty:Workspace={files:[],plans:[],runs:[],documents:[],messages:[]};
const routes=['home','workbench','skills','knowledge','history','about'];
function currentRoute(){const value=location.hash.slice(1)||'home';return routes.includes(value)?value:'missing';}

export default function App(){
  const [route,setRoute]=useState(currentRoute);
  const [skills,setSkills]=useState<Skill[]>([]);
  const [health,setHealth]=useState<Health|null>(null);
  const [sessions,setSessions]=useState<Session[]>([]);
  const [session,setSession]=useState('');
  const [workspace,setWorkspace]=useState<Workspace>(empty);
  const [selectedSkill,setSelectedSkill]=useState('');
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [ready,setReady]=useState(false);
  useEffect(()=>{function update(){setRoute(currentRoute());window.scrollTo(0,0);}window.addEventListener('hashchange',update);return()=>window.removeEventListener('hashchange',update);},[]);
  const loadSkills=useCallback(async()=>{setSkills((await api<{items:Skill[]}>('/skills')).items);},[]);
  const refresh=useCallback(async()=>{if(session)setWorkspace(await api<Workspace>('/workspace?session='+session));},[session]);
  const initialize=useCallback(async()=>{
    setError('');setReady(false);
    try{const [h,s,sk]=await Promise.all([api<Health>('/health'),api<{items:Session[]}>('/sessions'),api<{items:Skill[]}>('/skills')]);setHealth(h);setSessions(s.items);setSkills(sk.items);setSession(s.items[0]?.id||'');}
    catch(e){setError(e instanceof Error?e.message:'服务暂时不可用。');}
    finally{setReady(true);}
  },[]);
  useEffect(()=>{void initialize();},[initialize]);
  useEffect(()=>{let active=true;setWorkspace(empty);if(session)api<Workspace>('/workspace?session='+session).then(data=>{if(active)setWorkspace(data);}).catch(e=>{if(active)setError(String(e));});return()=>{active=false;};},[session]);
  function perform(fn:()=>Promise<void>){if(busy)return;setBusy(true);setError('');void fn().catch(e=>setError(e instanceof Error?e.message:'操作失败，请重试。')).finally(()=>setBusy(false));}
  function createSession(){perform(async()=>{const s=await api<Session>('/sessions',{title:`研究任务 ${sessions.length+1}`});setSessions([s,...sessions]);setSession(s.id);location.hash='workbench';});}
  function select(slug:string){setSelectedSkill(slug);location.hash='workbench';}
  function rerun(run:Run){perform(async()=>{await api('/rerun',{session,runId:run.id});await refresh();location.hash='workbench';});}
  const isLanding=route==='home'||route==='about'||route==='missing';
  return <div className={isLanding?'site-shell':'app-shell'}>
    <a href="#main-content" className="skip-link" onClick={e=>{e.preventDefault();const main=document.querySelector<HTMLElement>('main');if(main){main.tabIndex=-1;main.focus();}}}>跳到主要内容</a>
    <header className="site-header"><a href="#home" className="brand"><img src="/brand/bioclaw-mark.png" alt=""/><span>BioClaw</span></a><nav aria-label="主导航"><a className={route==='home'?'active':''} href="#home">项目概览</a><a className={route==='workbench'?'active':''} href="#workbench">工作台</a><a className={route==='skills'?'active':''} href="#skills">Skill 目录</a><a className={route==='about'?'active':''} href="#about">关于项目</a></nav><a className="header-external" href="https://bio.plantclaw.cn" target="_blank" rel="noreferrer">产品官网 <ArrowUpRight size={17}/></a></header>
    {error&&<div className="error-banner" role="alert"><WarningCircle size={21}/><span>{error}</span>{!health&&<button onClick={()=>void initialize()}><ArrowClockwise/>重新连接</button>}<button className="icon-button" aria-label="关闭提示" onClick={()=>setError('')}><X/></button></div>}
    {isLanding?(route==='home'?<Home/>:route==='about'?<About/>:<main className="empty-state"><h1>页面不存在</h1><a className="button primary" href="#home">返回项目概览</a></main>):<div className="app-body"><aside className="app-sidebar"><button className="button new-session" disabled={busy||!health} onClick={createSession}><Plus/>新建研究任务</button><nav aria-label="工作空间导航">{[['workbench','工作台',ChatCircleText],['skills','技能目录',Cube],['knowledge','知识库',BookOpen],['history','运行记录',ClockCounterClockwise]].map(([id,label,Icon])=>{const Glyph=Icon as typeof Cube;return <a className={route===id?'active':''} key={id as string} href={'#'+id}><Glyph size={20}/>{label as string}{id==='history'&&workspace.runs.length>0&&<span>{workspace.runs.length}</span>}</a>;})}</nav><div className="session-list"><h2>研究会话</h2>{sessions.map(s=><button disabled={busy} className={session===s.id?'active':''} key={s.id} onClick={()=>setSession(s.id)}><SquaresFour size={16}/><span>{s.title}</span></button>)}</div><div className="sidebar-footer"><ShieldStatus connected={!!health}/><span>文件 · 知识 · 执行记录</span><a href="#about"><Info size={16}/>工程说明</a></div></aside>
      <div className="app-content" id="main-content">{!ready?<main className="loading-state" aria-busy="true"><div/><div/><div/><p>正在准备工作空间…</p></main>:!health?<main className="empty-state"><WarningCircle size={36}/><h1>本地服务尚未连接</h1><p>请在项目目录运行 npm run dev 或 npm start。</p><button className="button primary" onClick={()=>void initialize()}>重新连接</button></main>:route==='workbench'?<Workbench key={session} session={session} workspace={workspace} skills={skills} health={health} busy={busy} selectedSkill={selectedSkill} setSelectedSkill={setSelectedSkill} perform={perform} refresh={refresh} rerun={rerun}/>:route==='skills'?<SkillLibrary skills={skills} busy={busy} perform={perform} reload={loadSkills} select={select}/>:route==='knowledge'?<Knowledge key={session} session={session} workspace={workspace} health={health} busy={busy} perform={perform} refresh={refresh}/>:<main className="content-page history-page"><span className="eyebrow">Execution History</span><h1>每次运行，都有记录。</h1><p className="lead">检查输入、参数和结果，以相同配置创建新的待确认计划。</p>{workspace.runs.length?workspace.runs.map(run=><Results key={run.id} run={run} rerun={rerun} busy={busy}/>):<div className="empty-state"><ClockCounterClockwise size={40}/><h2>还没有运行记录</h2><p>完成一次分析后，参数、结果与日志会保存在这里。</p><a className="button primary" href="#workbench">进入工作台</a></div>}</main>}</div>
    </div>}
  </div>;
}

function ShieldStatus({connected}:{connected:boolean}){return <strong><span className={'status-dot '+(connected?'online':'')}/>{connected?'本地服务已连接':'本地服务未连接'}</strong>;}
