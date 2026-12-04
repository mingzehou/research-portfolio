import { useEffect, useState } from 'react';
import { ArrowUp, Paperclip, FileCsv, ShieldCheck, Play, Check, ChatCircleText, FlowArrow, Cube, FolderOpen } from '@phosphor-icons/react';
import { api } from '../api';
import type { Health, Plan, Run, Skill, Workspace, WorkspaceFile } from '../types';
import { Results } from './Results';

type Props = { session: string; workspace: Workspace; skills: Skill[]; health: Health | null; busy: boolean;
  selectedSkill: string; setSelectedSkill: (slug: string) => void;
  perform: (fn: () => Promise<void>) => void; refresh: () => Promise<void>; rerun: (run: Run) => void };

export function Workbench({ session,workspace,skills,health,busy,selectedSkill,setSelectedSkill,perform,refresh,rerun }: Props) {
  const [mode,setMode]=useState('auto');
  const [goal,setGoal]=useState('');
  const [fileId,setFileId]=useState('');
  const [approved,setApproved]=useState(false);
  const [useModel,setUseModel]=useState(false);
  const [documents,setDocuments]=useState<string[]>([]);
  const [skillChain,setSkillChain]=useState<string[]>(['tablecheck','heatmap']);
  const [scale,setScale]=useState('row');
  const [pThreshold,setPThreshold]=useState('0.05');
  const [fcThreshold,setFcThreshold]=useState('1');
  const plan=workspace.plans.find(p=>p.status==='pending');
  const run=workspace.runs[0];
  const enabled=skills.filter(s=>s.installed&&s.enabled);
  useEffect(()=>{setFileId('');setGoal('');setApproved(false);setDocuments([]);},[session]);
  useEffect(()=>{setApproved(false);},[plan?.id]);
  useEffect(()=>{if(selectedSkill)setMode('skill');},[selectedSkill]);
  const chosen=selectedSkill||'heatmap';
  const parameters=mode==='skill'?(chosen==='heatmap'?{scale,max_rows:30}:chosen==='volcano'?{p_threshold:Number(pThreshold),fc_threshold:Number(fcThreshold)}:{}):undefined;
  const toggleChain=(slug:string,checked:boolean)=>setSkillChain(current=>checked?[...current,slug]:current.filter(item=>item!==slug));

  function example(slug:string){perform(async()=>{
    const file=await api<WorkspaceFile>('/examples',{session,slug});await refresh();setFileId(file.id);
    setSelectedSkill(slug);setMode('skill');setGoal(slug==='heatmap'?'对表达矩阵逐行标准化并绘制热图':slug==='volcano'?'按 log2FC 和显著性阈值绘制火山图':'检查表格缺失值、重复标识和数据类型');
  });}
  function submit(){perform(async()=>{
    if(mode==='chat') await api('/chat',{session,goal,documentIds:documents,useModel});
    else await api<Plan>('/plans',{session,goal,mode,fileIds:fileId?[fileId]:[],slug:chosen,parameters,useModel,skillChain:mode==='compose'?skillChain:undefined});
    await refresh();setGoal('');
  });}
  function execute(){if(plan)perform(async()=>{
    await api('/execute',{session,planId:plan.id,digest:plan.digest,approvedFiles:plan.files.map(f=>f.id),approved});await refresh();
  });}
  function upload(file:File){perform(async()=>{
    if(file.size>4*1024*1024)throw new Error('文件大小上限为 4 MB。');
    const result=await api<WorkspaceFile>('/files',{session,name:file.name,content:await file.text()});await refresh();setFileId(result.id);
  });}

  return <div className="workbench-layout">
    <main className="workspace-main">
      <div className="workspace-heading"><div><span className="eyebrow">Research Workspace</span><h1>今天，想研究什么？</h1><p>明确目标，确认计划，让分析过程有迹可循。</p></div><span className="local-status"><ShieldCheck size={16}/>本地工作空间</span></div>
      <div className="mode-tabs" aria-label="工作模式">{[['chat','智能对话',ChatCircleText],['auto','自动分析',FlowArrow],['skill','指定 Skill',Cube],['compose','组合 Skills',FlowArrow]].map(([id,label,Icon])=>{const Glyph=Icon as typeof Cube;return <button key={id as string} aria-pressed={mode===id} className={mode===id?'active':''} onClick={()=>setMode(id as string)}><Glyph size={18}/>{label as string}</button>;})}</div>
      <div className="composer">
        <label className="sr-only" htmlFor="goal">研究目标</label><textarea id="goal" value={goal} maxLength={4000} onChange={e=>setGoal(e.target.value)} placeholder={mode==='chat'?'询问方法、数据要求或当前知识库中的研究内容…':'例如：检查这份表达矩阵，并说明缺失值与重复标识…'} onKeyDown={e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!busy){e.preventDefault();submit();}}}/>
        {mode==='skill'&&<div className="parameter-row"><label>分析技能<select value={chosen} onChange={e=>setSelectedSkill(e.target.value)}>{enabled.map(s=><option value={s.slug} key={s.slug}>{s.name}</option>)}</select></label>{chosen==='heatmap'&&<label>标准化<select value={scale} onChange={e=>setScale(e.target.value)}><option value="row">逐行 Z-score</option><option value="none">原始数值</option></select></label>}{chosen==='volcano'&&<><label>显著性阈值<input type="number" min="0.000001" max="1" step="0.01" value={pThreshold} onChange={e=>setPThreshold(e.target.value)}/></label><label>|log2FC| 阈值<input type="number" min="0.01" max="100" step="0.5" value={fcThreshold} onChange={e=>setFcThreshold(e.target.value)}/></label></>}</div>}
        {mode==='compose'&&<div className="parameter-row compose-skills"><strong>按执行顺序选择 Skill</strong>{enabled.filter(s=>s.executable).map(s=><label className="check-label" key={s.slug}><input type="checkbox" checked={skillChain.includes(s.slug)} onChange={e=>toggleChain(s.slug,e.target.checked)}/>{s.name}</label>)}<small>每个 Skill 读取同一份已确认输入，结果分别保存到运行记录。</small></div>}
        <div className="composer-toolbar"><label className="upload-button"><Paperclip size={18}/><span>添加文件</span><input type="file" accept=".csv,.tsv,.txt" onChange={e=>{if(e.target.files?.[0])upload(e.target.files[0]);e.target.value='';}}/></label><label className="check-label model-toggle"><input type="checkbox" disabled={!health?.model} checked={useModel} onChange={e=>setUseModel(e.target.checked)}/>{health?.model?'使用模型服务':'本地模式'}</label><button className="button primary" disabled={busy||!goal.trim()||!session||(mode==='compose'&&skillChain.length<2)} onClick={submit}>{busy?'处理中…':mode==='chat'?'发送':'生成计划'}<ArrowUp size={17}/></button></div>
      </div>
      {!plan&&!run&&workspace.messages.length===0&&<section className="starter-section"><h2>从一个示例开始</h2><div className="starter-grid">{[['tablecheck','检查数据质量','缺失值、重复标识与列类型'],['heatmap','绘制表达热图','样本与基因表达模式'],['volcano','查看差异特征','倍数变化与显著性分类']].map(([slug,title,body])=><button className="starter" key={slug} disabled={busy} onClick={()=>example(slug)}><img src={`/previews/${slug}.png`} alt=""/><span><strong>{title}</strong><small>{body}</small></span><ArrowUp size={17}/></button>)}</div><p className="subtle">示例数据可直接运行，也可以选择自己的 CSV 或 TSV 文件。</p></section>}
      {plan&&<section className="plan-panel"><div className="plan-heading"><span className="pill">待确认</span><h2>运行计划</h2><small>{plan.engine==='model'?'模型路由':'本地路由'}</small></div><p className="plan-goal">{plan.goal}</p><div className="plan-steps"><div><span>1</span><section><strong>输入文件</strong><p>{plan.files.map(f=>f.name).join('、')}</p></section><Check size={18}/></div><div><span>2</span><section><strong>{(plan.pipeline?.length ?? 0)>1?'Skill 组合工作流':plan.skillName}</strong><p>{plan.reason}</p>{plan.pipeline?.map((item,index)=><code key={item.slug}>{index+1}. {item.name} · v{item.version}{Object.keys(item.parameters).length?` · ${Object.entries(item.parameters).map(([k,v])=>`${k}=${v}`).join(', ')}`:''}</code>)}</section><small>{plan.pipeline?.length||1} 步</small></div><div><span>3</span><section><strong>保存分析结果</strong><p>各 Skill 的产物、参数与状态写入同一运行记录。</p></section></div></div>
        {plan.routing && (plan.routing.candidates?.length ?? 0)>0&&<details className="route-explanation"><summary>查看路由依据</summary><p>方法：{plan.routing.method}；命中：{plan.routing.candidates?.filter(item=>item.matched_terms?.length).map(item=>`${item.name}（${item.matched_terms.slice(0,4).join('、')}）`).join('；')||'用户指定 Skill'}</p></details>}
        <div className="permission-box"><ShieldCheck size={22}/><div><strong>本次权限范围</strong><p>仅使用计划内已选择的文件；写入本地任务结果。</p><label className="check-label"><input type="checkbox" checked={approved} onChange={e=>setApproved(e.target.checked)}/>我已检查文件、参数与权限，同意执行此计划</label></div></div>
        {!plan.executable&&<p className="inline-note">此 Skill 的本地执行适配器尚未配置。可选择表格检查、热图或火山图完成分析。</p>}
        <div className="plan-footer"><span>计划指纹 <code>{plan.digest.slice(0,16)}</code></span><button className="button primary" disabled={busy||!approved||!plan.executable} onClick={execute}><Play weight="fill"/>{busy?'正在执行…':'确认并执行'}</button></div>
      </section>}
      {run&&<Results run={run} rerun={rerun} busy={busy}/>}
      {workspace.messages.some(m=>m.role==='assistant')&&<section className="conversation"><h2>会话记录</h2>{workspace.messages.slice(-10).map((message,i)=><article key={i} className={'message '+message.role}><strong>{message.role==='assistant'?'BioClaw':'研究目标'}</strong><p>{message.content}</p></article>)}</section>}
    </main>
    <aside className="context-panel"><div className="context-title"><FolderOpen size={20}/><h2>研究上下文</h2></div><section><h3>输入文件 <span>{workspace.files.length}</span></h3>{workspace.files.length===0?<div className="context-empty"><FileCsv size={30}/><p>添加表格文件，<br/>或使用左侧示例。</p></div>:workspace.files.map(file=><label className={'file-item '+(fileId===file.id?'selected':'')} key={file.id}><input type="radio" name="inputFile" checked={fileId===file.id} onChange={()=>setFileId(file.id)}/><FileCsv size={22}/><span>{file.name}<small>SHA-256 · {file.sha256.slice(0,10)}</small></span></label>)}</section><section><h3>会话知识库 <span>{workspace.documents.length}</span></h3>{workspace.documents.length===0?<p className="context-note">添加方法说明或研究笔记，在对话中引用相关资料。</p>:workspace.documents.map(doc=><label className="check-label knowledge-check" key={doc.id}><input type="checkbox" checked={documents.includes(doc.id)} onChange={e=>setDocuments(e.target.checked?[...documents,doc.id]:documents.filter(id=>id!==doc.id))}/>{doc.name}</label>)}<a className="text-link" href="#knowledge">管理知识库 →</a></section><div className="context-bottom"><ShieldCheck size={22}/><p>附件仅在授权计划中参与分析。模型对话使用所选知识片段。</p></div></aside>
  </div>;
}
