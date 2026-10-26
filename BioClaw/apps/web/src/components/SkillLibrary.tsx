import { useEffect, useRef, useState } from 'react';
import { MagnifyingGlass, X, ArrowUpRight, Package, ShieldCheck, DownloadSimple, Check } from '@phosphor-icons/react';
import { api } from '../api';
import type { Skill } from '../types';

type Props = { skills: Skill[]; busy: boolean; perform: (fn: () => Promise<void>) => void; reload: () => Promise<void>; select: (slug: string) => void };
export function SkillLibrary({ skills, busy, perform, reload, select }: Props) {
  const [query,setQuery]=useState('');
  const [category,setCategory]=useState('全部');
  const [installed,setInstalled]=useState(false);
  const [selected,setSelected]=useState<string|null>(null);
  const [importing,setImporting]=useState(false);
  const [zip,setZip]=useState<File|null>(null);
  const [sha,setSha]=useState('');
  const [detailError,setDetailError]=useState('');
  const dialog=useRef<HTMLDialogElement>(null);
  const selectedSkill=skills.find(s=>s.slug===selected);
  const categories=['全部',...new Set(skills.map(s=>s.category))];
  const filtered=skills.filter(s=>(category==='全部'||s.category===category)&&(!installed||s.installed)&&[s.name,s.description,s.slug,...s.tags].join(' ').toLowerCase().includes(query.toLowerCase()));
  useEffect(()=>{ if(selected||importing) dialog.current?.showModal(); else dialog.current?.close(); },[selected,importing]);
  function close(){setSelected(null);setImporting(false);setDetailError('');}
  function state(slug:string,action:string){perform(async()=>{setDetailError('');try{await api('/skills/state',{slug,action});await reload();}catch(error){setDetailError(error instanceof Error?error.message:'操作失败，请重试。');throw error;}});}
  function importPackage(){perform(async()=>{
    setDetailError('');
    try{
    if(!zip) throw new Error('请选择一个 ZIP 包。');
    if(!/^[a-f0-9]{64}$/i.test(sha)) throw new Error('请输入完整的 SHA-256 校验值。');
    const bytes=new Uint8Array(await zip.arrayBuffer());
    if(bytes.length>15*1024*1024) throw new Error('ZIP 大小上限为 15 MB。');
    let binary='';for(let i=0;i<bytes.length;i+=8192) binary+=String.fromCharCode(...bytes.subarray(i,i+8192));
    await api('/skills/import',{content:btoa(binary),sha256:sha});await reload();close();setZip(null);setSha('');
    }catch(error){setDetailError(error instanceof Error?error.message:'导入失败，请重试。');throw error;}
  });}
  return <main className="content-page library-page">
    <div className="page-title"><div><span className="eyebrow">Skill Library</span><h1>为研究，找到合适的工具。</h1><p>浏览数据协议、示例与权限，在工作台中组织分析任务。</p></div><button className="button secondary" onClick={()=>setImporting(true)}><Package/>导入 Skill</button></div>
    <div className="library-toolbar"><label className="search-field"><MagnifyingGlass/><input aria-label="搜索技能" placeholder="搜索技能、分析类型或关键词" value={query} onChange={e=>setQuery(e.target.value)}/></label><label className="check-label"><input type="checkbox" checked={installed} onChange={e=>setInstalled(e.target.checked)}/>仅看已安装</label><span>{filtered.length} 个 Skill</span></div>
    <div className="catalog-layout"><aside className="category-list" aria-label="技能分类">{categories.map(c=><button aria-pressed={c===category} className={c===category?'active':''} onClick={()=>setCategory(c)} key={c}>{c}<span>{c==='全部'?skills.length:skills.filter(s=>s.category===c).length}</span></button>)}</aside>
      <div className="skills-grid">{filtered.length===0?<div className="empty-state"><MagnifyingGlass size={32}/><h3>没有匹配的 Skill</h3><p>试试其他关键词或分类。</p><button className="button secondary" onClick={()=>{setQuery('');setCategory('全部');setInstalled(false);}}>重置筛选</button></div>:filtered.map(skill=><button className="skill-card" key={skill.slug} onClick={()=>setSelected(skill.slug)}>
        <div className="skill-preview">{skill.preview?<img src={skill.preview} alt={skill.name+'预览'} loading="lazy"/>:<Package size={46}/>}</div>
        <div className="skill-card-body"><div className="skill-meta"><span>{skill.category}</span>{skill.installed&&<span className="installed-mark"><Check size={12}/>已安装</span>}</div><h3>{skill.name}<ArrowUpRight size={18}/></h3><p>{skill.description}</p><div className="skill-card-footer"><span>{skill.tags.slice(0,2).join(' · ')}</span><span>v{skill.version}</span></div></div>
      </button>)}</div>
    </div>
    <dialog ref={dialog} className="skill-dialog" onCancel={close} onClick={event=>{if(event.target===dialog.current)close();}}>
      <button className="icon-button dialog-close" aria-label="关闭详情" onClick={close}><X/></button>
      {detailError&&<p className="inline-note" role="alert">{detailError}</p>}
      {selectedSkill&&<><div className="detail-heading"><span className="eyebrow">{selectedSkill.category}</span><h2>{selectedSkill.name}</h2><p>{selectedSkill.description}</p></div>{selectedSkill.preview&&<img className="detail-preview" src={selectedSkill.preview} alt={selectedSkill.name+'预览'}/>}
        <div className="detail-columns"><section><h3>输入数据</h3><p>{selectedSkill.inputContract.guide?.description||'请参阅 Skill 清单。'}</p><div className="tag-list">{selectedSkill.inputFormats.slice(0,8).map(f=><span key={f}>{f}</span>)}</div>{selectedSkill.inputContract.examples?.map(ex=><a className="example-link" key={ex.path} href={`/examples/${selectedSkill.slug}-${ex.path.split('/').pop()}`} download><DownloadSimple/>{ex.label}</a>)}</section><section><h3><ShieldCheck/> 权限范围</h3><p>网络：{selectedSkill.permissions.network?'需要':'无需'}</p><p>读取：{selectedSkill.permissions.filesystem?.read?.join(', ')||'无'}</p><p>写入：{selectedSkill.permissions.filesystem?.write?.join(', ')||'无'}</p><p>执行状态：{selectedSkill.executable?'本地适配器可用':'目录管理与计划编排'}</p></section></div>
        <details><summary>运行依赖</summary><p>{selectedSkill.dependencies.runtime?.name} {selectedSkill.dependencies.runtime?.version}</p><div className="tag-list">{selectedSkill.dependencies.packages?.map(pkg=><span key={pkg.name}>{pkg.name} {pkg.version}</span>)}</div></details>
        <details><summary>协议与内容指纹</summary><pre>{JSON.stringify({version:selectedSkill.version,actions:selectedSkill.actions,permissions:selectedSkill.permissions,sha256:selectedSkill.localSha256},null,2)}</pre></details>
        <div className="dialog-actions">{!selectedSkill.installed?<button className="button primary" disabled={busy} onClick={()=>state(selectedSkill.slug,'install')}>安装 Skill</button>:<><button className="button secondary" disabled={busy} onClick={()=>state(selectedSkill.slug,selectedSkill.enabled?'disable':'enable')}>{selectedSkill.enabled?'停用':'启用'}</button><button className="button ghost" disabled={busy} onClick={()=>state(selectedSkill.slug,'update')}>校验并更新</button><button className="button ghost danger" disabled={busy} onClick={()=>state(selectedSkill.slug,'uninstall')}>卸载</button></>}{selectedSkill.enabled&&<button className="button primary" onClick={()=>{select(selectedSkill.slug);close();}}>在工作台使用 <ArrowUpRight/></button>}</div>
      </>}
      {importing&&<div className="import-form"><Package size={32}/><h2>导入 Skill 包</h2><p>包内包含 manifest.json 和 SKILL.md；安装完成后默认为停用状态。</p><label>ZIP 文件<input type="file" accept=".zip" onChange={e=>setZip(e.target.files?.[0]||null)}/></label><label>SHA-256 校验值<input value={sha} onChange={e=>setSha(e.target.value.trim())} placeholder="填写发布者提供的包校验值"/></label><button className="button primary" disabled={busy} onClick={importPackage}>校验并安装</button></div>}
    </dialog>
  </main>;
}
