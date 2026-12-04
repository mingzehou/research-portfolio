import { ArrowUpRight, ArrowRight, FlowArrow, ShieldCheck, Database, FileCode } from '@phosphor-icons/react';

export function Home() {
  return <>
    <main className="landing">
      <section className="hero">
        <div className="hero-copy">
          <span className="eyebrow">科研计算 AI Agent 工作台</span>
          <h1>科研分析工作台</h1>
          <p>上传数据表，选择分析方法，核对参数后运行。图表和输入文件指纹保存在同一条记录里。</p>
          <div className="hero-actions"><a className="button primary" href="#workbench">进入工作台 <ArrowRight /></a><a className="text-link" href="#skills">探索 Skill <ArrowUpRight /></a></div>
        </div>
        <figure className="hero-visual">
          <img src="/brand/desktop-workbench.png" alt="BioClaw 桌面工作台中的运行计划、文件和分析结果界面" fetchPriority="high" />
          <figcaption>BioClaw · 从目标描述到结果交付</figcaption>
        </figure>
      </section>
      <section className="project-strip" aria-label="项目概览">
        <div><strong>48</strong><span>科研 Skill</span></div>
        <div><strong>3</strong><span>任务交互模式</span></div>
        <div><strong>Local-first</strong><span>文件与执行记录留在本地</span></div>
        <p>全程参与开发<br /><a href="https://bio.plantclaw.cn" target="_blank" rel="noreferrer">访问已发布产品 <ArrowUpRight size={15} /></a></p>
      </section>
      <section className="workflow-section" id="workflow">
        <div className="section-heading"><h2>每一步，都有依据。</h2><p>从任务路由到结果归档，将分析过程组织成清晰、可确认的工作流。</p></div>
        <div className="workflow">
          {[['描述目标', '选择智能对话、自动分析或指定 Skill，明确研究任务。'], ['确认计划', '检查输入文件、参数与权限范围，决定何时开始。'], ['本地执行', '按确认后的计划调用分析工具，记录状态与日志。'], ['复现结果', '保存文件指纹、运行参数和输出，随时查看和重跑。']].map(([title,body],i)=><article key={title}><span className="step-number">{String(i+1).padStart(2,'0')}</span><h3>{title}</h3><p>{body}</p>{i<3&&<ArrowRight className="step-arrow" />}</article>)}
        </div>
      </section>
      <section className="featured">
        <div className="feature-image"><img src="/previews/heatmap.png" alt="表达矩阵热图与聚类分析预览" loading="lazy" /></div>
        <div className="feature-copy"><span className="eyebrow">从数据到图表</span><h2>专业工具，<br />按研究任务组织。</h2><p>围绕数据整理、组学分析和科研可视化，统一输入、参数和结果协议。打开技能即可查看数据要求、权限及示例。</p><a className="button secondary" href="#skills">浏览技能目录 <ArrowUpRight /></a></div>
      </section>
      <section className="engineering">
        <div className="section-heading"><h2>把可控与可追溯，写进流程。</h2></div>
        <div className="engineering-grid">
          <article><FlowArrow size={28}/><h3>计划编排</h3><p>统一目标、Skill、文件与参数，以结构化计划连接交互和执行。</p></article>
          <article><ShieldCheck size={28}/><h3>授权执行</h3><p>执行前校验内容指纹，文件授权与本次计划一一对应。</p></article>
          <article><Database size={28}/><h3>会话知识库</h3><p>父子切片组织上下文，按会话选择资料，保留引用出处。</p></article>
          <article><FileCode size={28}/><h3>Skill 工程化</h3><p>以清单描述依赖与权限，支持安装、启停、更新和包完整性校验。</p></article>
        </div>
      </section>
    </main>
    <footer className="site-footer"><span>BioClaw · 研究工作流，从这里连接。</span><a href="#about">项目与工程说明 <ArrowUpRight size={16}/></a></footer>
  </>;
}

export function About() {
  return <main className="content-page about-page"><span className="eyebrow">BioClaw / 项目作品集</span><h1>让科研工具成为<br/>可协作的工作流。</h1><p className="lead">全程参与科研计算 AI Agent 工作台开发，围绕任务路由、计划编排、工具调用与本地知识库完成工程实践。</p>
    <div className="about-layout"><section><h2>工作范围</h2><dl className="responsibilities">
      <dt>Agent 路由</dt><dd>智能对话、自动分析和指定 Skill 三种模式，连接自然语言目标与本地工具。</dd>
      <dt>计划与执行</dt><dd>结构化运行计划、必要参数校验、按需文件授权、结果回传与重跑。</dd>
      <dt>Skill 工程化</dt><dd>目录与包管理、内容哈希、权限依赖展示和外部脚本执行边界。</dd>
      <dt>知识与上下文</dt><dd>会话知识库、父子切片、检索引用与 SQLite 持久化。</dd>
    </dl></section><aside><h3>技术栈</h3><div className="tag-list">{['React','TypeScript','LLM API','Tool Calling','Agent Skill','SQLite','Embedding','Python'].map(s=><span key={s}>{s}</span>)}</div><h3>本地体验</h3><p>支持表格检查、表达矩阵热图和火山图的完整运行流程。其他技能可浏览协议并管理安装状态。</p><a className="text-link" href="#workbench">进入工作台 <ArrowRight/></a><h3>项目资料</h3><p>职责、运行方式、实现范围与技术细节见工程根目录 README。</p></aside></div>
  </main>;
}
