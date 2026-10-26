# BioClaw｜科研计算 AI Agent 工作台

BioClaw 将科研工具、输入文件、会话知识和运行记录整合到一个工作空间。用户描述任务后，系统匹配 Skill 并生成待确认的运行计划。

**个人项目作品集 · React / TypeScript / LLM API / Tool Calling / Agent Skill / SQLite / Embedding**

[已发布产品](https://bio.plantclaw.cn/) · [架构说明](docs/ARCHITECTURE.md) · [接口文档](docs/API.md) · [演示流程](docs/DEMO.md) · [技能索引](docs/SKILLS.md) · [验证记录](docs/VALIDATION.md)

![BioClaw 项目概览](docs/screenshots/overview-desktop.png)

## 项目与个人职责

BioClaw 面向科研分析中任务多样、工具分散的场景：将自然语言目标匹配到 Skill，生成运行计划，在用户确认文件与权限后执行，并保存参数、结果与日志，方便后续复现。

我全程参与项目开发，主要承担以下工作：

- **Agent 路由**：支持智能对话、自动分析和指定 Skill 三种模式，解析目标并匹配本地技能。
- **计划编排**：将目标转为结构化计划，列明 Skill、输入、参数与权限，确认后执行。
- **工具调用**：按计划调度工具，校验必要参数、读取获准文件并回传结果。
- **Skill 工程化**：支持本地目录、ZIP、GitHub 导入，组织搜索、安装、更新、启停和卸载流程；展示依赖与权限，校验内容哈希，外部脚本默认不自动执行。
- **文件与上下文**：附件按需授权，大文件通过本地技能处理，必要摘要进入模型上下文。
- **RAG 与可追溯执行**：按会话选择知识库，采用父子切片和关键词／语义混合检索；以 SQLite 管理索引、增量更新与运行记录，支持查看和重跑。

项目已通过网页发布。**10,000+ 用户**为项目参与者提供的产品使用规模口径；本作品集未接入运营后台，不将这一数字作为本地工程的独立测量结果。

## 本地运行

环境：**Python 3.10+、Node.js 20.19+ 或 22.12+**。本地服务与三个执行适配器仅使用 Python 标准库；首次前端开发需要安装 npm 依赖。

先安装依赖并构建前端：

```powershell
npm ci
npm run build
```

构建完成后，Windows 双击 **`start-bioclaw.cmd`**，会启动本地服务并打开浏览器。保持终端窗口开启，关闭窗口或按 Ctrl+C 结束服务。

也可以在项目根目录运行：

```powershell
python -m services.api.server
```

访问 **http://127.0.0.1:8765**。模型密钥为可选配置。

### 修改与开发

```powershell
npm ci
npm run dev
```

打开 **http://127.0.0.1:5173**。Vite 将 `/api` 请求转发至本地 Python 服务。`npm run dev` 同时启动前后端，退出时停止子进程。

```powershell
npm run build
npm start
```

构建输出位于 `dist/`。Python 服务同时提供页面与 API，因此它不能只上传到静态托管后就运行分析功能。

## 可以实际演示什么

| 模块 | 本目录实现 |
| --- | --- |
| 项目概览 | 品牌页面、个人职责、产品链接、工作流展示、亮暗主题与移动端布局 |
| 工作台 | 三种模式、多会话、CSV/TSV/TXT 附件、参数选择、结构化计划、权限确认 |
| 本地路由 | 通过技能名称与标签匹配；无法匹配时提示选择 Skill，不伪装成模型推理 |
| 模型路由 | OpenAI-compatible Chat Completions + `propose_skill` Tool Calling；输出仍须通过本地校验 |
| 分析执行 | 表格质量检查、表达矩阵热图、火山图三个标准库适配器，输出真实 CSV/SVG |
| 运行记录 | SQLite 持久化计划、文件指纹、Skill 指纹、参数、结果与日志；可导出、重跑 |
| Skill 目录 | 48 个技能、67 份 Python 源文件、参数 Schema、示例、预览、依赖与权限 |
| Skill 管理 | 安装、启停、卸载、对本地目录版本校验更新；ZIP 导入；目录和 GitHub 通过 CLI 导入 |
| 知识库 | 会话隔离、同名文档增量更新、父子切片、BM25 关键词检索、引用和父级上下文 |
| 混合检索 | 配置 Embedding 服务后加入向量余弦相似度，以 RRF 融合排序 |

**运行边界：**

- 三个本地适配器是本次作品集新增实现，使用保留的技能协议与示例数据。它们与原技能的完整科学计算实现存在差异：热图只按输入顺序绘制前 N 行，不做聚类；标准化采用总体标准差；火山图只对已有差异结果分类，不重新进行统计检验。
- 其余 45 个技能保留源码与数据协议，可管理状态、生成计划，但未自动运行其外部 Python 脚本。界面将其标记为目录管理与计划编排。相关包自身的 `environment.lock.json` 描述完整依赖。
- 无模型配置时，“智能对话”返回选中文档中的检索片段，明确显示本地模式；它不是生成式 LLM。用户主动勾选“使用模型服务”后才启用模型对话或模型路由。
- Embedding 配置启用后，建索引会向所配置服务发送知识文档片段，检索会发送问题文本。模型对话发送当前问题、最近会话消息及选中的知识片段；分析附件原文不自动发给模型。
- “校验并更新”以项目内当前技能版本为目标，不表示连接远端市场升级。扩展包同 slug 再导入可以更新包版本，更新后仍处于停用状态。
- 原产品中的 Tauri/Rust 宿主、账户系统、远程计算、完整 RAG 引擎、模型流式输出和多步 Agent 执行器不在这个展示工程内。当前运行计划只包含一个技能步骤，执行适配器在请求内同步完成。
- 单个分析附件限制 4 MB、20,000 行、100 列；知识文档限制 200,000 字符。这里不宣称已经实现生产规模的大文件计算。

![运行计划与授权](docs/screenshots/plan-desktop.png)

## 模型与 Embedding 配置

默认无需付费接口即可完整体验三个分析任务。若要启用生成式问答与模型 Tool Calling，在启动终端设置：

```powershell
$env:BIOCLAW_API_BASE = "https://api.openai.com/v1"
$env:BIOCLAW_API_KEY = "你的服务密钥"
$env:BIOCLAW_MODEL = "服务支持的对话模型名称"
# 可选：必须是同一服务支持的 Embedding 模型
$env:BIOCLAW_EMBEDDING_MODEL = "服务支持的向量模型名称"
python -m services.api.server
```

`.env.example` 是变量清单；本工程不会自动加载 `.env`。支持 OpenAI-compatible `/chat/completions` 和 `/embeddings`。密钥只在服务进程读取，不进入前端、SQLite 或导出记录。重设向量模型后重新保存文档，以更新向量索引。

## 工程目录

```text
BioClaw-Portfolio/
├─ apps/web/                React 页面、组件、样式与本地静态资源
├─ services/api/            SQLite、Agent、Skill、RAG、模型适配器与 HTTP 服务
├─ packages/
│  ├─ skills/               48 个技能的 Python 代码、协议、依赖与示例
│  └─ skill-sdk/            Python Skill SDK
├─ data/catalog.json        结构化技能目录
├─ references/              官网路由、资源版本、桌面命令索引
├─ docs/                    架构、接口、演示、技能索引和验证记录
│  └─ screenshots/          浏览器实际运行截图
├─ scripts/                 开发启动、质量检查、技能打包与分发打包
├─ tests/                   Python 集成测试与 Playwright 浏览器测试
├─ dist/                    可直接启动的前端成品
├─ .local/                  运行时 SQLite 与扩展包（不进入交付压缩包）
└─ start-bioclaw.cmd        Windows 一键入口
```

### 推荐阅读顺序

1. [Agent 核心](services/api/agent.py)：目标 → 计划 → 授权 → 执行 → 重跑。
2. [工作台组件](apps/web/src/components/Workbench.tsx)：输入、状态与计划交互。
3. [知识检索](services/api/knowledge.py)：父子切片、增量索引、BM25、向量融合。
4. [技能管理](services/api/skills.py)：版本状态、指纹、ZIP 完整性与路径校验。
5. [Skill SDK](packages/skill-sdk/bioclaw_skill_sdk/result.py)：分析结果协议。
6. [后端测试](tests/test_workspace.py)：会话隔离、重复执行与数据变更后的拒绝行为。

## 技能导入

网页“Skill 目录 → 导入 Skill”支持 ZIP 与预期 SHA-256。内容校验成功后登记为已安装、停用状态。扩展包须包含一个 `manifest.json` 和同目录的 `SKILL.md`；slug 必须使用独立名称，避免覆盖内置技能。完整示例见 [扩展协议](docs/SKILL_DEVELOPMENT.md)。

本地目录可先制作可复现 ZIP：

```powershell
python scripts/pack_skill.py D:\my-skill D:\my-skill.zip
python -m services.api.skill_import D:\my-skill.zip --sha256 <上一步输出的校验值>
```

CLI 也支持 `python -m services.api.skill_import D:\my-skill --sha256 <同一打包算法的校验值>`。GitHub 导入需要指定仓库、ref 与 ZIP 预期哈希：

```powershell
python -m services.api.skill_import https://github.com/owner/repository --ref main --sha256 <ZIP校验值>
```

所有导入均不执行脚本。未启用扩展执行适配器的包只能进行目录与计划管理。

## 质量验证

```powershell
npm run check
npx playwright install chromium
npm run test:e2e
```

验证包含类型检查、生产构建、Python 行为测试、浏览器完整流程和项目内容检查。详情与准确数量见 [验证记录](docs/VALIDATION.md)。模型接口使用测试替身校验结构，未携带私人密钥进行真实付费调用；48 个原技能的全部依赖与数值结果未逐一执行验证。


