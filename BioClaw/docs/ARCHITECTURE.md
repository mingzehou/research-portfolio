# BioClaw 工程架构

工作台以会话为边界，统一组织文件、知识文档、运行计划和分析结果。

```mermaid
flowchart LR
    A[React 工作台] --> B[本地 HTTP API]
    B --> C[Agent 路由]
    C --> D[结构化运行计划]
    D --> E[用户确认文件与权限]
    E --> F[指纹与状态校验]
    F --> G[分析适配器]
    G --> H[CSV / SVG / 日志]
    B --> I[会话知识库]
    I --> J[父子切片 + BM25]
    J --> K[可选 Embedding + RRF]
    C -. 可选 Tool Calling .-> L[模型服务]
    B --> M[(SQLite)]
    H --> M
    K --> M
```

## 页面与服务职责

| 层 | 文件 | 职责 |
| --- | --- | --- |
| 入口与状态 | `apps/web/src/App.tsx` | 页面导航、会话切换、共享请求状态、连接失败与重试 |
| 工作台 | `apps/web/src/components/Workbench.tsx` | 目标输入、附件、模式选择、计划授权与结果展示 |
| 技能目录 | `apps/web/src/components/SkillLibrary.tsx` | 分类、搜索、协议详情、安装状态与 ZIP 导入 |
| 知识库 | `apps/web/src/components/Knowledge.tsx` | 文档编辑、索引更新、片段与父级上下文 |
| HTTP | `services/api/server.py` | 同源 JSON 接口、请求边界、静态文件服务 |
| Agent | `services/api/agent.py` | 路由、不可变计划、授权执行、重跑 |
| Skill | `services/api/skills.py` | 目录与状态、包完整性、路径与体积限制 |
| 检索 | `services/api/knowledge.py` | 父子切片、关键词检索、向量与 RRF 融合 |
| 模型 | `services/api/model.py` | OpenAI-compatible HTTP 适配、Tool Calling 结构校验 |
| 持久化 | `services/api/store.py` | SQLite 事务、会话与记录查询 |

## 运行计划状态机

```mermaid
stateDiagram-v2
    [*] --> pending: 目标匹配与输入验证
    pending --> superseded: 同会话创建新计划
    pending --> running: 明确授权 + 原子状态更新
    running --> completed: 输出已保存
    running --> failed: 分析错误已保存
    completed --> pending: 重跑创建新计划
    failed --> pending: 修正后创建新计划
```

计划摘要对规范化 JSON 计算 SHA-256。计划包含 Skill 版本及内容指纹、输入文件 ID 及内容指纹、参数、权限与时间。前端提交摘要和授权文件集合；后端比较摘要、会话、安装状态与实时指纹后，通过 `UPDATE ... WHERE status='pending'` 原子认领。两个并发请求最多只有一个执行成功。

重跑保留输入、技能与参数，但产生新的计划 ID、摘要和确认步骤。它不会复用上一次授权直接执行。进程崩溃后的 `running` 记录不会自动恢复或再执行，需用户重新建立计划。

## 知识库与上下文

- 文档按 `(session, name)` 唯一；内容 SHA-256 相同且向量模型相同则跳过索引。
- 父片段最多 1,200 字符、步长 1,000；子片段最多 360 字符、步长 300。
- 英文按词项，中文使用双字片段，减少仅凭单个常见汉字产生的误匹配。
- 关键词采用 BM25：`k1=1.2`、`b=0.75`。
- 有向量服务时对兼容模型的向量计算余弦相似度；以 `1 / (60 + rank)` 融合排序，去除相同父片段重复项。
- 知识搜索先限制会话，再限制用户选择的文档 ID。传空数组表示不使用任何文档。
- 对话送入模型的片段附带文档名，并在系统消息中将其界定为资料。模型输出不自动执行工具。

SQLite 表：`sessions`、`files`、`plans`、`runs`、`messages`、`installations`、`documents`、`chunks`。启用 WAL；SQL 参数使用绑定值；输入文本与向量均保存在本地数据库。

## 分析适配器

| 技能 | 输入 | 输出 |
| --- | --- | --- |
| `tablecheck` | 带唯一表头的 CSV/TSV | 行列数、缺失值、重复 ID、数值列统计 CSV |
| `heatmap` | 第一列标识、其余列为有限数值 | 原值或逐行 Z-score 热图 SVG、绘图矩阵 CSV |
| `volcano` | 标识、log2FC 类列、概率类列 | 阈值分类、火山图 SVG、带 direction 列的 CSV |

输入文件始终按会话 ID 查询。SVG 标签转义，CSV 文本字段中的公式前缀做转义。`max_rows` 只限制热图展示行数，结果中保留总行数与展示行数。

## Skill 边界

外部包只有经过 SHA-256、路径、文件数量、展开体积和元数据校验后才登记。拒绝路径穿越、绝对路径、盘符路径和符号链接。导入包以内容哈希命名存放，默认停用；启用目录条目并不会授予任意脚本执行能力。

HTTP 只监听 `127.0.0.1`，校验 Host 和 Origin，写请求必须为 JSON。服务用于单用户本机演示；远程多用户部署需要独立认证、TLS、任务队列、资源隔离和配额系统。

## 界面约定

品牌使用蓝白配色、清晰字阶和统一 8/12/16 px 圆角。按钮、输入和卡片分别使用 8、7、10–12 px；大型品牌区块使用 16 px。动画用于进入页面与反馈状态，支持系统减少动态效果设置。系统暗色主题统一覆盖页面、侧栏与对话框；手机端将侧栏切换为横向导航，文件上下文排列在工作区下方。
