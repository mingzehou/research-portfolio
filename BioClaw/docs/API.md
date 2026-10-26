# 本地工作台 API

默认地址：`http://127.0.0.1:8765`。所有 API 路径以 `/api` 开头，响应为 JSON。写请求必须携带 `Content-Type: application/json`。

会话相关操作使用 `session` 字段。文件、计划、运行和知识文档均受会话范围约束。成功返回 HTTP 200；参数错误 400，来源不符 403，未知路由 404，类型不符 415，请求体超限 413，内部错误 500。

## 接口一览

| 方法 | 路径 | 用途 / 主要输入 |
| --- | --- | --- |
| GET | `/health` | 服务、模型和 Embedding 状态 |
| GET | `/sessions` | 会话列表，按创建时间倒序 |
| POST | `/sessions` | 创建会话：`title` |
| GET | `/workspace?session=ID` | 当前会话的文件、计划、运行、消息和文档 |
| GET | `/skills` | 技能清单、依赖、权限、安装与执行状态 |
| POST | `/files` | 附件登记：`session, name, content` |
| POST | `/examples` | 使用随包示例：`session, slug` |
| POST | `/plans` | 生成计划：`session, goal, mode, fileIds, slug?, parameters?, useModel?` |
| POST | `/execute` | 授权执行：`session, planId, digest, approvedFiles, approved` |
| POST | `/rerun` | 创建重跑计划：`session, runId` |
| POST | `/chat` | 对话：`session, goal, documentIds, useModel?` |
| POST | `/skills/state` | 安装状态：`slug, action` |
| POST | `/skills/import` | ZIP 导入：`content`（Base64）、`sha256` |
| POST | `/knowledge` | 文档创建／同名更新：`session, name, content` |
| POST | `/knowledge/search` | 检索：`session, query, documentIds?` |
| POST | `/knowledge/delete` | 删除当前会话文档及切片：`session, id` |

## 运行一个分析任务

先创建会话，再用返回的 ID 登记文件：

```json
{ "name": "expression.csv", "session": "SESSION_ID", "content": "gene,A,B\ng1,1,3\ng2,2,4\n" }
```

`POST /plans`：

```json
{
  "session": "SESSION_ID",
  "goal": "对表达矩阵逐行标准化并绘制热图",
  "mode": "skill",
  "slug": "heatmap",
  "fileIds": ["FILE_ID"],
  "parameters": { "scale": "row", "max_rows": 30 },
  "useModel": false
}
```

返回 `id, digest, skill, version, skillHash, files, parameters, permissions, executable, status` 等字段。此时没有运行分析。

展示返回的输入文件、参数和权限后，提交 `POST /execute`：

```json
{
  "session": "SESSION_ID",
  "planId": "PLAN_ID",
  "digest": "PLAN_DIGEST",
  "approvedFiles": ["FILE_ID"],
  "approved": true
}
```

执行响应包含 `status, summary, artifacts, logs, plan, created, finished`。每个 artifact 为 `{name, type, content}`；CSV 与 SVG 保存在运行记录中，前端通过 Blob 导出，不创建可执行文件。

分析本身失败时，HTTP 200 返回 `status: "failed"` 和 `error`，同时保存失败运行记录。权限和计划校验失败时返回 HTTP 400，不创建运行记录。

## 参数协议

| Skill | 参数 | 默认 | 约束 |
| --- | --- | --- | --- |
| `tablecheck` | 无 | — | 只接受空参数对象 |
| `heatmap` | `scale` | `row` | `row` / `none` |
| `heatmap` | `max_rows` | `30` | 1–100，按输入顺序展示 |
| `volcano` | `p_threshold` | `0.05` | `0 < p ≤ 1` |
| `volcano` | `fc_threshold` | `1` | `0 < fc ≤ 100` |

火山图识别 `log2FC / log2FoldChange / logFC` 与 `padj / FDR / pvalue / p_value / p.value`。多个候选列并存时取输入中最先出现的一列；应通过整理列顺序明确预期指标。零概率在绘图时使用 `1e-300` 下界。

`mode: auto` 使用已安装且启用的技能路由；`useModel: true` 需要服务已配置对话模型。Tool Calling 只产生候选技能和理由，不直接执行工具。

## Skill 状态协议

`action` 支持 `install / update / enable / disable / uninstall`。安装和更新后处于停用状态；启用后才能进入计划。`executable` 与 `enabled` 独立，前者表示存在本地分析适配器。

包 SHA-256 指完整 ZIP 的原始字节。目录内容指纹使用排序后的相对路径和文件字节计算，二者含义不同，不混用。ZIP 导入限制：15 MB 压缩体积、40 MB 展开体积、1,500 个条目。

## 知识库协议

`POST /knowledge` 返回 `id, changed`，发生索引更新时额外返回 `chunks`。同名且内容与模型配置都未变化则 `changed=false`。

检索返回 `{items: [...]}`，每条包含文档名 `name`、子片段 `text`、父级上下文 `context`、排序分值 `score` 和检索方式 `retrieval`。

`documentIds` 未传表示当前会话所有文档；传 `[]` 表示不使用任何文档。对话接口默认不选择文档，前端由用户逐项勾选。

## 运行约束

服务只监听本机回环地址。允许本机生产地址和 Vite 5173 端口来源；不设置通配 CORS。没有多用户账户与网络鉴权，不适合直接开放到公网。
