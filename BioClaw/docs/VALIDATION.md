# 工程验证记录

验证日期：2026-10-26。运行环境：Windows、Node.js 24.16.0、Python 3.11、Chromium 156（Playwright 1.64.1）。

## 自动检查

| 检查 | 结果 | 覆盖范围 |
| --- | --- | --- |
| TypeScript | 通过 | 前端与浏览器测试的严格类型检查 |
| Vite 生产构建 | 通过 | React 页面、样式和静态资源打包 |
| Python 测试 | 33 项通过 | HTTP、分析、计划、授权、并发、会话、Skill、RAG 与模型契约 |
| Playwright | 4 组通过 | 页面、目录、运行闭环、知识库与多会话 |
| 项目内容检查 | 通过 | Python AST、JSON、文档链接、48 个技能入口与资源 |
| npm 依赖审计 | 0 个已知漏洞 | 安装时的 npm audit 结果 |

## 关键行为

- 真实示例数据分别完成表格检查、表达热图和火山图，返回非空结果。
- 热图的逐行 Z-score 与常量行行为符合设定，火山图按阈值正确分类。
- 未授权、授权文件缺失、摘要错误、跨会话文件与计划均被拒绝。
- 文件内容或 Skill 指纹变化后，旧计划不能执行。
- 同一计划的两个并发请求只有一次执行成功。
- 执行失败保存错误记录；服务重新实例化后仍能读到历史结果。
- 重跑产生新的待确认计划，保留原参数，重新要求用户授权。
- 导入包校验 SHA-256，拒绝目录穿越、绝对路径与盘符路径，默认停用。
- 知识文档内容未变时不重复索引，更新后旧片段消失，其他会话不可见。
- 对话只使用用户选中的文档，空文档集合不参与上下文检索。
- 模型 Tool Calling 只接受目录枚举和指定函数名，无效结构被拒绝。
- HTTP 拒绝非本机 Host、外部 Origin 和非 JSON 写请求。

## 浏览器与视觉检查

覆盖 1440 × 1000 桌面与 390 × 844 手机视口，检查页面横向溢出、浅色／暗色主题、减少动态效果、键盘关闭对话框、输入状态、结果导出和重跑。概览与运行流程未出现浏览器未捕获异常。

实际页面截图：

- [项目概览](screenshots/overview-desktop.png)
- [移动端概览](screenshots/overview-mobile.png)
- [暗色主题](screenshots/overview-dark.png)
- [工作台](screenshots/workbench-desktop.png)
- [运行计划](screenshots/plan-desktop.png)
- [分析结果](screenshots/result-desktop.png)
- [移动端工作台](screenshots/workbench-mobile.png)
- [技能目录](screenshots/skills-desktop.png)
- [移动端技能目录](screenshots/skills-mobile.png)
- [知识库](screenshots/knowledge-desktop.png)

## 验证范围

上述记录覆盖本目录工程。对话和 Embedding 的协议测试使用测试替身，未连接私人账号或执行计费请求。没有逐一安装、运行全部 48 个科学计算脚本，也没有宣称完成生产部署、远程计算或全部浏览器兼容性测试。

执行命令：

```powershell
npm run check
npm run test:e2e
```

浏览器测试使用独立的运行时数据库，不写入日常工作空间。交付压缩包排除运行时数据库、密钥、依赖安装目录和测试临时文件。
