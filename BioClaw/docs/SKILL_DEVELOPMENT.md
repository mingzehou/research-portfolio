# Skill 扩展协议

一个扩展包用声明描述能力、输入、参数、依赖和权限。

```text
custom-example/
├─ manifest.json
├─ SKILL.md
├─ environment.lock.json
├─ actions/analyze.schema.json
├─ scripts/analyze.py
└─ assets/example.csv
```

最小清单：

```json
{
  "schemaVersion": "1.0",
  "id": "local.custom-example",
  "slug": "custom-example",
  "name": "自定义分析",
  "version": "1.0.0",
  "description": "对选中的表格进行专门分析。",
  "publisher": "Local Workspace",
  "category": "自定义技能",
  "tags": ["表格"],
  "inputFormats": ["csv"],
  "entry": "scripts/analyze.py",
  "actions": [{"name":"analyze","description":"分析表格","parameters":"actions/analyze.schema.json"}],
  "permissions": {
    "filesystem": {"read":["selected-input-files"],"write":["task-output-directory"]},
    "network": false,
    "process": ["python-runtime"]
  }
}
```

`SKILL.md` 描述任务适用范围、输入要求、参数含义、输出解释与错误处理。声明不代替运行时校验。

## 打包与安装

使用 `python scripts/pack_skill.py <目录> <目标ZIP>` 创建固定时间戳、稳定排序的 ZIP，并打印 SHA-256。前端导入该 ZIP 与校验值。安装成功后默认停用；启用后才会参加计划路由。

本地目录和 GitHub 仓库也可通过 `python -m services.api.skill_import` 导入，参数详见根目录 README。

安装时校验：

- 独立、合法的 slug，以及非空名称、描述和版本。
- 只有一个 `manifest.json`，同目录包含 `SKILL.md`。
- ZIP 整体哈希、文件数量和总展开体积。
- 所有路径均为包内相对路径，不含盘符、父级跳转或符号链接。

重复导入同名扩展包会更新登记版本并恢复停用状态。卸载取消安装状态；缓存包按哈希保留在 `.local/packages`，便于本地管理，不进入项目交付包。

## 执行适配器

运行时使用显式白名单连接 `services/api/analysis.py` 中的适配器。若增加新的可执行技能，需要同时补齐：

1. 有界输入解析与字段校验。
2. 允许的参数集合、默认值和数值范围。
3. 结构化结果与错误记录。
4. 输入和 Skill 指纹校验。
5. 正常输入、异常输入、授权与重跑测试。

不要在包安装流程执行 `entry`、shell 或 Python 脚本。`permissions` 只描述需求；是否执行始终由计划、用户授权和本地适配器共同决定。
