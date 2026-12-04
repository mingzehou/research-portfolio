"""Skill catalog, package integrity and installation state."""
import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import PurePosixPath
from .store import ROOT, uid, now

EXECUTABLE = {'tablecheck', 'heatmap', 'volcano'}


class Skills:
    def __init__(self, store):
        self.store = store
        self.catalog = json.loads((ROOT/'data/catalog.json').read_text(encoding='utf-8'))['items']

    def list(self):
        states = {s['slug']:s for s in self.store.rows('SELECT * FROM installations')}
        items = list(self.catalog)
        builtin = {s['slug'] for s in items}
        items += [json.loads(s['manifest']) for s in states.values() if s['slug'] not in builtin and s['installed']]
        result = []
        for skill in items:
            state = states.get(skill['slug'])
            local = skill['slug'] in EXECUTABLE
            installed = bool(state['installed']) if state else local
            environment=ROOT/'packages/skills'/skill['slug']/'environment.lock.json'
            dependencies=json.loads(environment.read_text(encoding='utf-8')) if environment.is_file() else {}
            result.append(dict(skill, dependencies=dependencies, installed=installed, enabled=(bool(state['enabled']) if state else local) and installed,
                executable=local, preview='/previews/'+skill['slug']+'.png' if skill['slug'] in builtin else None,
                localSha256=state['sha256'] if state else self.digest(skill['slug'])))
        return result

    def get(self, slug):
        skill = next((s for s in self.list() if s['slug']==slug),None)
        if not skill:
            raise ValueError('Skill 不存在。')
        return skill

    def digest(self, slug):
        base = ROOT/'packages/skills'/slug
        if not base.is_dir():
            return ''
        digest = hashlib.sha256()
        for file in sorted(base.rglob('*')):
            if file.is_file() and '__pycache__' not in file.parts:
                digest.update(file.relative_to(base).as_posix().encode())
                digest.update(file.read_bytes())
        return digest.hexdigest()

    def set_state(self, slug, action):
        skill = self.get(slug)
        installed, enabled = skill['installed'], skill['enabled']
        if action in ('install','update'):
            installed, enabled = True, False
        elif action == 'enable':
            if not installed:
                raise ValueError('请先安装 Skill。')
            enabled = True
        elif action == 'disable':
            enabled = False
        elif action == 'uninstall':
            installed, enabled = False, False
        else:
            raise ValueError('无效的 Skill 操作。')
        self.store.execute('INSERT OR REPLACE INTO installations VALUES(?,?,?,?,?)',
            (slug,int(enabled),int(installed),json.dumps(skill,ensure_ascii=False),self.digest(slug) or skill['localSha256']))
        self._record(slug, action, skill, {'installed': installed, 'enabled': enabled})
        return self.get(slug) if slug in {s['slug'] for s in self.catalog} or installed else {'slug':slug,'installed':False,'enabled':False}

    def _record(self, slug, event, skill, details):
        self.store.execute('INSERT INTO skill_events VALUES(?,?,?,?,?,?,?)', (
            uid(), slug, event, str(skill.get('version', '')), skill.get('localSha256', ''),
            json.dumps(details, ensure_ascii=False), now()))

    def history(self, slug, limit=30):
        self.get(slug)
        rows = self.store.rows('SELECT * FROM skill_events WHERE slug=? ORDER BY created DESC LIMIT ?', (slug, max(1, min(int(limit), 100))))
        for row in rows:
            row['details'] = json.loads(row['details'])
        return rows

    def _files(self, slug, skill):
        base = ROOT/'packages/skills'/slug
        if base.is_dir():
            return {path.relative_to(base).as_posix(): path.read_bytes() for path in base.rglob('*') if path.is_file() and '__pycache__' not in path.parts}
        state = self.store.one('SELECT sha256 FROM installations WHERE slug=?', (slug,))
        digest = state['sha256'] if state else skill.get('localSha256', '')
        package = self.store.directory/'packages'/(digest+'.zip')
        if not package.is_file():
            return {}
        with zipfile.ZipFile(package) as archive:
            manifests = [name for name in archive.namelist() if PurePosixPath(name).name == 'manifest.json']
            if len(manifests) != 1:
                return {}
            prefix = str(PurePosixPath(manifests[0]).parent)
            prefix = '' if prefix == '.' else prefix + '/'
            return {name[len(prefix):]: archive.read(name) for name in archive.namelist() if name.startswith(prefix) and not name.endswith('/')}

    def evaluate(self, slug):
        """Run static contract checks; the Skill entrypoint is never executed."""
        skill = self.get(slug)
        files = self._files(slug, skill)
        checks = []

        def add(check_id, label, status, detail):
            checks.append({'id': check_id, 'label': label, 'status': status, 'detail': detail})

        manifest_bytes = files.get('manifest.json')
        manifest = json.loads(manifest_bytes.decode('utf-8-sig')) if manifest_bytes else skill
        required = ('slug', 'name', 'description', 'version', 'inputFormats', 'inputContract', 'permissions', 'resultContract')
        missing = [field for field in required if field not in manifest or manifest[field] in ('', None, [])]
        add('manifest-contract', 'Manifest 字段', 'fail' if missing else 'pass', '缺少：' + ', '.join(missing) if missing else '标识、版本、输入、权限与结果协议齐全。')

        route = manifest.get('routing', {})
        route_ok = isinstance(route.get('keywords'), list) and bool(route.get('keywords')) and bool(route.get('summary'))
        add('routing-metadata', '路由元数据', 'pass' if route_ok else 'warn', '有摘要和关键词，可用于本地路由。' if route_ok else '补充 routing.summary 与 routing.keywords，提升自动匹配质量。')

        guide = files.get('SKILL.md', b'').decode('utf-8-sig', errors='replace').strip()
        add('skill-guide', '开发与运行说明', 'pass' if len(guide) >= 120 else 'warn', f'SKILL.md 共 {len(guide)} 个字符。' if len(guide) >= 120 else '补充适用场景、输入要求、步骤和结果解释。')
        frontmatter = re.match(r'\A---\s*\n(.*?)\n---(?:\s|$)', guide, re.S)
        metadata = frontmatter.group(1) if frontmatter else ''
        skill_name = re.search(r'(?m)^name:\s*([a-z0-9-]+)\s*$', metadata)
        skill_description = re.search(r'(?m)^description:\s*(.+)\s*$', metadata)
        description_value = skill_description.group(1).strip().strip('"\'') if skill_description else ''
        standard_ok = bool(skill_name and skill_name.group(1) == manifest.get('slug') and 0 < len(description_value) <= 1024)
        add('agentskills-format', 'Agent Skills 元数据', 'pass' if standard_ok else 'warn',
            'SKILL.md 含有效 name 与 description 前置元数据。' if standard_ok else '按 Agent Skills 约定增加 YAML name、description 前置元数据。')

        entry = manifest.get('entry')
        entry_exists = bool(entry and entry in files)
        add('entrypoint', '运行入口', 'pass' if entry_exists else ('warn' if not entry else 'fail'), f'入口文件：{entry}' if entry_exists else ('Manifest 未声明 entry。' if not entry else f'找不到入口文件：{entry}'))

        actions = manifest.get('actions', [])
        action_errors = []
        names = set()
        for action in actions if isinstance(actions, list) else []:
            name = action.get('name', '') if isinstance(action, dict) else ''
            schema_path = action.get('parameters', '') if isinstance(action, dict) else ''
            if not name or name in names:
                action_errors.append(f'动作名称缺失或重复：{name or "<empty>"}')
                continue
            names.add(name)
            try:
                schema = json.loads(files[schema_path].decode('utf-8-sig'))
                if schema.get('type') != 'object' or not isinstance(schema.get('properties'), dict):
                    raise ValueError('参数 Schema 须为 object')
                if set(schema.get('required', [])) - set(schema['properties']):
                    raise ValueError('required 中含未声明字段')
            except (KeyError, UnicodeError, ValueError, AttributeError) as exc:
                action_errors.append(f'{name}：{exc}')
        action_status = 'fail' if action_errors else ('pass' if actions else 'warn')
        add('action-schema', '动作参数契约', action_status, '；'.join(action_errors) if action_errors else (f'{len(actions)} 个动作 Schema 可解析。' if actions else '当前 Skill 未声明动作。'))

        examples = manifest.get('inputContract', {}).get('examples', [])
        absent = [item.get('path', '') for item in examples if not isinstance(item, dict) or item.get('path') not in files]
        add('example-files', '示例文件', 'fail' if absent else ('pass' if examples else 'warn'), '找不到：' + ', '.join(absent) if absent else (f'{len(examples)} 个示例文件可读取。' if examples else '增加一个最小可运行样例，便于验收输入输出。'))

        permissions = manifest.get('permissions', {})
        filesystem = permissions.get('filesystem', {}) if isinstance(permissions, dict) else {}
        permission_ok = isinstance(permissions.get('network'), bool) and isinstance(filesystem, dict) and all(isinstance(filesystem.get(key), list) for key in ('read', 'write'))
        add('permission-contract', '权限声明', 'pass' if permission_ok else 'fail', '网络、文件读写权限均有明确声明。' if permission_ok else '声明 network、filesystem.read 与 filesystem.write。')

        environment_path = manifest.get('environment', 'environment.lock.json')
        environment_ok = False
        if environment_path in files:
            try:
                environment = json.loads(files[environment_path].decode('utf-8-sig'))
                runtime = environment.get('runtime', {})
                environment_ok = bool(runtime.get('name') and runtime.get('version'))
            except (UnicodeError, ValueError, AttributeError):
                environment_ok = False
        add('runtime-lock', '运行环境锁定', 'pass' if environment_ok else 'warn', '运行时及版本已声明。' if environment_ok else '添加有效的 environment.lock.json，记录运行时与依赖版本。')

        weights = {'pass': 1.0, 'warn': 0.5, 'fail': 0.0}
        score = round(100 * sum(weights[item['status']] for item in checks) / len(checks))
        grade = 'ready' if score >= 85 and not any(item['status'] == 'fail' for item in checks) else 'needs-work' if score >= 60 else 'incomplete'
        return {'slug': slug, 'version': skill['version'], 'score': score, 'grade': grade,
                'execution_performed': False, 'checks': checks,
                'recommendations': [item['detail'] for item in checks if item['status'] != 'pass']}

    def scaffold(self, payload):
        slug = str(payload.get('slug', '')).strip().lower()
        name = str(payload.get('name', '')).strip()
        description = str(payload.get('description', '')).strip()
        category = str(payload.get('category', '数据分析')).strip() or '数据分析'
        formats = payload.get('inputFormats', ['.csv', '.tsv'])
        if not re.fullmatch(r'[a-z][a-z0-9-]{1,63}', slug):
            raise ValueError('slug 须为 2–64 位小写字母、数字或短横线，并以字母开头。')
        if slug in {item['slug'] for item in self.catalog} or self.store.one('SELECT slug FROM installations WHERE slug=?', (slug,)):
            raise ValueError('slug 已被现有 Skill 使用。')
        if not name or len(name) > 100 or not description or len(description) > 1024:
            raise ValueError('请填写名称，并将说明控制在 1–1024 个字符。')
        if not isinstance(formats, list) or not formats or any(not isinstance(item, str) or not re.fullmatch(r'\.[a-z0-9]{1,12}', item) for item in formats):
            raise ValueError('输入格式须为扩展名数组，例如 .csv、.tsv。')
        manifest = {
            'schemaVersion':'1.0','id':'bioclaw.'+slug,'slug':slug,'name':name,'version':'0.1.0',
            'publisher':'Local author','description':description,'kind':'analysis','category':category,
            'tags':[],'maturity':'experimental','routing':{'summary':description,'keywords':[name]},
            'inputFormats':formats,'inputContract':{'guide':{'title':'输入文件','description':'说明文件结构、必需列、编码和缺失值约定。'},'examples':[]},
            'permissions':{'network':False,'filesystem':{'read':['workspace/input'],'write':['workspace/output']}},
            'resultContract':{'type':'object','description':'定义结果字段、单位、适用条件和解释方式。'},
            'actions':[{'name':'analyze','description':'Describe the task action.','parameters':'schemas/input.schema.json'}],
            'entry':'scripts/main.py'
        }
        guide = f'''---
name: {slug}
description: {json.dumps(description, ensure_ascii=False)}
compatibility: BioClaw Skill package
metadata:
  version: "0.1.0"
---

# {name}

## 适用场景

写明何时调用本 Skill，以及哪些情况不适用。

## 输入要求

支持：{', '.join(formats)}。列出必需字段、单位、编码和缺失值处理。

## 操作步骤

1. 校验输入文件结构与必要字段。
2. 按声明的方法执行分析，并保留关键中间结果。
3. 输出结果、单位、参数和可追溯来源。

## 结果解释

说明结果字段含义、判读阈值、统计方法和适用边界。

## 验收用例

在 `tests/cases.json` 增加输入样例、预期输出和判定规则。
'''
        files = {
            f'{slug}/manifest.json': json.dumps(manifest, ensure_ascii=False, indent=2).encode(),
            f'{slug}/SKILL.md': guide.encode(),
            f'{slug}/schemas/input.schema.json': json.dumps({'type':'object','properties':{'file':{'type':'string'},'parameters':{'type':'object'}},'required':['file'],'additionalProperties':False}, indent=2).encode(),
            f'{slug}/tests/cases.json': json.dumps({'cases':[],'instructions':'Add representative inputs and expected results before release.'}, indent=2).encode(),
            f'{slug}/references/README.md': '把方法来源、参数解释和可复现说明放在此目录。\n'.encode(),
            f'{slug}/scripts/main.py': '# Host execution is not enabled for imported Skills.\ndef run(input_data, parameters=None):\n    raise NotImplementedError("Connect a reviewed local adapter before execution.")\n'.encode(),
        }
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            for path, content in sorted(files.items()):
                info = zipfile.ZipInfo(path, date_time=(2026, 1, 1, 0, 0, 0))
                archive.writestr(info, content)
        raw = buffer.getvalue()
        return {'slug':slug,'filename':slug+'.zip','sha256':hashlib.sha256(raw).hexdigest(),
                'content':base64.b64encode(raw).decode('ascii'),'file_count':len(files)}

    def import_zip(self, encoded, expected):
        try:
            raw = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise ValueError('ZIP 编码无效。') from exc
        if len(raw)>15*1024*1024:
            raise ValueError('ZIP 大小上限为 15 MB。')
        digest = hashlib.sha256(raw).hexdigest()
        if not expected or digest.lower()!=expected.lower():
            raise ValueError('包 SHA-256 校验失败。')
        try:
            package=zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile as exc:
            raise ValueError('文件不是有效的 ZIP 包。') from exc
        with package as archive:
            entries = archive.infolist()
            if len(entries)>1500 or sum(i.file_size for i in entries)>40*1024*1024:
                raise ValueError('ZIP 文件数量或展开体积超过限制。')
            for entry in entries:
                path = PurePosixPath(entry.filename.replace('\\','/'))
                if path.is_absolute() or '..' in path.parts or ':' in entry.filename or (entry.external_attr>>16)&0o170000==0o120000:
                    raise ValueError('ZIP 包含不允许的路径或链接。')
            manifests = [i for i in entries if PurePosixPath(i.filename).name=='manifest.json']
            if len(manifests)!=1:
                raise ValueError('Skill 包必须包含一个 manifest.json。')
            manifest = json.loads(archive.read(manifests[0]).decode('utf-8-sig'))
            if not isinstance(manifest,dict):
                raise ValueError('manifest 必须为 JSON 对象。')
            slug = manifest.get('slug','')
            if not re.fullmatch(r'[a-z][a-z0-9-]{1,63}',slug):
                raise ValueError('Skill slug 只能使用小写字母、数字和短横线。')
            if slug in {s['slug'] for s in self.catalog}:
                raise ValueError('扩展包请使用独立名称，避免覆盖项目技能。')
            prefix = str(PurePosixPath(manifests[0].filename).parent)
            skill_path = 'SKILL.md' if prefix=='.' else prefix+'/SKILL.md'
            if skill_path not in archive.namelist():
                raise ValueError('Skill 包必须包含 SKILL.md。')
            for field in ('name','description','version'):
                if not isinstance(manifest.get(field),str) or not manifest[field].strip():
                    raise ValueError('manifest 缺少名称、说明或版本。')
            for field in ('tags','inputFormats'):
                values=manifest.get(field,[])
                if not isinstance(values,list) or any(not isinstance(value,str) for value in values):
                    raise ValueError(f'{field} 必须为字符串数组。')
            if not isinstance(manifest.get('category',''),str):
                raise ValueError('category 必须为字符串。')
            for field in ('permissions','inputContract'):
                if not isinstance(manifest.get(field,{}),dict):
                    raise ValueError(f'{field} 必须为对象。')
            permissions=manifest.get('permissions',{})
            filesystem=permissions.get('filesystem',{})
            if not isinstance(filesystem,dict):
                raise ValueError('filesystem 必须为对象。')
            for key in ('read','write'):
                values=filesystem.get(key,[])
                if not isinstance(values,list) or any(not isinstance(value,str) for value in values):
                    raise ValueError('文件权限必须为字符串数组。')
            contract=manifest.get('inputContract',{})
            guide=contract.get('guide',{})
            examples=contract.get('examples',[])
            if not isinstance(guide,dict) or any(not isinstance(guide.get(key,''),str) for key in ('title','description')):
                raise ValueError('输入说明格式无效。')
            if not isinstance(examples,list) or any(not isinstance(e,dict) or not isinstance(e.get('path'),str) or not isinstance(e.get('label'),str) for e in examples):
                raise ValueError('示例清单格式无效。')
        manifest.setdefault('tags',[])
        manifest.setdefault('category','自定义技能')
        manifest.setdefault('inputFormats',[])
        manifest.setdefault('permissions',{})
        manifest.setdefault('actions',[])
        manifest.setdefault('inputContract',{})
        package_dir = self.store.directory/'packages'
        package_dir.mkdir(exist_ok=True)
        (package_dir/(digest+'.zip')).write_bytes(raw)
        self.store.execute('INSERT OR REPLACE INTO installations VALUES(?,?,?,?,?)',
            (slug,0,1,json.dumps(manifest,ensure_ascii=False),digest))
        item = self.get(slug)
        self._record(slug, 'import', item, {'package_sha256': digest, 'enabled': False})
        return item
