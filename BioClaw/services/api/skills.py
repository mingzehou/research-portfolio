"""Skill catalog, package integrity and installation state."""
import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import PurePosixPath
from .store import ROOT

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
        return self.get(slug) if slug in {s['slug'] for s in self.catalog} or installed else {'slug':slug,'installed':False,'enabled':False}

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
        return self.get(slug)
