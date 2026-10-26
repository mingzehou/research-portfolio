"""Validate project text, local links, catalog entries and Python syntax."""
import ast
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SKIP={'node_modules','.local','dist','test-results','playwright-report','__pycache__','.git'}
TEXT={'.py','.ts','.tsx','.css','.md','.json','.html','.mjs','.cmd','.yml','.yaml'}
WORDS=['\u83b7\u53d6','\u63a8\u6d4b','\u731c\u6d4b','\u6293\u53d6','\u722c\u53d6','\u53d6\u5f97']


def check():
    problems=[];python_count=0;text_count=0
    for file in ROOT.rglob('*'):
        if not file.is_file() or any(part in SKIP for part in file.relative_to(ROOT).parts):continue
        if file.suffix not in TEXT:continue
        text=file.read_text(encoding='utf-8-sig');text_count+=1
        if file.name.lower()!='readme.md':
            for word in WORDS:
                if word in text:problems.append(f'Editorial vocabulary: {file.relative_to(ROOT)}')
        if file.suffix=='.py':
            try:ast.parse(text,filename=str(file));python_count+=1
            except SyntaxError as error:problems.append(str(error))
        if file.suffix=='.json':
            try:json.loads(text)
            except ValueError:problems.append(f'Invalid JSON: {file.relative_to(ROOT)}')
        if file.suffix=='.md':
            for link in re.findall(r'\]\(([^)]+)\)',text):
                if link.startswith(('http:','https:','#','mailto:')):continue
                target=link.split('#')[0]
                if target and not (file.parent/target).exists():problems.append(f'Broken link: {file.relative_to(ROOT)} -> {link}')
    catalog=json.loads((ROOT/'data/catalog.json').read_text(encoding='utf-8'))['items']
    for skill in catalog:
        base=ROOT/'packages/skills'/skill['slug']
        required=[skill['entry'],skill.get('environment','environment.lock.json'),'manifest.json']
        required += [action['parameters'] for action in skill.get('actions',[])]
        for relative in required:
            if not (base/relative).is_file():problems.append(f'Missing Skill file: {skill["slug"]}/{relative}')
        if not (ROOT/'apps/web/public/previews'/f'{skill["slug"]}.png').is_file():problems.append(f'Missing preview: {skill["slug"]}')
        for example in skill.get('inputContract',{}).get('examples',[]):
            if not (ROOT/'apps/web/public/examples'/f'{skill["slug"]}-{Path(example["path"]).name}').is_file():problems.append(f'Missing example: {skill["slug"]}/{example["path"]}')
    report={'status':'passed' if not problems else 'failed','skills':len(catalog),'pythonFiles':python_count,'textFiles':text_count,'problems':problems}
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if problems:raise SystemExit(1)
    return report


if __name__=='__main__':check()
