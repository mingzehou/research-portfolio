"""Create a portable project package without runtime data or dependencies."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SKIP={'node_modules','.local','test-results','playwright-report','__pycache__','.git'}


def package(destination):
    destination=Path(destination).resolve()
    if destination.is_relative_to(ROOT):raise ValueError('Destination must be outside the project')
    items=[]
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(ROOT.rglob('*')):
            if not file.is_file() or file.is_symlink():continue
            relative=file.relative_to(ROOT)
            if any(part in SKIP for part in relative.parts) or file.name=='.env' or file.suffix in ('.log','.pyc'):continue
            content=file.read_bytes()
            archive.writestr((Path(ROOT.name)/relative).as_posix(),content)
            items.append({'path':relative.as_posix(),'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()})
    report={'file':destination.name,'files':len(items),'bytes':destination.stat().st_size,
        'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'items':items}
    destination.with_suffix('.manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({key:value for key,value in report.items() if key!='items'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('destination');args=parser.parse_args();package(args.destination)
