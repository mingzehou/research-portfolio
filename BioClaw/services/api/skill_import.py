"""Command-line importer for a local folder, ZIP or GitHub repository."""
import argparse
import base64
import io
import os
import re
import urllib.request
import zipfile
from pathlib import Path
from .server import Application
from .store import ROOT


def main():
    parser=argparse.ArgumentParser(description='Install a BioClaw Skill package in the local workspace.')
    parser.add_argument('source',help='Local ZIP, folder, or https://github.com/owner/repository')
    parser.add_argument('--ref',default='main')
    parser.add_argument('--sha256',required=True,help='Expected SHA-256 of the ZIP payload')
    args=parser.parse_args()
    if args.source.startswith('https://github.com/'):
        match=re.fullmatch(r'https://github.com/([\w.-]+)/([\w.-]+)/?',args.source)
        if not match or not re.fullmatch(r'[\w./-]+',args.ref) or '..' in args.ref:
            parser.error('Invalid repository URL or ref')
        url=f'https://codeload.github.com/{match[1]}/{match[2]}/zip/{args.ref}'
        with urllib.request.urlopen(url,timeout=30) as response:
            raw=response.read(15*1024*1024+1)
    else:
        path=Path(args.source).resolve()
        if path.is_dir():
            buffer=io.BytesIO()
            with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
                for file in sorted(path.rglob('*')):
                    if file.is_symlink():raise ValueError('Symbolic links are not supported')
                    if file.is_file():
                        info=zipfile.ZipInfo(file.relative_to(path).as_posix(),date_time=(2026,1,1,0,0,0))
                        archive.writestr(info,file.read_bytes())
            raw=buffer.getvalue()
        else:raw=path.read_bytes()
    app=Application(os.environ.get('BIOCLAW_DATA_DIR',str(ROOT/'.local')))
    item=app.skills.import_zip(base64.b64encode(raw).decode(),args.sha256)
    print(item['slug'],item['version'],'installed; disabled')


if __name__=='__main__':main()
