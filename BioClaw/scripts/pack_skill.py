"""Create a deterministic Skill ZIP and print its SHA-256."""
import argparse
import hashlib
import zipfile
from pathlib import Path


def pack(source,destination):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if not source.is_dir():raise ValueError('Source must be a directory')
    if destination.is_relative_to(source):raise ValueError('ZIP destination must be outside the source directory')
    files=sorted(source.rglob('*'))
    if any(f.is_symlink() for f in files):raise ValueError('Symbolic links are not supported')
    files=[f for f in files if f.is_file()]
    if len(files)>1500 or sum(f.stat().st_size for f in files)>40*1024*1024:
        raise ValueError('Package exceeds the workspace limits')
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            info=zipfile.ZipInfo(file.relative_to(source).as_posix(),date_time=(2026,1,1,0,0,0))
            archive.writestr(info,file.read_bytes())
    return hashlib.sha256(destination.read_bytes()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('destination')
    args=parser.parse_args();print(pack(args.source,args.destination))
