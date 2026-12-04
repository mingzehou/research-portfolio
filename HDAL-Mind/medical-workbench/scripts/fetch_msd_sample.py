"""Fetch only a few real MSD BrainTumour files from the official public S3 archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import urllib.request
from pathlib import Path

URL = "https://msd-for-monai.s3.us-west-2.amazonaws.com/Task01_BrainTumour.tar"
# Smaller sparse blocks reduce wasted bytes while seeking between TAR members.
# The TAR has no per-case index: locating labels can still request extra blocks.
BLOCK = 32 * 1024


class HttpRangeFile:
    """Small seekable reader for an HTTP range-enabled object; payload is fetched on demand."""

    def __init__(self, url: str):
        self.url = url
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            if "bytes" not in response.headers.get("Accept-Ranges", ""):
                raise RuntimeError("Source server does not support HTTP byte ranges")
        self.position = 0
        self.cache: dict[int, bytes] = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET):
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self.position + offset
        elif whence == os.SEEK_END:
            target = self.size + offset
        else:
            raise ValueError("invalid whence")
        if target < 0:
            raise ValueError("negative seek")
        self.position = target
        return target

    def read(self, size: int = -1):
        if size is None or size < 0:
            size = self.size - self.position
        end = min(self.position + size, self.size)
        chunks: list[bytes] = []
        while self.position < end:
            block_index = self.position // BLOCK
            block_start = block_index * BLOCK
            block = self.cache.get(block_index)
            if block is None:
                block_end = min(block_start + BLOCK, self.size) - 1
                request = urllib.request.Request(
                    self.url,
                    headers={"Range": f"bytes={block_start}-{block_end}"},
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise RuntimeError(f"Range request failed: HTTP {response.status}")
                    block = response.read()
                if not block:
                    raise RuntimeError(f"Empty HTTP range at byte {block_start}")
                self.cache[block_index] = block
            local_start = self.position - block_start
            take = min(end - self.position, len(block) - local_start)
            chunks.append(block[local_start : local_start + take])
            self.position += take
        return b"".join(chunks)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=5, help="number of labeled subjects to extract (5 minimum for the included train/validation split)")
    parser.add_argument("--output", type=Path, default=Path("data/msd"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    remote = HttpRangeFile(URL)
    selected: set[str] = set()
    found: dict[str, set[str]] = {"imagesTr": set(), "labelsTr": set()}
    manifest = {"dataset": "Medical Segmentation Decathlon Task01_BrainTumour", "url": URL, "license": "CC BY-SA 4.0", "selected_cases": [], "files": []}
    with tarfile.open(fileobj=remote, mode="r:") as archive:
        for member in archive:
            parts = Path(member.name).parts
            if len(parts) < 2 or parts[-2] not in found or not member.isfile():
                continue
            folder, filename = parts[-2], parts[-1]
            if not filename.endswith(".nii.gz"):
                continue
            case_id = filename.removesuffix(".nii.gz")
            if case_id not in selected:
                if folder != "imagesTr" or len(selected) >= args.cases:
                    continue
                selected.add(case_id)
            if case_id not in selected:
                continue
            output = args.output / folder / filename
            output.parent.mkdir(parents=True, exist_ok=True)
            if not output.exists():
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"Could not read {member.name}")
                with source, output.open("wb") as target:
                    while data := source.read(1024 * 1024):
                        target.write(data)
            found[folder].add(case_id)
            manifest["files"].append({"path": str(output.relative_to(args.output)), "bytes": output.stat().st_size, "sha256": sha256_file(output)})
            print(f"Fetched {folder}/{filename} ({output.stat().st_size:,} bytes)", flush=True)
            if len(found["labelsTr"]) == args.cases:
                break
    if len(found["imagesTr"]) != args.cases or len(found["labelsTr"]) != args.cases:
        raise RuntimeError(f"Incomplete sample: images={len(found['imagesTr'])}, labels={len(found['labelsTr'])}")
    manifest["selected_cases"] = sorted(selected)
    (args.output / "source-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Selected cases:", ", ".join(manifest["selected_cases"]))


if __name__ == "__main__":
    main()
