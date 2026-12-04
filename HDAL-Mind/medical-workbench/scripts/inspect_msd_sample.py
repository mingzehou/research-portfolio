"""Inspect a small MSD BrainTumour sample without training or changing source files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/msd"))
    args = parser.parse_args()
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install requirements-imaging.txt in the HDAL environment first") from exc
    image_dir, label_dir = args.data / "imagesTr", args.data / "labelsTr"
    images = sorted(image_dir.glob("*.nii.gz"))
    labels = sorted(label_dir.glob("*.nii.gz"))
    label_names = {p.name for p in labels}
    print(f"Image files: {len(images)}; matching label files: {sum(p.name in label_names for p in images)}")
    for image_path in images:
        label_path = label_dir / image_path.name
        image = nib.load(str(image_path))
        array = np.asanyarray(image.dataobj)
        row = {"case": image_path.name, "shape": list(image.shape), "dtype": str(array.dtype), "affine": image.affine.round(3).tolist(), "finite": bool(np.isfinite(array).all()), "modalities": ["FLAIR", "T1w", "T1gd", "T2w"]}
        if array.ndim == 4 and array.shape[-1] == 4:
            row["channels"] = [{"name": name, "nonzero_voxels": int(np.count_nonzero(array[..., idx]))} for idx, name in enumerate(row["modalities"])]
        if label_path.is_file():
            label_img = nib.load(str(label_path))
            label = np.asanyarray(label_img.dataobj)
            row["label_shape"] = list(label.shape)
            row["label_values"] = {str(int(v)): int((label == v).sum()) for v in np.unique(label)}
            row["label_affine_matches"] = bool(np.allclose(image.affine, label_img.affine))
        else:
            row["label"] = "missing"
        print(json.dumps(row, ensure_ascii=False))
    if not images:
        print("No images found. Run scripts/fetch_msd_sample.py on a machine with suitable network access.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
