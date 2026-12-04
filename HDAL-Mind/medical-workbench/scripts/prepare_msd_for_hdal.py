"""Convert a labeled MSD subset into a private, BraTS2018-layout HDAL input tree."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/msd"))
    parser.add_argument("--output", type=Path, default=Path(".local/msd-brats-layout"))
    parser.add_argument("--limit", type=int, default=5, help="first N matching labeled cases; at least 5 required for a non-empty validation split")
    args = parser.parse_args()
    if args.limit < 5:
        raise SystemExit("At least 5 labeled cases are required by the source trainer's split logic.")
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise SystemExit("Install requirements-imaging.txt in the HDAL environment first") from exc

    source_images, source_labels = args.data / "imagesTr", args.data / "labelsTr"
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {"source_dataset": "MSD Task01_BrainTumour", "image_channel_order_source": ["FLAIR", "T1w", "T1gd", "T2w"], "image_channel_order_hdal": ["flair", "t1ce", "t1", "t2"], "channel_map": [0, 2, 1, 3], "source_label_map": {"1": "edema", "2": "non-enhancing core", "3": "enhancing tumor"}, "converted_label_map": {"1": "non-enhancing core", "2": "edema", "4": "enhancing tumor"}, "cases": []}
    pairs = [(p, source_labels / p.name) for p in sorted(source_images.glob("*.nii.gz")) if (source_labels / p.name).is_file()][: args.limit]
    if len(pairs) < 5:
        raise SystemExit(f"Need at least 5 image/label pairs; found {len(pairs)}. Download more labeled cases or pass a valid dataset root.")
    for image_path, label_path in pairs:
        image_nii, label_nii = nib.load(str(image_path)), nib.load(str(label_path))
        source = np.asanyarray(image_nii.dataobj)
        labels = np.asanyarray(label_nii.dataobj).astype(np.uint8)
        if source.ndim != 4 or source.shape[-1] != 4 or tuple(labels.shape) != tuple(source.shape[:3]):
            raise SystemExit(f"Unexpected image/label shape for {image_path.name}: {source.shape} / {labels.shape}")
        observed = set(int(v) for v in np.unique(labels))
        if not observed.issubset({0, 1, 2, 3}):
            raise SystemExit(f"Unknown MSD label values {sorted(observed)} in {label_path.name}; refusing silent remapping")
        case = image_path.name.removesuffix(".nii.gz")
        case_dir = output_root / "MSDGG" / f"Brats18_{case}"
        case_dir.mkdir(parents=True, exist_ok=True)
        written = []
        # Original HDAL loader order is FLAIR, T1ce, T1, T2.
        for modality, channel in (("flair", 0), ("t1ce", 2), ("t1", 1), ("t2", 3)):
            out_path = case_dir / f"{case}_{modality}.nii.gz"
            nifti = nib.Nifti1Image(np.asarray(source[..., channel], dtype=np.float32), image_nii.affine, image_nii.header.copy())
            nib.save(nifti, str(out_path))
            written.append(out_path.name)
        remapped = np.zeros(labels.shape, dtype=np.uint8)
        remapped[labels == 2] = 1  # original HDAL code defines tumor core as 1 or 4
        remapped[labels == 1] = 2
        remapped[labels == 3] = 4
        seg_path = case_dir / f"{case}_seg.nii.gz"
        nib.save(nib.Nifti1Image(remapped, label_nii.affine, label_nii.header.copy()), str(seg_path))
        written.append(seg_path.name)
        manifest["cases"].append({"case": case, "files": written, "source_image": str(image_path), "source_label": str(label_path), "observed_labels": sorted(observed)})
        print(f"Prepared {case}: 4 modalities + remapped label")
    (output_root / "conversion-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Private converted data: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
