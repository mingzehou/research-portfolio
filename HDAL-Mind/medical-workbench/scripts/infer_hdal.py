"""Run original HDAL-SMU missing-modality inference for one 4-channel NIfTI volume."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HDAL_SOURCE = ROOT.parent / "SMU-Net" / "model-no5-full-hdal"


def normalize(volume):
    import numpy as np
    output = np.asarray(volume, dtype=np.float32).copy()
    mask = output > 0
    if mask.any():
        output[mask] = (output[mask] - output[mask].mean()) / (output[mask].std() + 1e-8)
    return output


def sliding_window_predict(model, channels, device, window=(160, 192, 128)):
    """Cover the complete acquisition with 50%-overlap HDAL crops and average overlaps."""
    import itertools
    import numpy as np
    import torch

    original_shape = channels.shape[-3:]
    pads = [(0, 0)]
    for length, size in zip(original_shape, window):
        before = max(0, (size - length) // 2)
        after = max(0, size - length - before)
        pads.append((before, after))
    padded = np.pad(channels, pads, mode="constant")
    shape = padded.shape[-3:]
    starts_by_axis = []
    for length, size in zip(shape, window):
        if length <= size:
            starts_by_axis.append([0])
        else:
            stride = max(1, size // 2)
            starts = list(range(0, length - size + 1, stride))
            last = length - size
            if starts[-1] != last:
                starts.append(last)
            starts_by_axis.append(starts)
    probability_sum = np.zeros((3, *shape), dtype=np.float32)
    weights = np.zeros((1, *shape), dtype=np.float32)
    tile_count = 0
    with torch.inference_mode():
        for start in itertools.product(*starts_by_axis):
            slices = tuple(slice(point, point + size) for point, size in zip(start, window))
            patch = torch.from_numpy(padded[(slice(None),) + slices][None]).to(device)
            probabilities, _, _ = model(patch)
            tile_prob = probabilities[0].float().cpu().numpy()
            probability_sum[(slice(None),) + slices] += tile_prob
            weights[(slice(None),) + slices] += 1.0
            tile_count += 1
            print(f"Inference tile {tile_count}: {start}", flush=True)
    averaged = probability_sum / np.maximum(weights, 1.0)
    crop = tuple(slice(before, before + length) for (before, _), length in zip(pads[1:], original_shape))
    return averaged[(slice(None),) + crop], tile_count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--result-json", required=True, type=Path)
    parser.add_argument("--modalities", nargs="+", choices=["flair", "t1", "t1ce", "t2"], default=["flair", "t1", "t1ce", "t2"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not args.input.is_file() or not args.weights.is_file():
        raise SystemExit("Input NIfTI and model checkpoint must both exist")
    if not args.modalities:
        raise SystemExit("At least one MRI modality is required")
    try:
        import nibabel as nib
        import numpy as np
        import torch
    except ImportError as exc:
        raise SystemExit("Install a matching PyTorch build and requirements-imaging.txt in the inference Python") from exc
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable in this Python environment")
    sys.path.insert(0, str(HDAL_SOURCE))
    from models import build_model

    image_nii = nib.load(str(args.input))
    image = np.asanyarray(image_nii.dataobj)
    if image.ndim != 4 or image.shape[-1] != 4:
        raise SystemExit(f"Expected MSD-style (X,Y,Z,4) NIfTI, got {image.shape}. Single NIfTI files are not converted automatically.")
    if not np.isfinite(image).all():
        raise SystemExit("Input volume contains NaN or infinity")
    # MSD channels are FLAIR,T1,T1gd,T2; the existing HDAL loader uses FLAIR,T1ce,T1,T2.
    source_channels = {"flair": 0, "t1": 1, "t1ce": 2, "t2": 3}
    model_order = ["flair", "t1ce", "t1", "t2"]
    modalities = set(args.modalities)
    channels = [normalize(image[..., source_channels[name]]) if name in modalities else np.zeros(image.shape[:3], dtype=np.float32) for name in model_order]
    tensor_array = np.stack(channels)
    model = build_model(inp_shape=(160, 192, 128))[1]
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_missing", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.to(args.device).eval()
    probs, tile_count = sliding_window_predict(model, tensor_array, args.device)
    masks = probs >= 0.5
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = args.output_dir / f"{args.input.name.removesuffix('.nii.gz')}_hdal_regions.nii.gz"
    output_mask = np.moveaxis(masks.astype(np.uint8), 0, -1)
    nib.save(nib.Nifti1Image(output_mask, image_nii.affine, image_nii.header.copy()), str(mask_path))
    weights_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    voxel_spacing = [float(value) for value in image_nii.header.get_zooms()[:3]]
    region_stats = {}
    for index, name in enumerate(["WT", "TC", "ET"]):
        coords = np.argwhere(masks[index])
        stats = {"positive_voxels": int(len(coords)), "mean_probability": float(probs[index][masks[index]].mean()) if len(coords) else 0.0}
        if len(coords):
            low, high = coords.min(axis=0), coords.max(axis=0)
            center = coords.mean(axis=0)
            world = image_nii.affine @ np.asarray([*center.tolist(), 1.0])
            stats.update({
                "bbox_min_voxel": [int(value) for value in low],
                "bbox_max_voxel_inclusive": [int(value) for value in high],
                "bounding_box_extent_mm": [round(float(high[axis] - low[axis] + 1) * voxel_spacing[axis], 3) for axis in range(3)],
                "centroid_voxel": [round(float(value), 3) for value in center],
                "centroid_world_mm": [round(float(value), 3) for value in world[:3]],
            })
        else:
            stats.update({"bbox_min_voxel": None, "bbox_max_voxel_inclusive": None,
                          "bounding_box_extent_mm": [0.0, 0.0, 0.0], "centroid_voxel": None,
                          "centroid_world_mm": None})
        region_stats[name] = stats
    result = {
        "schema_version": "hdal-mind.segmentation.v1",
        "model": "HDAL-SMU model_missing", "checkpoint_sha256": weights_hash,
        "input": {"name": args.input.name, "shape": list(image.shape),
                  "channel_order": ["FLAIR", "T1w", "T1gd", "T2w"]},
        "input_shape": list(image.shape), "channel_order_input": ["FLAIR", "T1w", "T1gd", "T2w"],
        "channel_order_model": model_order, "present_modalities": [name for name in model_order if name in modalities],
        "threshold": 0.5, "inference_mode": "50% overlap sliding windows, probability average", "inference_tiles": tile_count,
        "output_mask": str(mask_path.resolve()),
        "segmentation": {"mask_path": str(mask_path.resolve()), "format": "NIfTI-1 .nii.gz",
                         "shape": list(output_mask.shape), "region_channels": ["WT", "TC", "ET"], "threshold": 0.5},
        "mask_shape": list(output_mask.shape), "geometry": {"voxel_spacing_mm": voxel_spacing,
            "affine": [[float(value) for value in row] for row in image_nii.affine.tolist()],
            "coordinate_system": "NIfTI affine world coordinates; verify source orientation"},
        "regions": region_stats, "device": str(args.device),
        "clinical_interpretation": "Not provided; research segmentation output requires expert review."
    }
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
