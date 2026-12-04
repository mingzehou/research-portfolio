import argparse
import os

import medpy.io as medio
import numpy as np


def sup_128(xmin, xmax):
    if xmax - xmin < 128:
        ecart = int((128 - (xmax - xmin)) / 2)
        xmax = xmax + ecart + 1
        xmin = xmin - ecart
    if xmin < 0:
        xmax -= xmin
        xmin = 0
    return xmin, xmax


def crop(vol):
    if len(vol.shape) == 4:
        vol = np.amax(vol, axis=0)
    x_nonzeros, y_nonzeros, z_nonzeros = np.where(vol != 0)
    if len(x_nonzeros) == 0:
        return 0, 128, 0, 128, 0, 128
    x_min, x_max = sup_128(np.amin(x_nonzeros), np.amax(x_nonzeros))
    y_min, y_max = sup_128(np.amin(y_nonzeros), np.amax(y_nonzeros))
    z_min, z_max = sup_128(np.amin(z_nonzeros), np.amax(z_nonzeros))
    return x_min, x_max, y_min, y_max, z_min, z_max


def normalize(vol):
    mask = vol.sum(0) > 0
    for k in range(4):
        x = vol[k, ...]
        y = x[mask]
        if len(y) > 0:
            x = (x - y.mean()) / (y.std() + 1e-8)
        vol[k, ...] = x
    return vol


def load_nii_flexible(case_path, case_id, suffix):
    for ext in [".nii", ".nii.gz"]:
        full_path = os.path.join(case_path, f"{case_id}_{suffix}{ext}")
        if os.path.exists(full_path):
            data, _ = medio.load(full_path)
            return data
    raise FileNotFoundError(f"Missing {case_id}_{suffix}.nii or .nii.gz")


def process(src_root, tar_path):
    os.makedirs(os.path.join(tar_path, "vol"), exist_ok=True)
    os.makedirs(os.path.join(tar_path, "seg"), exist_ok=True)

    count = 0
    for root, _, files in os.walk(src_root):
        case_id = os.path.basename(root)
        has_flair = any(f.startswith(case_id) and "_flair.nii" in f for f in files)
        if not has_flair:
            continue

        count += 1
        prefix = "HGG_" if "HGG" in root.upper() else "LGG_"
        print(f"[{count}] Processing {case_id}")

        try:
            flair = load_nii_flexible(root, case_id, "flair")
            t1ce = load_nii_flexible(root, case_id, "t1ce")
            t1 = load_nii_flexible(root, case_id, "t1")
            t2 = load_nii_flexible(root, case_id, "t2")
            vol = np.stack((flair, t1ce, t1, t2), axis=0).astype(np.float32)
            x_min, x_max, y_min, y_max, z_min, z_max = crop(vol)
            vol1 = normalize(vol[:, x_min:x_max, y_min:y_max, z_min:z_max])
            vol1 = vol1.transpose(1, 2, 3, 0)

            seg = load_nii_flexible(root, case_id, "seg")
            seg1 = seg[x_min:x_max, y_min:y_max, z_min:z_max].astype(np.uint8)
            seg1[seg1 == 4] = 3

            np.save(os.path.join(tar_path, "vol", f"{prefix}{case_id}_vol.npy"), vol1)
            np.save(os.path.join(tar_path, "seg", f"{prefix}{case_id}_seg.npy"), seg1)
        except Exception as exc:
            print(f"Failed to process {case_id}: {exc}")

    print(f"Processed {count} cases into {tar_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess BraTS2018 data for mmFormer.")
    parser.add_argument("--src-root", default="../BraTS2018_Raw/MICCAI_BraTS_2018_Data_Training")
    parser.add_argument("--tar-path", default="../BraTS2018_Processed")
    args = parser.parse_args()
    process(args.src_root, args.tar_path)
