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


def load_case(case_dir, case_id, suffix):
    for ext in [".nii.gz", ".nii"]:
        path = os.path.join(case_dir, f"{case_id}_{suffix}{ext}")
        if os.path.exists(path):
            data, _ = medio.load(path)
            return data
    raise FileNotFoundError(f"Missing {case_id}_{suffix}.nii(.gz)")


def process(src_path, tar_path):
    os.makedirs(os.path.join(tar_path, "vol"), exist_ok=True)
    os.makedirs(os.path.join(tar_path, "seg"), exist_ok=True)

    names = sorted(name for name in os.listdir(src_path) if os.path.isdir(os.path.join(src_path, name)))
    for file_name in names:
        print(file_name)
        case_dir = os.path.join(src_path, file_name)
        flair = load_case(case_dir, file_name, "flair")
        t1ce = load_case(case_dir, file_name, "t1ce")
        t1 = load_case(case_dir, file_name, "t1")
        t2 = load_case(case_dir, file_name, "t2")

        vol = np.stack((flair, t1ce, t1, t2), axis=0).astype(np.float32)
        x_min, x_max, y_min, y_max, z_min, z_max = crop(vol)
        vol1 = normalize(vol[:, x_min:x_max, y_min:y_max, z_min:z_max]).transpose(1, 2, 3, 0)

        seg = load_case(case_dir, file_name, "seg").astype(np.uint8)
        seg1 = seg[x_min:x_max, y_min:y_max, z_min:z_max]
        seg1[seg1 == 4] = 3

        np.save(os.path.join(tar_path, "vol", f"{file_name}_vol.npy"), vol1)
        np.save(os.path.join(tar_path, "seg", f"{file_name}_seg.npy"), seg1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess BraTS data for RFNet.")
    parser.add_argument("--src-path", default="../21data")
    parser.add_argument("--tar-path", default="../data/BraTS2021_process")
    args = parser.parse_args()
    process(args.src_path, args.tar_path)
