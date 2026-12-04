#!/usr/bin/env python3
                 
import glob
import os
import random

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


ALL_MODALITIES = ["flair", "t1ce", "t1", "t2"]


class Brats2018(Dataset):
    def __init__(self, patients_dir, crop_size, train=True, normalization=True):
        self.patients_dir = patients_dir
        self.train = train
        self.crop_size = crop_size
        self.normalization = normalization

    def __len__(self):
        return len(self.patients_dir)

    def __getitem__(self, index):
        patient_dir = self.patients_dir[index]
        patient_id = os.path.split(patient_dir)[-1]
        volumes = []
        for mode in ALL_MODALITIES:
            volume_path = os.path.join(patient_dir, patient_id + "_" + mode + ".nii")
            volume = nib.load(volume_path).get_fdata()
            if self.normalization:
                volume = self.normalize(volume)
            volumes.append(volume)

        seg_path = os.path.join(patient_dir, patient_id + "_seg.nii")
        seg_volume = nib.load(seg_path).get_fdata()
        volume, seg_volume = self.aug_sample(volumes, seg_volume)

        wt_volume = seg_volume > 0
        tc_volume = np.logical_or(seg_volume == 1, seg_volume == 4)
        et_volume = seg_volume == 4
        regions = np.concatenate(
            [wt_volume, tc_volume, et_volume], axis=0
        ).astype("float32")

        return (
            torch.tensor(volume.copy(), dtype=torch.float32),
            torch.tensor(regions.copy(), dtype=torch.float32),
        )

    def aug_sample(self, volumes, mask):
        x = np.stack(volumes, axis=0)
        y = np.expand_dims(mask, axis=0)
        if self.train:
            x, y = self.random_crop(x, y)
            for axis in (1, 2, 3):
                if random.random() < 0.5:
                    x = np.flip(x, axis=axis)
                    y = np.flip(y, axis=axis)
        else:
            x, y = self.center_crop(x, y)
        return x, y

    def random_crop(self, x, y):
        crop_size = self.crop_size
        height, width, depth = x.shape[-3:]
        sx = random.randint(0, height - crop_size[0] - 1)
        sy = random.randint(0, width - crop_size[1] - 1)
        sz = random.randint(0, depth - crop_size[2] - 1)
        return (
            x[:, sx : sx + crop_size[0], sy : sy + crop_size[1], sz : sz + crop_size[2]],
            y[:, sx : sx + crop_size[0], sy : sy + crop_size[1], sz : sz + crop_size[2]],
        )

    def center_crop(self, x, y):
        crop_size = self.crop_size
        height, width, depth = x.shape[-3:]
        sx = (height - crop_size[0] - 1) // 2
        sy = (width - crop_size[1] - 1) // 2
        sz = (depth - crop_size[2] - 1) // 2
        return (
            x[:, sx : sx + crop_size[0], sy : sy + crop_size[1], sz : sz + crop_size[2]],
            y[:, sx : sx + crop_size[0], sy : sy + crop_size[1], sz : sz + crop_size[2]],
        )

    def normalize(self, x, epsilon=1e-8):
        mask = x > 0
        if not np.any(mask):
            return x.astype("float32")
        out = x.astype("float32")
        out[mask] = (out[mask] - out[mask].mean()) / (out[mask].std() + epsilon)
        return out


def split_dataset(data_root, test_p):
    patients_dir = glob.glob(os.path.join(data_root, "*GG", "Brats18*"))
    patients_dir.sort()
    n_val = int(len(patients_dir) * test_p)
    return patients_dir[n_val:], patients_dir[:n_val]


def make_data_loaders(config):
    train_list, val_list = split_dataset(config["path_to_data"], float(config["test_p"]))
    crop_size = tuple(config.get("inputshape", [160, 192, 128]))
    num_workers = int(config.get("num_workers", 0))
    train_ds = Brats2018(train_list, crop_size=crop_size, train=True)
    val_ds = Brats2018(val_list, crop_size=crop_size, train=False)
    return {
        "train": DataLoader(
            train_ds,
            batch_size=int(config["batch_size_tr"]),
            num_workers=num_workers,
            pin_memory=True,
            shuffle=True,
        ),
        "eval": DataLoader(
            val_ds,
            batch_size=int(config["batch_size_va"]),
            num_workers=num_workers,
            pin_memory=True,
            shuffle=False,
        ),
    }
