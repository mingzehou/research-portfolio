#!/usr/bin/env python3
                 

from itertools import combinations
import torch

MODALITY_NAMES = ['flair', 't1ce', 't1', 't2']
NUM_MODALITIES = 4


def _build_all_combinations():
    combos = []
    combos.append(tuple(range(NUM_MODALITIES)))
    for kept in combinations(range(NUM_MODALITIES), 3):
        combos.append(kept)
    for kept in combinations(range(NUM_MODALITIES), 2):
        combos.append(kept)
    for kept in combinations(range(NUM_MODALITIES), 1):
        combos.append(kept)
    return combos                         


ALL_COMBINATIONS = _build_all_combinations()


def combo_name(kept_indices):
    return '_'.join(MODALITY_NAMES[i] for i in kept_indices)


def apply_missing_mask(batch_x, kept_indices):
    masked = batch_x.clone()
    all_idx = set(range(NUM_MODALITIES))
    missing_idx = all_idx - set(kept_indices)
    for idx in missing_idx:
        masked[:, idx, ...] = 0.0
    return masked


def random_missing_combo(exclude_full=True):
    if exclude_full:
        combos = ALL_COMBINATIONS[1:]          
    else:
        combos = ALL_COMBINATIONS
    import random
    return random.choice(combos)
