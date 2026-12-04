# coding=utf-8
import argparse
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
import models
from data.datasets_nii import Brats_loadall_test_nii
from data.transforms import *
from predict import test_softmax


def auto_generate_test_txt(datapath):
    vol_path = os.path.join(datapath, 'vol')
    txt_path = os.path.join(datapath, 'test.txt')

    if not os.path.exists(vol_path):
        print(f"❌ 严重错误：连数据文件夹 {vol_path} 都没找到！")
        return False

    print(f"⚠️ 未找到 {txt_path}，正在自动扫描数据目录...")

    files = os.listdir(vol_path)
    names = [f.replace('_vol.npy', '') for f in files if f.endswith('_vol.npy')]
    names.sort()

    if len(names) == 0:
        print("❌ 错误：vol 文件夹里是空的，没有 .npy 文件！")
        return False

    with open(txt_path, 'w') as f:
        f.write('\n'.join(names))

    print(f"✅ 自动生成成功！共找到 {len(names)} 个病例，已保存为 test.txt")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Path to model_last.pth')
    parser.add_argument('--datapath', default='../data/BraTS2021_process', type=str)
    parser.add_argument('--output_csv', default='15_scenarios_result.csv', type=str)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    device = torch.device('cuda')

    print(f"Loading model from: {args.model_path}")
    model = models.Model(num_cls=4)
    model = nn.DataParallel(model).cuda()

    if os.path.exists(args.model_path):
        checkpoint = torch.load(args.model_path)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        print(f"✅ Model loaded successfully")
    else:
        print(f"❌ Error: Model file not found at {args.model_path}")
        return

    test_transforms = 'Compose([NumpyType((np.float32, np.int64)),])'

    test_txt_path = os.path.join(args.datapath, 'test.txt')
    if not os.path.exists(test_txt_path):
        success = auto_generate_test_txt(args.datapath)
        if not success:
            return            

    test_set = Brats_loadall_test_nii(transforms=test_transforms, root=args.datapath, test_file='test.txt')
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    mask_definitions = {
        '01_Only_FLAIR': [True, False, False, False],
        '02_Only_T1ce': [False, True, False, False],
        '03_Only_T1': [False, False, True, False],
        '04_Only_T2': [False, False, False, True],
        '05_FLAIR_T1ce': [True, True, False, False],
        '06_FLAIR_T1': [True, False, True, False],
        '07_FLAIR_T2': [True, False, False, True],
        '08_T1ce_T1': [False, True, True, False],
        '09_T1ce_T2': [False, True, False, True],
        '10_T1_T2': [False, False, True, True],
        '11_Drop_T2': [True, True, True, False],
        '12_Drop_T1': [True, True, False, True],
        '13_Drop_T1ce': [True, False, True, True],
        '14_Drop_FLAIR': [False, True, True, True],
        '15_Full': [True, True, True, True]
    }

    results = []
    print("\n" + "=" * 60)
    print("🚀 Starting Comprehensive Evaluation on 15 Scenarios")
    print("=" * 60)

    for scenario_name, mask_list in mask_definitions.items():
        print(f"Testing: {scenario_name:<20} Mask: {mask_list}")

        mask_tensor = torch.tensor(mask_list).bool()

        scores = test_softmax(test_loader, model, feature_mask=mask_tensor)

        dice_wt, dice_tc, dice_et = scores[0], scores[1], scores[2]
        hd95_wt, hd95_tc, hd95_et = -1, -1, -1

        if len(scores) >= 6:
            hd95_wt, hd95_tc, hd95_et = scores[3], scores[4], scores[5]

        dice_avg = (dice_wt + dice_tc + dice_et) / 3.0
        hd95_avg = (hd95_wt + hd95_tc + hd95_et) / 3.0 if hd95_wt != -1 else -1

        row = {
            'Scenario': scenario_name,
            'Dice_Avg': dice_avg,
            'HD95_Avg': hd95_avg,
            'Dice_WT': dice_wt, 'Dice_TC': dice_tc, 'Dice_ET': dice_et,
            'HD95_WT': hd95_wt, 'HD95_TC': hd95_tc, 'HD95_ET': hd95_et,
            'Mask_FLAIR': int(mask_list[0]),
            'Mask_T1ce': int(mask_list[1]),
            'Mask_T1': int(mask_list[2]),
            'Mask_T2': int(mask_list[3])
        }
        results.append(row)

        print(f"   -> Dice Avg: {dice_avg:.4f} | HD95 Avg: {hd95_avg:.4f}")

    df = pd.DataFrame(results)
    df = df.sort_values('Scenario')

    cols = ['Scenario', 'Dice_Avg', 'HD95_Avg',
            'Dice_WT', 'Dice_TC', 'Dice_ET',
            'HD95_WT', 'HD95_TC', 'HD95_ET',
            'Mask_FLAIR', 'Mask_T1ce', 'Mask_T1', 'Mask_T2']
    df = df[cols]

    df.to_csv(args.output_csv, index=False)
    print("\n" + "=" * 60)
    print(f"✅ Evaluation Complete! Results saved to: {args.output_csv}")
    print("=" * 60)

    print(df[['Scenario', 'Dice_Avg', 'HD95_Avg', 'Dice_WT', 'Dice_TC', 'Dice_ET']].to_string(index=False))


if __name__ == '__main__':
    main()
