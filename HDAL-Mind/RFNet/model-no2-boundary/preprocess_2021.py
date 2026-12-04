import os
import random
import numpy as np
import nibabel as nib
from tqdm import tqdm

src_path = '../21data'

tar_path = '../data/BraTS2021_process'

split_ratio = [0.8, 0.1, 0.1]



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
    assert len(vol.shape) == 3

    x_nonzeros, y_nonzeros, z_nonzeros = np.where(vol != 0)

    if len(x_nonzeros) == 0:
        return 0, vol.shape[0], 0, vol.shape[1], 0, vol.shape[2]

    x_min, x_max = np.amin(x_nonzeros), np.amax(x_nonzeros)
    y_min, y_max = np.amin(y_nonzeros), np.amax(y_nonzeros)
    z_min, z_max = np.amin(z_nonzeros), np.amax(z_nonzeros)

    x_min, x_max = sup_128(x_min, x_max)
    y_min, y_max = sup_128(y_min, y_max)
    z_min, z_max = sup_128(z_min, z_max)

    return x_min, x_max, y_min, y_max, z_min, z_max


def normalize(vol):
    mask = vol.sum(0) > 0
    for k in range(4):
        x = vol[k, ...]
        y = x[mask]
        x = (x - y.mean()) / (y.std() + 1e-8)
        vol[k, ...] = x
    return vol


def save_list(filename, data_list):
    filepath = os.path.join(tar_path, filename)
    with open(filepath, 'w') as f:
        f.write('\n'.join(data_list))
    print(f"列表已保存: {filepath} (共 {len(data_list)} 例)")


def split_dataset(all_cases):
    random.seed(42)                       
    random.shuffle(all_cases)

    total = len(all_cases)
    n_train = int(total * split_ratio[0])
    n_val = int(total * split_ratio[1])

    train_list = all_cases[:n_train]
    val_list = all_cases[n_train:n_train + n_val]
    test_list = all_cases[n_train + n_val:]

    return train_list, val_list, test_list


def process():
    print(f"源路径: {os.path.abspath(src_path)}")
    print(f"目标路径: {os.path.abspath(tar_path)}")

    if not os.path.exists(src_path):
        raise FileNotFoundError(f"找不到源文件夹: {src_path}")

    os.makedirs(os.path.join(tar_path, 'vol'), exist_ok=True)
    os.makedirs(os.path.join(tar_path, 'seg'), exist_ok=True)

    all_cases = [d for d in os.listdir(src_path) if os.path.isdir(os.path.join(src_path, d))]
    print(f"共发现 {len(all_cases)} 个病例文件夹。")

    print("\n正在划分数据集 (Train/Val/Test)...")
    train_ids, val_ids, test_ids = split_dataset(all_cases)

    save_list('train.txt', train_ids)
    save_list('val.txt', val_ids)
    save_list('test.txt', test_ids)

    print("\n开始处理影像数据并保存为 .npy ...")

    process_list = train_ids + val_ids + test_ids

    for case_name in tqdm(process_list):
        case_dir = os.path.join(src_path, case_name)

        try:
            flair = nib.load(os.path.join(case_dir, f'{case_name}_flair.nii.gz')).get_fdata()
            t1ce = nib.load(os.path.join(case_dir, f'{case_name}_t1ce.nii.gz')).get_fdata()
            t1 = nib.load(os.path.join(case_dir, f'{case_name}_t1.nii.gz')).get_fdata()
            t2 = nib.load(os.path.join(case_dir, f'{case_name}_t2.nii.gz')).get_fdata()
            seg = nib.load(os.path.join(case_dir, f'{case_name}_seg.nii.gz')).get_fdata()
        except FileNotFoundError as e:
            print(f"\n[跳过] {case_name}: 文件缺失 -> {e}")
            continue
        except Exception as e:
            print(f"\n[错误] {case_name}: 读取出错 -> {e}")
            continue

        vol = np.stack((flair, t1ce, t1, t2), axis=0).astype(np.float32)

        x_min, x_max, y_min, y_max, z_min, z_max = crop(vol)

        vol1 = normalize(vol[:, x_min:x_max, y_min:y_max, z_min:z_max])

        vol1 = vol1.transpose(1, 2, 3, 0)

        seg = seg.astype(np.uint8)
        seg1 = seg[x_min:x_max, y_min:y_max, z_min:z_max]

        seg1[seg1 == 4] = 3

        np.save(os.path.join(tar_path, 'vol', f'{case_name}_vol.npy'), vol1)
        np.save(os.path.join(tar_path, 'seg', f'{case_name}_seg.npy'), seg1)

    print("\n================ 处理完成 ================")
    print(f"数据已保存至: {tar_path}")
    print(f"划分列表: train.txt, val.txt, test.txt 已生成")


if __name__ == '__main__':
    process()
