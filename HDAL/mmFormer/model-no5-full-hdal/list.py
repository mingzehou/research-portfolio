import os
import random

processed_vol_path = os.path.abspath('../BraTS2018_Processed/vol')

if not os.path.exists(processed_vol_path):
    print("错误：找不到处理后的 vol 文件夹，请先运行 preprocess.py")
else:
    names = [f.replace('_vol.npy', '') for f in os.listdir(processed_vol_path) if f.endswith('_vol.npy')]
    random.seed(1024)
    random.shuffle(names)

    split = int(len(names) * 0.8)
    with open('train3.txt', 'w') as f:
        f.write('\n'.join(names[:split]))
    with open('test3.txt', 'w') as f:
        f.write('\n'.join(names[split:]))

    print(f"索引生成成功！训练样本: {split}, 测试样本: {len(names) - split}")
