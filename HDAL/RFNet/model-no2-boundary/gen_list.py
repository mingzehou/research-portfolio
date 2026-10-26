import os
import random

data_path = './data/BraTS2021_process/vol'
output_path = './data/BraTS2021_process'

files = os.listdir(data_path)
names = [f.replace('_vol.npy', '') for f in files if f.endswith('_vol.npy')]
names.sort()

random.seed(42)
random.shuffle(names)
split = int(len(names) * 0.9)
train_names = names[:split]
test_names = names[split:]

with open(os.path.join(output_path, 'train.txt'), 'w') as f:
    f.write('\n'.join(train_names))

with open(os.path.join(output_path, 'test.txt'), 'w') as f:
    f.write('\n'.join(test_names))

print(f"列表生成完毕！\n保存路径: {output_path}")
print(f"训练集: {len(train_names)} 例")
print(f"测试集: {len(test_names)} 例")
