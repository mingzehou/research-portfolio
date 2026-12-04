#!/bin/bash

# 1. 创建 Conda 环境 (推荐使用 Python 3.8)
conda create -n brats_fusion python=3.8 -y

# 2. 激活环境
source activate brats_fusion
# 如果是 Windows 或某些 shell，使用: conda activate brats_fusion

# 3. 安装 PyTorch (根据你的显卡驱动选择版本，这里推荐较为稳定的 1.12.1 配合 CUDA 11.3)
# 如果你的显卡是 30系/40系，建议安装 CUDA 11.x 或 12.x 版本
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch -y

# 4. 安装科学计算库
pip install numpy scipy pandas matplotlib

# 5. 安装医学影像处理库
# medpy 安装有时会依赖编译环境，conda 安装通常更稳定
conda install -c conda-forge medpy -y
pip install nibabel SimpleITK

# 6. 安装辅助工具
pip install tensorboard pyyaml tqdm

echo "=== 环境配置完成 ==="
echo "请使用 'conda activate brats_fusion' 激活环境"