@echo off
echo ==========================================
echo       正在配置 RFNet Windows 环境
echo ==========================================

:: 1. 创建环境
call conda create -n RF python=3.8 -y

:: 2. 激活环境 (在脚本中需要使用 call)
call conda activate RF

:: 3. 安装 PyTorch
echo 正在安装 PyTorch...
call conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch -y

:: 4. 安装常用库
echo 正在安装依赖库...
pip install numpy scipy pandas matplotlib tqdm pyyaml tensorboard nibabel SimpleITK

:: 5. 安装 MedPy (尝试 pip，如果失败建议手动用 conda-forge)
pip install medpy

echo ==========================================
echo          环境配置完成！
echo 请输入: conda activate brats_fusion 进入环境
echo ==========================================
pause

"""
conda install -c conda-forge simpleitk -y
pip install medpy -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install numpy nibabel tqdm -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install tensorboard -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install six -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install PyYAML -i https://pypi.tuna.tsinghua.edu.cn/simple

"""
