@echo off
setlocal enabledelayedexpansion

echo ====================================================
echo MMFormer 环境一键配置脚本 (Windows 版)
echo ====================================================

:: 1. 检查 Conda 是否可用
call conda --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Anaconda/Miniconda，请先安装并在 Conda Prompt 中运行。
    pause
    exit /b
)

:: 2. 创建并激活环境
set ENV_NAME=mm
echo [1/3] 正在创建 Conda 环境: %ENV_NAME% (Python 3.9)...
call conda create -n %ENV_NAME% python=3.9 -y
:: 注意：bat脚本中激活环境需要用到 call conda
call conda activate %ENV_NAME%

:: 3. 安装 PyTorch (使用官方离线链，镜像源通常不包含大体积的 CUDA 依赖)
echo [2/3] 正在安装 PyTorch 核心库 (CUDA 12.1)...
call pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

:: 4. 安装项目依赖库 (使用清华镜像源)
echo [3/3] 正在通过清华镜像源安装依赖项...
set TUNA=https://pypi.tuna.tsinghua.edu.cn/simple

call pip install nibabel MedPy scipy SimpleITK tensorboard pyyaml scikit-image pandas matplotlib tqdm -i %TUNA%

:: 5. 创建必要的目录结构
echo [*] 正在初始化项目目录结构...
if not exist "data\vol" mkdir "data\vol"
if not exist "data\seg" mkdir "data\seg"
if not exist "checkpoints" mkdir "checkpoints"

echo ====================================================
echo 环境配置完成！
echo.
echo 激活环境:   conda activate %ENV_NAME%
echo 运行预处理: python preprocess.py
echo 开始训练:   python train.py --datapath "./data" --savepath "./checkpoints"
echo ====================================================
pause