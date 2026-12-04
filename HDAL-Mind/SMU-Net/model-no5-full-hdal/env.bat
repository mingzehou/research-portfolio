@echo off
chcp 65001 >nul
echo ========================================
echo   SMUNet 环境配置脚本 (RTX 4090)
echo ========================================
echo.

:: 检查 conda 是否存在
where conda >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到 conda，请先安装 Anaconda 或 Miniconda
    pause
    exit /b 1
)

:: 第一步：创建环境
echo [1/4] 创建 conda 环境 SMU (python=3.9)...
conda create -n SMU python=3.9 -y
if %errorlevel% neq 0 (
    echo [错误] 创建环境失败
    pause
    exit /b 1
)
echo [OK] 环境创建成功
echo.

:: 第二步：激活环境
echo [2/4] 激活环境...
call conda activate SMU
if %errorlevel% neq 0 (
    echo [错误] 激活环境失败
    pause
    exit /b 1
)
echo [OK] 环境已激活
echo.

:: 第三步：安装 PyTorch（CUDA 11.8，适配 4090）
echo [3/4] 安装 PyTorch 2.0.1 + CUDA 11.8（约2GB，请耐心等待）...
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
if %errorlevel% neq 0 (
    echo [错误] PyTorch 安装失败
    pause
    exit /b 1
)
echo [OK] PyTorch 安装完成
echo.

:: 第四步：安装其他依赖
echo [4/4] 安装项目依赖...
pip install nibabel==4.0.2 numpy==1.24.3 matplotlib==3.7.2 opencv-python==4.8.0.76 Pillow==10.0.0 scikit-learn==1.3.0 PyYAML==6.0.1 jupyter notebook ipykernel tqdm
if %errorlevel% neq 0 (
    echo [错误] 依赖安装失败
    pause
    exit /b 1
)
echo [OK] 依赖安装完成
echo.

:: 注册 Jupyter kernel
python -m ipykernel install --user --name SMU --display-name "SMU"
echo [OK] Kernel 注册完成
echo.

:: 验证环境
echo ========================================
echo   验证环境
echo ========================================
python -c "import torch, nibabel, numpy, cv2, yaml; print('PyTorch :', torch.__version__); print('CUDA    :', torch.cuda.is_available()); print('GPU     :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '未检测到'); print('OK!' if torch.cuda.is_available() else '警告：未检测到GPU')"

echo.
echo ========================================
echo   完成！使用方法：
echo   1. conda activate SMU
echo   2. jupyter notebook
echo   3. 选择 kernel: SMU
echo ========================================
echo.
pause