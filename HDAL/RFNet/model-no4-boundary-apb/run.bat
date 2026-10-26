@echo off
set pythonname=python

:: ==========================================
::               核心配置区域
:: ==========================================
set dataname=BRATS2020
set datapath=../data/BraTS2021_process
set savepath=output_2021_experiment_150epochs

:: 显卡设置 (如果你有多卡，可以改为 0,1)
set CUDA_VISIBLE_DEVICES=0

:: ==========================================
::       第一阶段：开始训练 (含自动测试)
:: ==========================================
echo.
echo ########################################################
echo #      Step 1: Start Training RFNet (150 Epochs)       #
echo ########################################################
echo Working Dir: %cd%
echo Data Path:   %datapath%
echo Save Path:   %savepath%
echo.

:: 运行训练命令
%pythonname% train.py ^
  --dataname %dataname% ^
  --datapath %datapath% ^
  --savepath %savepath% ^
  --batch_size 2 ^
  --lr 2e-4 ^
  --num_epochs 150 ^
  --iter_per_epoch 100 ^
  --region_fusion_start_epoch 15

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Training failed!
    pause
    exit /b %errorlevel%
)

:: ==========================================
::       第二阶段：手动测试 (已注释，不需要跑)
:: ==========================================
:: 如果你想单独测试某个模型文件，再取消注释运行下面这段
:: echo.
:: echo ########################################################
:: echo #      Step 2: Training Done! Starting Evaluation...   #
:: echo ########################################################
::
:: set resumepath=%savepath%/model_last.pth
::
:: %pythonname% train.py ^
::   --dataname %dataname% ^
::   --datapath %datapath% ^
::   --savepath %savepath% ^
::   --batch_size 1 ^
::   --resume %resumepath%

echo.
echo ========================================================
echo      All Process Completed Successfully!
echo ========================================================
pause