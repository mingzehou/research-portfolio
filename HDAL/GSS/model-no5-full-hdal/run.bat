@echo off
chcp 65001 >nul
echo ========================================
echo    GSS 训练 + 测试脚本（从头训练）
echo ========================================

call conda activate GSS

set DATANAME=BRATS2020
set DATAPATH=../BRATS2020_Training_none_npy

:: ============================================================
:: 训练阶段
:: ============================================================

echo.
echo [1/5] 训练 output_2020_GSS_0（从头训练）
python train_GSS.py ^
    --batch_size=2 ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_0 ^
    --num_epochs 100 ^
    --lr 2e-4 ^
    --region_fusion_start_epoch 20 ^
    --dataname %DATANAME%
if errorlevel 1 (echo [ERROR] 第一阶段训练失败 & pause & exit /b 1)

echo.
echo [2/5] 训练 output_2020_GSS_1
python train_GSS.py ^
    --batch_size=2 ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_1 ^
    --num_epochs 100 ^
    --lr 2e-4 ^
    --region_fusion_start_epoch 20 ^
    --dataname %DATANAME% ^
    --pretrain ./output_2020_GSS_0/model_last.pth
if errorlevel 1 (echo [ERROR] 第二阶段训练失败 & pause & exit /b 1)

echo.
echo [3/5] 训练 output_2020_GSS_2
python train_GSS.py ^
    --batch_size=2 ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_2 ^
    --num_epochs 100 ^
    --lr 2e-4 ^
    --region_fusion_start_epoch 20 ^
    --dataname %DATANAME% ^
    --pretrain ./output_2020_GSS_1/model_last.pth
if errorlevel 1 (echo [ERROR] 第三阶段训练失败 & pause & exit /b 1)

echo.
echo [4/5] 训练 output_2020_GSS_3
python train_GSS.py ^
    --batch_size=2 ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_3 ^
    --num_epochs 100 ^
    --lr 2e-4 ^
    --region_fusion_start_epoch 20 ^
    --dataname %DATANAME% ^
    --pretrain ./output_2020_GSS_2/model_last.pth
if errorlevel 1 (echo [ERROR] 第四阶段训练失败 & pause & exit /b 1)

echo.
echo [5/5] 训练 output_2020_GSS_4
python train_GSS.py ^
    --batch_size=2 ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_4 ^
    --num_epochs 100 ^
    --lr 2e-4 ^
    --region_fusion_start_epoch 20 ^
    --dataname %DATANAME% ^
    --pretrain ./output_2020_GSS_3/model_last.pth
if errorlevel 1 (echo [ERROR] 第五阶段训练失败 & pause & exit /b 1)

echo.
echo ========================================
echo    全部训练完成，开始测试
echo ========================================

:: ============================================================
:: 测试阶段
:: ============================================================

echo.
echo [测试 1/5] 测试 output_2020_GSS_0
python train_GSS.py ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_0 ^
    --dataname %DATANAME% ^
    --resume ./output_2020_GSS_0/model_last.pth
if errorlevel 1 (echo [WARN] GSS_0 测试失败，继续下一阶段)

echo.
echo [测试 2/5] 测试 output_2020_GSS_1
python train_GSS.py ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_1 ^
    --dataname %DATANAME% ^
    --resume ./output_2020_GSS_1/model_last.pth
if errorlevel 1 (echo [WARN] GSS_1 测试失败，继续下一阶段)

echo.
echo [测试 3/5] 测试 output_2020_GSS_2
python train_GSS.py ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_2 ^
    --dataname %DATANAME% ^
    --resume ./output_2020_GSS_2/model_last.pth
if errorlevel 1 (echo [WARN] GSS_2 测试失败，继续下一阶段)

echo.
echo [测试 4/5] 测试 output_2020_GSS_3
python train_GSS.py ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_3 ^
    --dataname %DATANAME% ^
    --resume ./output_2020_GSS_3/model_last.pth
if errorlevel 1 (echo [WARN] GSS_3 测试失败，继续下一阶段)

echo.
echo [测试 5/5] 测试 output_2020_GSS_4
python train_GSS.py ^
    --datapath %DATAPATH% ^
    --savepath output_2020_GSS_4 ^
    --dataname %DATANAME% ^
    --resume ./output_2020_GSS_4/model_last.pth
if errorlevel 1 (echo [WARN] GSS_4 测试失败)

echo.
echo ========================================
echo    全部完成！
echo    各阶段指标保存位置：
echo      output_2020_GSS_0\metrics\summary.csv
echo      output_2020_GSS_1\metrics\summary.csv
echo      output_2020_GSS_2\metrics\summary.csv
echo      output_2020_GSS_3\metrics\summary.csv
echo      output_2020_GSS_4\metrics\summary.csv
echo ========================================
pause