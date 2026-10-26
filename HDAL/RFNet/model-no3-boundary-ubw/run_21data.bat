@echo off
set pythonname=python

:: 配置必须和训练时一样
set dataname=BRATS2020
set datapath=../data/BraTS2021_process
set savepath=./logs/exp_brats2021_adaptive_loss
set resumepath=%savepath%/model_last.pth

set CUDA_VISIBLE_DEVICES=0

echo ===========================================
echo      开始继续测试 (无需重训)
echo ===========================================

%pythonname% train.py ^
  --batch_size 1 ^
  --datapath %datapath% ^
  --savepath %savepath% ^
  --resume %resumepath% ^
  --dataname %dataname%

pause