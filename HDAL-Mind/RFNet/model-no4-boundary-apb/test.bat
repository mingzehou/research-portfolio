@echo off
set pythonname=python

:: 这里填你之前的路径配置
set dataname=BRATS2020
set datapath=../data/BraTS2021_process
set savepath=output_2021_experiment_150epochs
set CUDA_VISIBLE_DEVICES=0

echo.
echo ########################################################
echo #      Resuming Evaluation Only                        #
echo ########################################################

:: 指向你刚刚训练好的模型
set resumepath=%savepath%/model_last.pth

:: 运行测试命令
%pythonname% train.py ^
  --dataname %dataname% ^
  --datapath %datapath% ^
  --savepath %savepath% ^
  --batch_size 1 ^
  --resume %resumepath%

pause