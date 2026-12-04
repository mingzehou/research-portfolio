@echo off
echo Activiting environment...
call conda activate mm

:: Set variables
set DATANAME=BRATS2018
set DATAPATH=../BraTS2018_Processed
set SAVEPATH=./output
set RESUME=./output/model_last.pth

:: Create output directory if not exists
if not exist "%SAVEPATH%" mkdir "%SAVEPATH%"

echo ------------------------------------------------
echo Step 1: Training (200 epochs)...
echo ------------------------------------------------

python train.py --batch_size 1 --datapath "%DATAPATH%" --savepath "%SAVEPATH%" --num_epochs 200 --dataname %DATANAME%

if %errorlevel% neq 0 (
    echo Error during training!
    pause
    exit /b
)

echo ------------------------------------------------
echo Step 2: Testing (Resume from model_last.pth)...
echo ------------------------------------------------

python train.py --batch_size 1 --datapath "%DATAPATH%" --savepath "%SAVEPATH%" --num_epochs 0 --dataname %DATANAME% --resume "%RESUME%"

echo ====================================================
echo All Done!
echo ====================================================
pause