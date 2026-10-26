$ErrorActionPreference = "Continue"

$SavePath = ".\output_v5"
$RunStart = Get-Date
$LogPath = Join-Path $SavePath "monitor_v5_extend.log"
$PidPath = Join-Path $SavePath "train_extend.pid"

function Write-MonitorLog($Message) {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -LiteralPath $LogPath -Value "$stamp $Message"
}

function Get-LatestEpochRow {
    $csv = Join-Path $SavePath "training_epochs.csv"
    if (-not (Test-Path -LiteralPath $csv)) {
        return $null
    }
    try {
        return Import-Csv -LiteralPath $csv | Select-Object -Last 1
    } catch {
        Write-MonitorLog "failed to read epoch csv: $($_.Exception.Message)"
        return $null
    }
}

function Start-Training {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $argsList = @(
        "train.py",
        "--datapath", "..\BraTS2018_Processed",
        "--savepath", $SavePath,
        "--resume", ".\output_v5\model_last.pth",
        "--num_epochs", "260",
        "--min_epochs", "80",
        "--convergence_patience", "12",
        "--extra_epochs_after_converged", "30",
        "--lr", "2e-4",
        "--hdal_lr", "5e-5",
        "--ale_warmup_epochs", "30",
        "--save_every", "5",
        "--plot_every", "2",
        
    )
    $proc = Start-Process -FilePath "python" `
        -ArgumentList $argsList `
        -WorkingDirectory (Get-Location) `
        -RedirectStandardOutput (Join-Path $SavePath "console_extend_watchdog_$stamp.log") `
        -RedirectStandardError (Join-Path $SavePath "console_extend_watchdog_$stamp.err") `
        -PassThru `
        -WindowStyle Hidden
    Set-Content -LiteralPath $PidPath -Value $proc.Id
    Write-MonitorLog "restarted training pid=$($proc.Id) from v5 model_last.pth"
}

Write-MonitorLog "monitor started run_start=$($RunStart.ToString('s'))"

while ($true) {
    Start-Sleep -Seconds 60

    $pidValue = $null
    if (Test-Path -LiteralPath $PidPath) {
        $pidValue = Get-Content -LiteralPath $PidPath -ErrorAction SilentlyContinue | Select-Object -First 1
    }
    $proc = $null
    if ($pidValue) {
        $proc = Get-Process -Id ([int]$pidValue) -ErrorAction SilentlyContinue
    }

    $row = Get-LatestEpochRow
    $epochText = if ($row) {
        "epoch=$($row.epoch) loss=$($row.epoch_loss) best=$($row.best_loss) best_epoch=$($row.best_epoch) no_improve=$($row.no_improve) stop_epoch=$($row.stop_epoch)"
    } else {
        "epoch=unknown"
    }

    if ($proc) {
        $gpu = ""
        try {
            $gpu = nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
        } catch {
            $gpu = "gpu=unavailable"
        }
        Write-MonitorLog "running pid=$($proc.Id) cpu=$([math]::Round($proc.CPU, 2)) gpu=[$gpu] $epochText"
        continue
    }

    $testCsv = Join-Path $SavePath "test_results.csv"
    $finishedAfterStart = $false
    if (Test-Path -LiteralPath $testCsv) {
        $finishedAfterStart = ((Get-Item -LiteralPath $testCsv).LastWriteTime -gt $RunStart)
    }
    if ($finishedAfterStart) {
        Write-MonitorLog "completed final test after run_start $epochText"
        break
    }

    Write-MonitorLog "process missing; restarting $epochText"
    Start-Training
}
