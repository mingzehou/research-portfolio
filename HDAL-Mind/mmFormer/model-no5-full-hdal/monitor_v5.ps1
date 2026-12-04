$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$SavePath = Join-Path $Root "output_v5"
$PidFile = Join-Path $SavePath "train.pid"
$MonitorLog = Join-Path $SavePath "monitor_v5.log"
$Python = "python"

$TrainArgs = @(
    "train.py",
    "--datapath", "..\BraTS2018_Processed",
    "--resume", ".\output_v5\model_last.pth",
    "--savepath", ".\output_v5",
    "--num_epochs", "220",
    "--min_epochs", "80",
    "--convergence_patience", "12",
    "--extra_epochs_after_converged", "30",
    "--lr", "2e-4",
    "--hdal_lr", "5e-5",
    "--ale_warmup_epochs", "30",
    "--save_every", "5",
    "--plot_every", "2",
    
)

function Write-MonitorLog {
    param([string]$Message)
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -Path $MonitorLog -Value "$stamp $Message"
}

function Get-TrainProcess {
    if (-not (Test-Path $PidFile)) {
        return $null
    }
    $rawPid = Get-Content -Path $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($rawPid)) {
        return $null
    }
    return Get-Process -Id ([int]$rawPid) -ErrorAction SilentlyContinue
}

function Get-LatestEpochLine {
    $epochCsv = Join-Path $SavePath "training_epochs.csv"
    if (-not (Test-Path $epochCsv)) {
        return "epoch_csv=missing"
    }
    return Get-Content -Path $epochCsv -Tail 1 -ErrorAction SilentlyContinue
}

function Get-GpuLine {
    try {
        return (& nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader 2>$null) -join " | "
    } catch {
        return "gpu=unavailable"
    }
}

function Start-Training {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $stdout = Join-Path $SavePath "console_watchdog_$stamp.log"
    $stderr = Join-Path $SavePath "console_watchdog_$stamp.err"
    $proc = Start-Process -FilePath $Python -ArgumentList $TrainArgs -WorkingDirectory $Root -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru -WindowStyle Hidden
    Set-Content -Path $PidFile -Value $proc.Id
    Write-MonitorLog "restarted pid=$($proc.Id) stderr=$stderr"
}

Write-MonitorLog "watchdog started root=$Root"

while ($true) {
    $proc = Get-TrainProcess
    $done = Test-Path (Join-Path $SavePath "test_results.csv")
    $epochLine = Get-LatestEpochLine
    $gpuLine = Get-GpuLine

    if ($proc) {
        Write-MonitorLog "running pid=$($proc.Id) cpu=$([math]::Round($proc.CPU, 2)) gpu=[$gpuLine] epoch=[$epochLine]"
    } elseif ($done) {
        Write-MonitorLog "completed test_results.csv present epoch=[$epochLine]"
        break
    } else {
        Write-MonitorLog "process_missing gpu=[$gpuLine] epoch=[$epochLine]"
        if (Test-Path (Join-Path $SavePath "model_last.pth")) {
            Start-Training
        } else {
            Write-MonitorLog "model_last.pth missing; cannot restart"
        }
    }

    Start-Sleep -Seconds 60
}
