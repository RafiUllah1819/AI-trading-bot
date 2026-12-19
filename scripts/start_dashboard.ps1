param(
    [switch]$SkipShadowMonitor,
    [switch]$SkipSignalMonitor,
    [switch]$StartDemoAutoMonitor,
    [switch]$StartRsiDemoMonitor
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Goldbot = Join-Path $ProjectRoot ".venv\Scripts\goldbot.exe"
$Dashboard = Join-Path $ProjectRoot "apps\dashboard"
$Logs = Join-Path $ProjectRoot "logs"
$WebBuildIdPath = Join-Path $Dashboard ".next\BUILD_ID"
$WebBuildRecord = Join-Path $Logs "dashboard-web.build-id"
$ApiSourceRecord = Join-Path $Logs "dashboard-api.source-stamp"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python environment not found. Run: py -m venv .venv"
}
if (-not (Test-Path -LiteralPath (Join-Path $Dashboard "node_modules"))) {
    throw "Dashboard packages not found. Run npm install in apps\dashboard."
}

New-Item -ItemType Directory -Force -Path $Logs | Out-Null

$ApiSourceStamp = (Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "src\goldbot") -Filter "*.py" -Recurse |
    Sort-Object LastWriteTimeUtc -Descending |
    Select-Object -First 1).LastWriteTimeUtc.Ticks.ToString()

function Test-LocalPort([int]$Port) {
    $connection = Get-NetTCPConnection -LocalAddress "127.0.0.1" -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return $null -ne $connection
}

function Wait-HttpReady([string]$Uri, [int]$Attempts = 20) {
    for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
        try {
            return Invoke-WebRequest -Uri $Uri -UseBasicParsing -TimeoutSec 5
        }
        catch {
            if ($attempt -eq $Attempts) {
                throw "Service did not become ready: $Uri"
            }
            Start-Sleep -Seconds 1
        }
    }
}

# A running Next.js production server keeps the build manifest it loaded at
# startup. Restart it when a newer build has replaced the files in `.next`.
if ((Test-LocalPort 3000) -and
    (Test-Path -LiteralPath $WebBuildIdPath) -and
    (Test-Path -LiteralPath $WebBuildRecord)) {
    $currentBuildId = (Get-Content -LiteralPath $WebBuildIdPath -Raw).Trim()
    $servedBuildId = (Get-Content -LiteralPath $WebBuildRecord -Raw).Trim()
    if ($currentBuildId -ne $servedBuildId) {
        $webListener = Get-NetTCPConnection -LocalAddress "127.0.0.1" -LocalPort 3000 -State Listen -ErrorAction Stop |
            Select-Object -First 1
        Stop-Process -Id $webListener.OwningProcess -Force
        Start-Sleep -Seconds 1
    }
}

# Uvicorn does not reload source in production mode. Restart the API whenever
# a GoldBot Python source file is newer than the version recorded at launch.
if (Test-LocalPort 8000) {
    $servedApiStamp = if (Test-Path -LiteralPath $ApiSourceRecord) {
        (Get-Content -LiteralPath $ApiSourceRecord -Raw).Trim()
    } else {
        ""
    }
    if ($servedApiStamp -ne $ApiSourceStamp) {
        $apiListener = Get-NetTCPConnection -LocalAddress "127.0.0.1" -LocalPort 8000 -State Listen -ErrorAction Stop |
            Select-Object -First 1
        Stop-Process -Id $apiListener.OwningProcess -Force
        Start-Sleep -Seconds 1
    }
}

if (-not (Test-LocalPort 8000)) {
    Start-Process -FilePath $Python `
        -ArgumentList @("-m", "uvicorn", "goldbot.api.main:app", "--host", "127.0.0.1", "--port", "8000") `
        -WorkingDirectory $ProjectRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Logs "dashboard-api.out.log") `
        -RedirectStandardError (Join-Path $Logs "dashboard-api.err.log")
}

if (-not (Test-LocalPort 3000)) {
    if (-not (Test-Path -LiteralPath (Join-Path $Dashboard ".next\BUILD_ID"))) {
        & "npm.cmd" run build --prefix $Dashboard
        if ($LASTEXITCODE -ne 0) {
            throw "Dashboard production build failed."
        }
    }
    Start-Process -FilePath "npm.cmd" `
        -ArgumentList @("run", "start", "--", "--hostname", "127.0.0.1", "--port", "3000") `
        -WorkingDirectory $Dashboard `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $Logs "dashboard-web.out.log") `
        -RedirectStandardError (Join-Path $Logs "dashboard-web.err.log")
}

if (-not $SkipShadowMonitor) {
    $monitor = Get-CimInstance Win32_Process -Filter "Name = 'goldbot.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "shadow-monitor" }
    if (-not $monitor) {
        Start-Process -FilePath $Goldbot `
            -ArgumentList @("shadow-monitor", "--poll-seconds", "60") `
            -WorkingDirectory $ProjectRoot `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Logs "shadow-monitor.out.log") `
            -RedirectStandardError (Join-Path $Logs "shadow-monitor.err.log")
    }
}

if (-not $SkipSignalMonitor) {
    $signalMonitor = Get-CimInstance Win32_Process -Filter "Name = 'goldbot.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "signal-monitor" -and $_.CommandLine -notmatch "demo-auto-monitor" }
    if (-not $signalMonitor) {
        Start-Process -FilePath $Goldbot `
            -ArgumentList @("signal-monitor", "--poll-seconds", "60") `
            -WorkingDirectory $ProjectRoot `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Logs "signal-monitor.out.log") `
            -RedirectStandardError (Join-Path $Logs "signal-monitor.err.log")
    }
}

if ($StartDemoAutoMonitor) {
    $environment = Get-Content -LiteralPath (Join-Path $ProjectRoot ".env") -ErrorAction Stop
    if ($environment -notcontains "GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=true") {
        throw "Protected demo execution is not enabled in .env."
    }
    if ($environment -contains "GOLDBOT_DEMO_UNPROTECTED_TEST_MODE=true") {
        throw "Refusing unattended startup while unprotected demo testing mode is enabled."
    }
    $demoMonitor = Get-CimInstance Win32_Process -Filter "Name = 'goldbot.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "demo-auto-monitor" }
    if (-not $demoMonitor) {
        Start-Process -FilePath $Goldbot `
            -ArgumentList @("demo-auto-monitor", "--poll-seconds", "60", "--confirm-demo-only") `
            -WorkingDirectory $ProjectRoot `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Logs "demo-auto-monitor.out.log") `
            -RedirectStandardError (Join-Path $Logs "demo-auto-monitor.err.log")
    }
}

if ($StartRsiDemoMonitor) {
    $environment = Get-Content -LiteralPath (Join-Path $ProjectRoot ".env") -ErrorAction Stop
    if ($environment -notcontains "GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=true" -or
        $environment -notcontains "GOLDBOT_RSI_REVERSAL_DEMO_ENABLED=true") {
        throw "Protected RSI demo execution is not enabled in .env."
    }
    if ($environment -contains "GOLDBOT_DEMO_UNPROTECTED_TEST_MODE=true") {
        throw "Refusing RSI monitor startup while unprotected demo mode is enabled."
    }
    $otherExecutionMonitor = Get-CimInstance Win32_Process -Filter "Name = 'goldbot.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "(micro-scalper-demo-monitor|demo-auto-monitor)" }
    if ($otherExecutionMonitor) {
        throw "Another XM demo execution monitor is running. Stop it before RSI execution."
    }
    $rsiMonitor = Get-CimInstance Win32_Process -Filter "Name = 'goldbot.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "rsi-demo-monitor" }
    if (-not $rsiMonitor) {
        Start-Process -FilePath $Goldbot `
            -ArgumentList @("rsi-demo-monitor", "--poll-seconds", "15", "--confirm-demo-only") `
            -WorkingDirectory $ProjectRoot `
            -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $Logs "rsi-demo-monitor.out.log") `
            -RedirectStandardError (Join-Path $Logs "rsi-demo-monitor.err.log")
    }
}

$null = Wait-HttpReady -Uri "http://127.0.0.1:8000/api/health"
$web = Wait-HttpReady -Uri "http://127.0.0.1:3000/"
$api = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 10
$overview = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/overview" -TimeoutSec 15

if (Test-Path -LiteralPath $WebBuildIdPath) {
    $currentBuildId = (Get-Content -LiteralPath $WebBuildIdPath -Raw).Trim()
    Set-Content -LiteralPath $WebBuildRecord -Value $currentBuildId -Encoding ascii
}
Set-Content -LiteralPath $ApiSourceRecord -Value $ApiSourceStamp -Encoding ascii

Write-Host "Dashboard: http://127.0.0.1:3000"
Write-Host "API mode: $($api.mode); demo verified: $($overview.live.demo_verified); orders available: $($api.orders_available)"
Write-Host "Web status: $($web.StatusCode)"

