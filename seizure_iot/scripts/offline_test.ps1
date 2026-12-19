param(
    [string]$PhoneIp = $env:SA_PHONE_IP,
    [string]$PcPrefix = $env:SA_PC_PREFIX,
    [int]$WaitStartS = 180,
    [int]$TimeoutMin = 20
)

$ErrorActionPreference = "Continue"
if (-not $PhoneIp -or -not $PcPrefix) {
    Write-Error "Set -PhoneIp and -PcPrefix (or SA_PHONE_IP and SA_PC_PREFIX), e.g. -PhoneIp 192.168.1.20 -PcPrefix 192.168.1."
    exit 1
}
$siDir = Split-Path -Parent $PSScriptRoot
$appDir = Join-Path (Split-Path -Parent $siDir) "app"
$stamp = Get-Date -Format "yyyyMMdd_HHmm"
$res = Join-Path $siDir "results\measure\offline_$stamp"
New-Item -ItemType Directory -Force -Path $res | Out-Null
$logFile = Join-Path $res "run.log"
$py = if ($env:SA_PYTHON) { $env:SA_PYTHON } else { Join-Path $siDir ".venv\Scripts\python.exe" }

function Log([string]$m) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m
    Add-Content -Path $logFile -Value $line
}

function Test-Tcp([string]$ip, [int]$port, [int]$timeoutMs = 2000) {
    $c = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $c.BeginConnect($ip, $port, $null, $null)
        if ($iar.AsyncWaitHandle.WaitOne($timeoutMs) -and $c.Connected) {
            $c.EndConnect($iar)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $c.Close()
    }
}

function Get-PcIp {
    Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -like "$PcPrefix*" } |
        Select-Object -First 1 -ExpandProperty IPAddress
}

$deadline = (Get-Date).AddMinutes($TimeoutMin)
Log "Start. PhoneIp=$PhoneIp PcPrefix=$PcPrefix WaitStartS=$WaitStartS TimeoutMin=$TimeoutMin"
Log "Results dir: $res"

Log "Waiting for PC IPv4 address with prefix $PcPrefix"
$pcIp = $null
while ((Get-Date) -lt $deadline) {
    $pcIp = Get-PcIp
    if ($pcIp) { break }
    Start-Sleep -Seconds 3
}
if (-not $pcIp) {
    Log "Timeout: PC never joined the hotspot network. Aborting."
    exit 1
}
Log "PC IP: $pcIp"

$netOk = $false
try {
    $netOk = [bool](Test-NetConnection -ComputerName 1.1.1.1 -Port 443 -WarningAction SilentlyContinue).TcpTestSucceeded
} catch { $netOk = $false }
$dnsOk = $false
try {
    $null = Resolve-DnsName example.com -ErrorAction Stop -QuickTimeout
    $dnsOk = $true
} catch { $dnsOk = $false }
$netText = "tcp 1.1.1.1:443 reachable=$netOk; dns example.com resolved=$dnsOk"
Log "Internet check: $netText"

foreach ($port in 8000, 8081) {
    $pids = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($p in $pids) {
        Log "Stopping PID $p listening on $port"
        Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
    }
}
Start-Sleep -Seconds 2

$env:SA_CLOUD_DB = Join-Path $res "cloud_offline.db"
$cloud = Start-Process -FilePath $py `
    -ArgumentList "-m", "uvicorn", "seizure_iot.system.cloud:app", "--host", "0.0.0.0", "--port", "8000" `
    -WorkingDirectory $siDir -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $res "cloud.log") `
    -RedirectStandardError (Join-Path $res "cloud.err.log")
Log "Cloud started, PID $($cloud.Id)"

$env:REACT_NATIVE_PACKAGER_HOSTNAME = $pcIp
$env:CI = "1"
$expo = Start-Process -FilePath "npx.cmd" `
    -ArgumentList "expo", "start", "--offline" `
    -WorkingDirectory $appDir -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $res "expo.log") `
    -RedirectStandardError (Join-Path $res "expo.err.log")
Log "Expo started, PID $($expo.Id)"
Log "Expo URL: exp://${pcIp}:8081"

Log "Waiting for MQTT broker ${PhoneIp}:1883"
$phone = $null
$t0 = Get-Date
$gwTried = $false
while ((Get-Date) -lt $deadline) {
    if (Test-Tcp $PhoneIp 1883) { $phone = $PhoneIp; break }
    if (((Get-Date) - $t0).TotalSeconds -ge 60) {
        $gw = Get-NetIPConfiguration -ErrorAction SilentlyContinue |
            Where-Object { $_.IPv4Address -and $_.IPv4Address.IPAddress -eq $pcIp -and $_.IPv4DefaultGateway } |
            Select-Object -First 1 -ExpandProperty IPv4DefaultGateway
        $gwIp = $null
        if ($gw) { $gwIp = $gw.NextHop }
        if ($gwIp) {
            if (-not $gwTried) { Log "Phone IP not reachable after 60 s, trying gateway $gwIp"; $gwTried = $true }
            if (Test-Tcp $gwIp 1883) { $phone = $gwIp; break }
        }
    }
    Start-Sleep -Seconds 3
}
if (-not $phone) {
    Log "Timeout: MQTT broker not reachable. Aborting (cloud and Expo left running)."
    exit 2
}
Log "Using phone IP: $phone"

Log "Waiting $WaitStartS s before patch start"
$left = $WaitStartS
while ($left -gt 0) {
    Log "Countdown: $left s left"
    $step = [Math]::Min(30, $left)
    Start-Sleep -Seconds $step
    $left -= $step
}

$patchStart = Get-Date
$patchOut = Join-Path $res "patch.log"
$patchErr = Join-Path $res "patch.err.log"
Log "Running patch replay"
$patch = Start-Process -FilePath $py `
    -ArgumentList "scripts\run_patch.py", "--pid", "demo", "--subject", "sub-122", "--run", "30", "--speed", "1", "--start", "840", "--duration", "240", "--host", $phone, "--port", "1883" `
    -WorkingDirectory $siDir -WindowStyle Hidden -PassThru -Wait `
    -RedirectStandardOutput $patchOut -RedirectStandardError $patchErr
Log "Patch finished, exit code $($patch.ExitCode)"

Log "Waiting 30 s before querying cloud"
Start-Sleep -Seconds 30

$incFile = Join-Path $res "incidents.json"
$incOk = $false
for ($i = 1; $i -le 5; $i++) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 10 `
            -Uri "http://127.0.0.1:8000/patients/demo/incidents" -Headers @{ "x-token" = "doctor-secret" }
        Set-Content -Path $incFile -Value $r.Content -Encoding UTF8
        $incOk = $true
        Log "Incidents saved"
        break
    } catch {
        Log "Incidents query attempt $i failed: $($_.Exception.Message)"
        Start-Sleep -Seconds 5
    }
}

$jsonl = Get-ChildItem (Join-Path $siDir "results") -Filter "patch_demo_*.jsonl" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($jsonl) {
    Copy-Item $jsonl.FullName $res
    Log "Copied $($jsonl.Name)"
} else {
    Log "No patch_demo_*.jsonl found"
}

$nAlarms = 0
$nDelivered = 0
if ($jsonl) {
    foreach ($line in Get-Content $jsonl.FullName) {
        if (-not $line.Trim()) { continue }
        try { $o = $line | ConvertFrom-Json } catch { continue }
        if ($o.PSObject.Properties.Name -contains "delivered") {
            $nAlarms++
            if ($o.delivered -eq $true) { $nDelivered++ }
        }
    }
}

$nFallback = 0
foreach ($f in $patchOut, $patchErr) {
    if (Test-Path $f) {
        $nFallback += @(Select-String -Path $f -Pattern "local fallback" -SimpleMatch).Count
    }
}

$incLines = @()
if ($incOk) {
    try {
        $inc = Get-Content $incFile -Raw | ConvertFrom-Json
        foreach ($x in @($inc)) {
            $incLines += ("type={0} state={1} n_alarms={2} label={3}" -f $x.type, $x.state, $x.n_alarms, $x.label)
        }
    } catch {
        $incLines += "Could not parse incidents.json: $($_.Exception.Message)"
    }
} else {
    $incLines += "Incidents query failed"
}

$summary = @(
    "PC IP: $pcIp",
    "Phone IP used: $phone (requested $PhoneIp)",
    "Internet check: $netText",
    "Patch exit code: $($patch.ExitCode)",
    "Alarms in patch jsonl: $nAlarms (delivered=true: $nDelivered)",
    "'local fallback' count in patch.log: $nFallback",
    "Incidents:"
) + ($incLines | ForEach-Object { "  $_" }) + @(
    "Cloud PID: $($cloud.Id)",
    "Expo PID: $($expo.Id)",
    "Expo URL: exp://${pcIp}:8081"
)
Set-Content -Path (Join-Path $res "summary.txt") -Value $summary -Encoding UTF8
Log "Summary written. Cloud and Expo left running."
