param(
    [string]$Root = "",
    [int]$BindPid = 26492,
    [switch]$SelfTest
)

$ErrorActionPreference = "Stop"
$ExpectedFold = 3
$ExpectedDeadlineHours = 3

function Resolve-RepoRoot {
    param([string]$Start)
    if ($Start) {
        $candidate = [System.IO.Path]::GetFullPath($Start)
        if (Test-Path -LiteralPath (Join-Path $candidate "artifacts\pause_control\pssuspend64.exe")) {
            return $candidate
        }
        throw "Root does not contain artifacts\pause_control\pssuspend64.exe: $candidate"
    }
    $candidate = [System.IO.Path]::GetFullPath($PSScriptRoot)
    while ($candidate) {
        if (Test-Path -LiteralPath (Join-Path $candidate "artifacts\pause_control\pssuspend64.exe")) {
            return $candidate
        }
        $parent = [System.IO.Path]::GetDirectoryName($candidate)
        if (-not $parent -or $parent -eq $candidate) { break }
        $candidate = $parent
    }
    throw "Repository root with artifacts\pause_control\pssuspend64.exe not found"
}

function Test-UnderRoot {
    param([string]$Path, [string]$Root)
    $full = [System.IO.Path]::GetFullPath($Path)
    $prefix = [System.IO.Path]::GetFullPath($Root).TrimEnd('\') + '\'
    return $full.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)
}

function Test-FoldReady {
    param([string]$Path, [string]$Root, [int]$Fold = $ExpectedFold)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    if (-not (Test-UnderRoot $Path $Root)) { return $false }
    $folder = Split-Path -Parent $Path
    if ((Split-Path -Leaf $folder) -ne "fold_$Fold") { return $false }
    try {
        $data = Get-Content -LiteralPath $Path -Raw -ErrorAction Stop |
            ConvertFrom-Json -ErrorAction Stop
    } catch { return $false }
    if ([int]$data.fold -ne $Fold) { return $false }
    $inventory = $data.inventory
    if (-not $inventory) { return $false }
    if ([int]$inventory.encoder -ne 1 -or [int]$inventory.cb -ne 10 -or
        [int]$inventory.heads -ne 4 -or [int]$inventory.total -ne 15) { return $false }
    $models = @($data.models.PSObject.Properties)
    if ($models.Count -ne 15) { return $false }
    foreach ($model in $models) {
        $relative = [string]$model.Name
        if (-not $relative) { return $false }
        $file = Join-Path $folder $relative
        if (-not (Test-UnderRoot $file $folder)) { return $false }
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { return $false }
    }
    return $true
}

function Write-Receipt {
    param([string]$Root, [string]$State, [string]$StartedAt, [bool]$PausePending,
          [object]$ReturnCode, [string]$Message)
    $path = Join-Path $Root "artifacts\pause_control\fold_pause_watch.json"
    [ordered]@{
        state         = $State
        fold          = $ExpectedFold
        pid           = $BindPid
        pause_pending = $PausePending
        started_at    = $StartedAt
        updated_at    = [DateTime]::UtcNow.ToString("o")
        returncode    = $ReturnCode
        message       = $Message
    } | ConvertTo-Json -Compress | Set-Content -LiteralPath $path -Encoding utf8
}

function Get-SuccessfulPause {
    param([string]$Root)
    $actions = Join-Path $Root "artifacts\pause_control\actions.jsonl"
    if (-not (Test-Path -LiteralPath $actions)) { return $false }
    foreach ($line in Get-Content -LiteralPath $actions) {
        try { $entry = $line | ConvertFrom-Json } catch { continue }
        if ($entry.action -eq "pause" -and $entry.ok -eq $true -and
            [int]$entry.pid -eq $BindPid) { return $true }
    }
    return $false
}

function Invoke-BoundPause {
    param([string]$Root)
    $python = Join-Path $Root ".venv\Scripts\python.exe"
    $script = Join-Path $Root "pause_control.py"
    Push-Location -LiteralPath $Root
    try {
        $output = & $python $script "pause" "--confirm-pid" "$BindPid" 2>&1
        $code = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    return @{ ReturnCode = $code; Output = (($output | Out-String).Trim()) }
}

function Complete-Pause {
    param([string]$Root, [string]$StartedAt)
    if (Get-SuccessfulPause $Root) {
        Write-Receipt $Root "paused" $StartedAt $false $null "already paused per actions.jsonl"
        Write-Host "fold 3 ready; pause already recorded for PID $BindPid"
        return 0
    }
    $result = Invoke-BoundPause $Root
    if ($result.ReturnCode -eq 0) {
        Write-Receipt $Root "paused" $StartedAt $false 0 $result.Output
        Write-Host "fold 3 ready; pause recorded for PID $BindPid"
        return 0
    }
    Write-Receipt $Root "failed" $StartedAt $false $result.ReturnCode $result.Output
    Write-Host "pause failed with exit $($result.ReturnCode): $($result.Output)"
    return 1
}

function Invoke-SelfTest {
    $base = Join-Path ([System.IO.Path]::GetTempPath()) ("foldwatch-" + [Guid]::NewGuid().ToString("N"))
    $results = @()
    try {
        $cv = Join-Path $base "artifacts\bge_m3\cv"
        $folder = Join-Path $cv "fold_3"
        New-Item -ItemType Directory -Path $folder -Force | Out-Null
        $modelPaths = @(
            "ranker.pt", "body/inner_0.pkl", "body/inner_1.pkl", "body/inner_2.pkl",
            "body/full.pkl", "head_0/cb_0.pkl", "head_0/cb_1.pkl", "head_0/head.pt",
            "head_1/cb_0.pkl", "head_1/cb_1.pkl", "head_1/head.pt",
            "head_2/cb_0.pkl", "head_2/cb_1.pkl", "head_2/head.pt", "full.pt"
        )
        $hash = "0" * 64
        $models = [ordered]@{}
        foreach ($relative in $modelPaths) {
            $modelFile = Join-Path $folder $relative
            New-Item -ItemType Directory -Path (Split-Path -Parent $modelFile) -Force | Out-Null
            Set-Content -LiteralPath $modelFile -Value "x"
            $models[$relative] = $hash
        }
        $foldPath = Join-Path $folder "fold.json"
        $inventory = [ordered]@{ encoder = 1; cb = 10; heads = 4; total = 15 }
        [ordered]@{ fold = 3; inventory = $inventory; models = $models } |
            ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $foldPath -Encoding utf8
        $results += @{ Name = "real-shaped path map"; Pass = (Test-FoldReady $foldPath $cv) }
        $results += @{ Name = "valid fold3"; Pass = (Test-FoldReady $foldPath $cv) }
        Set-Content -LiteralPath $foldPath -Value '{"fold":3,' -Encoding utf8
        $results += @{ Name = "partial json"; Pass = (-not (Test-FoldReady $foldPath $cv)) }
        [ordered]@{ fold = 3; models = $models } |
            ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $foldPath -Encoding utf8
        $results += @{ Name = "missing inventory"; Pass = (-not (Test-FoldReady $foldPath $cv)) }
        [ordered]@{ fold = 3; inventory = $inventory; models = $models } |
            ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $foldPath -Encoding utf8
        Remove-Item -LiteralPath (Join-Path $folder "body/inner_0.pkl")
        $results += @{ Name = "missing model file"; Pass = (-not (Test-FoldReady $foldPath $cv)) }
        Set-Content -LiteralPath (Join-Path $folder "body/inner_0.pkl") -Value "x"
        $escapeModels = [ordered]@{}
        foreach ($item in $models.GetEnumerator()) {
            if ($item.Key -ne "ranker.pt") { $escapeModels[$item.Key] = $item.Value }
        }
        $escapeModels["..\..\escape.bin"] = $hash
        [ordered]@{ fold = 3; inventory = $inventory; models = $escapeModels } |
            ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $foldPath -Encoding utf8
        $results += @{ Name = "path escape"; Pass = (-not (Test-FoldReady $foldPath $cv)) }

        $probe = New-Object System.IO.FileSystemWatcher
        $probe.Path = $cv
        $probe.Filter = "watch_probe.tmp"
        $probe.NotifyFilter = [System.IO.NotifyFilters]::FileName
        $probeId = "foldwatch-probe"
        Register-ObjectEvent -InputObject $probe -EventName Created -SourceIdentifier $probeId | Out-Null
        $probe.EnableRaisingEvents = $true
        Set-Content -LiteralPath (Join-Path $cv "watch_probe.tmp") -Value "x"
        $seen = Wait-Event -SourceIdentifier $probeId -Timeout 10
        $results += @{ Name = "queued file event"; Pass = ($null -ne $seen) }
        if ($seen) { Remove-Event -EventIdentifier $seen.EventIdentifier }
        $probe.EnableRaisingEvents = $false
        Unregister-Event -SourceIdentifier $probeId -ErrorAction SilentlyContinue
        $probe.Dispose()

        function Get-SuccessfulPause { param([string]$Root) return $false }
        function Invoke-BoundPause {
            param([string]$Root)
            return @{ ReturnCode = 0; Output = "synthetic ok" }
        }
        $receiptRoot = Join-Path $base "receipt"
        New-Item -ItemType Directory -Path (Join-Path $receiptRoot "artifacts\pause_control") -Force | Out-Null
        $pauseCode = Complete-Pause $receiptRoot "2026-01-01T00:00:00Z"
        $receipt = Get-Content -LiteralPath (Join-Path $receiptRoot "artifacts\pause_control\fold_pause_watch.json") -Raw |
            ConvertFrom-Json
        $results += @{ Name = "complete-pause returns int 0"; Pass = (
            $pauseCode -is [int] -and $pauseCode -eq 0 -and $receipt.state -eq "paused") }
    } finally {
        Remove-Item -LiteralPath $base -Recurse -Force -ErrorAction SilentlyContinue
    }
    $failed = 0
    foreach ($result in $results) {
        if ($result.Pass) { Write-Host "PASS $($result.Name)" } else { $failed++; Write-Host "FAIL $($result.Name)" }
    }
    if ($failed -gt 0) { Write-Host "SELFTEST FAIL"; return 1 }
    Write-Host "SELFTEST PASS"
    return 0
}

if ($SelfTest) {
    $selfCode = Invoke-SelfTest
    exit $selfCode
}

$root = Resolve-RepoRoot -Start $Root
$startedAt = [DateTime]::UtcNow.ToString("o")
$cvRoot = Join-Path $root "artifacts\bge_m3\cv"
if (-not (Test-Path -LiteralPath $cvRoot)) {
    Write-Receipt $root "failed" $startedAt $false $null "missing cv directory: $cvRoot"
    Write-Output "missing cv directory: $cvRoot"
    exit 1
}
$expectedPath = Join-Path (Join-Path $cvRoot "fold_$ExpectedFold") "fold.json"
$watcher = New-Object System.IO.FileSystemWatcher
try {
    $watcher.Path = $cvRoot
    $watcher.Filter = "fold.json"
    $watcher.IncludeSubdirectories = $true
    $watcher.NotifyFilter = [System.IO.NotifyFilters]::FileName -bor
        [System.IO.NotifyFilters]::LastWrite -bor [System.IO.NotifyFilters]::Size
    foreach ($eventName in @("Created", "Changed", "Renamed", "Error")) {
        Register-ObjectEvent -InputObject $watcher -EventName $eventName `
            -SourceIdentifier "foldwatch.$($eventName.ToLower())" | Out-Null
    }
    $watcher.EnableRaisingEvents = $true
    Write-Receipt $root "armed" $startedAt $true $null "waiting for fold_$ExpectedFold\fold.json"
    if (Test-FoldReady $expectedPath $cvRoot) {
        $pauseCode = Complete-Pause $root $startedAt
        exit $pauseCode
    }

    $deadline = [DateTime]::UtcNow.AddHours($ExpectedDeadlineHours)
    while ($true) {
        $remaining = [int][Math]::Ceiling(($deadline - [DateTime]::UtcNow).TotalSeconds)
        if ($remaining -le 0) {
            Write-Receipt $root "failed" $startedAt $false $null "deadline reached without a valid fold_$ExpectedFold"
            Write-Output "deadline reached without a valid fold_$ExpectedFold"
            exit 1
        }
        $event = Wait-Event -Timeout $remaining
        if (-not $event) { continue }
        Remove-Event -EventIdentifier $event.EventIdentifier
        if ($event.SourceIdentifier -eq "foldwatch.error") {
            $reason = [string]$event.SourceEventArgs.Exception
            Write-Receipt $root "failed" $startedAt $false $null "watcher error: $reason"
            Write-Output "watcher error: $reason"
            exit 1
        }
        $changed = [string]$event.SourceEventArgs.FullPath
        if (-not $changed -or -not (Test-UnderRoot $changed $cvRoot)) { continue }
        if ($changed -ne $expectedPath) { continue }
        if (Test-FoldReady $expectedPath $cvRoot) {
            $pauseCode = Complete-Pause $root $startedAt
            exit $pauseCode
        }
    }
} finally {
    $watcher.EnableRaisingEvents = $false
    foreach ($eventName in @("Created", "Changed", "Renamed", "Error")) {
        Unregister-Event -SourceIdentifier "foldwatch.$($eventName.ToLower())" -ErrorAction SilentlyContinue
    }
    foreach ($eventName in @("created", "changed", "renamed", "error")) {
        Remove-Event -SourceIdentifier "foldwatch.$eventName" -ErrorAction SilentlyContinue
    }
    $watcher.Dispose()
}
