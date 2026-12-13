param(
    [string]$Target = $env:BORDEREYE_WISAR3D_DIR
)

$ErrorActionPreference = "Stop"
if (-not $Target -and $env:BORDEREYE_DATASETS_DIR) {
    $Target = Join-Path $env:BORDEREYE_DATASETS_DIR "WiSAR3D"
}
if (-not $Target) {
    throw "Pass -Target or set BORDEREYE_WISAR3D_DIR/BORDEREYE_DATASETS_DIR."
}
New-Item -ItemType Directory -Path $Target -Force | Out-Null
$log = Join-Path $Target "download.log"
$expectedSizes = @(
    32190545920L,
    32193505280L,
    32151480320L,
    18059366400L
)

foreach ($index in 1..4) {
    $name = "points_$index.tar"
    $url = "https://cgmdata.ece.technion.ac.il/public/data/WiSAR3D/$name"
    $path = Join-Path $Target $name
    $existing = (Get-Item -LiteralPath $path -ErrorAction SilentlyContinue).Length
    "$(Get-Date -Format o) START $name existing=$existing" | Add-Content -LiteralPath $log

    $expected = $expectedSizes[$index - 1]
    while ((Get-Item -LiteralPath $path -ErrorAction SilentlyContinue).Length -lt $expected) {
        # The server occasionally leaves a connection alive without a usable
        # TCP stream. A bounded transfer window guarantees a fresh connection;
        # --continue-at keeps every byte already written.
        $curlArgs = @(
            "-L", "--fail", "--connect-timeout", "30",
            "--retry", "2", "--retry-all-errors", "--retry-delay", "10",
            "--continue-at", "-", "--output", $path, $url
        )
        $transfer = Start-Process -FilePath "curl.exe" -ArgumentList $curlArgs `
            -WindowStyle Hidden -PassThru
        $finished = $transfer.WaitForExit(600000)
        if (-not $finished) {
            Stop-Process -Id $transfer.Id -Force -ErrorAction SilentlyContinue
            $exitCode = "watchdog_timeout"
        } else {
            $exitCode = $transfer.ExitCode
        }
        $bytes = (Get-Item -LiteralPath $path -ErrorAction SilentlyContinue).Length
        "$(Get-Date -Format o) WINDOW $name exit=$exitCode bytes=$bytes expected=$expected" |
            Add-Content -LiteralPath $log
        if ($bytes -gt $expected) {
            throw "$name exceeds expected size: $bytes > $expected"
        }
        if ($bytes -lt $expected) {
            Start-Sleep -Seconds 10
        }
    }

    $bytes = (Get-Item -LiteralPath $path).Length
    "$(Get-Date -Format o) COMPLETE $name bytes=$bytes" | Add-Content -LiteralPath $log
}

"$(Get-Date -Format o) ALL_COMPLETE" | Add-Content -LiteralPath $log
