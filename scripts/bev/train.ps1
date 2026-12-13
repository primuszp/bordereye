param(
    [string]$Python = "python",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
& $Python -m bordereye.ml.bev.workflow train @ExtraArgs
if ($LASTEXITCODE -ne 0) { throw "BEV training failed with exit code $LASTEXITCODE" }
