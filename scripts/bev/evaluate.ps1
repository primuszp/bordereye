param(
    [string]$Python = "python",
    [Parameter(Mandatory = $true)]
    [string]$Weights,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
& $Python -m bordereye.ml.bev.workflow evaluate --weights $Weights @ExtraArgs
if ($LASTEXITCODE -ne 0) { throw "BEV evaluation failed with exit code $LASTEXITCODE" }
