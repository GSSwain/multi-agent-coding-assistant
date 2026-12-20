param(
    [string]$Model = "",
    [double]$HeadroomGb = 10.0,
    [switch]$ProbeInstalled
)

$ErrorActionPreference = "Stop"
$SetupScript = Join-Path $PSScriptRoot "setup_gemma.ps1"
$forwardArgs = @{
    Family = "qwen"
    HeadroomGb = $HeadroomGb
}
if ($Model) {
    $forwardArgs["Model"] = $Model
}
if ($ProbeInstalled) {
    $forwardArgs["ProbeInstalled"] = $true
}
& $SetupScript @forwardArgs
exit $LASTEXITCODE
