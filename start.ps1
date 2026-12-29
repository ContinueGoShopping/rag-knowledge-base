[CmdletBinding()]
param(
    [ValidateRange(1,65535)][int]$ApiPort = 8000,
    [ValidateRange(1,65535)][int]$UiPort = 8501,
    [string]$Venv = "",
    [switch]$Check
)
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $Venv) {
        $Venv = Join-Path $PSScriptRoot ".venv"
        if (-not (Test-Path -LiteralPath $Venv) -and $env:VIRTUAL_ENV) {
            $Venv = $env:VIRTUAL_ENV
        }
    }
    $Python = Join-Path $Venv "Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
        throw "Python virtual environment missing. Create .venv or pass -Venv <directory>."
    }
    $Options = @("--api-port", $ApiPort, "--ui-port", $UiPort)
    if ($Check) { $Options += "--check" }
    & $Python -B -X utf8 -m app.launcher @Options
    if ($LASTEXITCODE -ne 0) { throw "Startup failed. See the diagnostic above." }
} finally {
    Pop-Location
}
