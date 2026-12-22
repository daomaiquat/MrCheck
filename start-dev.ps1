param(
    [switch]$Install,
    [switch]$Check,
    [switch]$NoPreload,
    [switch]$NoReload,
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = 'Stop'
$pythonCommand = 'python'
if ($env:VIRTUAL_ENV -and (Test-Path -LiteralPath (Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe'))) {
    $pythonCommand = Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe'
} elseif (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.venv\Scripts\python.exe')) {
    $pythonCommand = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
}

$devArguments = @('-X', 'utf8', '-m', 'scripts.dev')
$devArguments += @('--backend-port', "$BackendPort", '--frontend-port', "$FrontendPort")
if ($Install) { $devArguments += '--install' }
if ($Check) { $devArguments += '--check' }
if ($NoPreload) { $devArguments += '--no-preload' }
if ($NoReload) { $devArguments += '--no-reload' }

Push-Location -LiteralPath $PSScriptRoot
try {
    & $pythonCommand @devArguments
    $devExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $devExitCode
