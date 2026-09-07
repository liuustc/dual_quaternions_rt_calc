# run_tests.ps1 - one-click run of all Python tests for the dual-quaternion port.
#
# Usage:
#   .\run_tests.ps1                # run test_units + test_init + test_optimize
#   .\run_tests.ps1 -Python <exe>  # explicit python interpreter
#
# The interpreter needs numpy + scipy. If the given/default "python" lacks
# them, the script falls back to the WorkBuddy managed venv (this machine).
# Any test failure aborts with exit code 1.
#
# Note: uses System.Diagnostics.Process instead of "&" + $LASTEXITCODE,
# because some PowerShell hosts do not set $LASTEXITCODE reliably.

param(
    [string] $Python = "python"
)

$ErrorActionPreference = "Stop"
$pyDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Runs $exe with $args; returns exit code, or -1 if the exe cannot start.
function Invoke-Native([string] $exe, [string] $arguments, [bool] $showOutput) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $exe
    $psi.Arguments = $arguments
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    try {
        $p = [System.Diagnostics.Process]::Start($psi)
    } catch {
        return -1
    }
    $stdout = $p.StandardOutput.ReadToEnd()
    $stderr = $p.StandardError.ReadToEnd()
    $p.WaitForExit()
    if ($showOutput) {
        if ($stdout) { Write-Host $stdout }
        if ($stderr) { Write-Host $stderr }
    }
    return $p.ExitCode
}

function Test-Deps([string] $exe) {
    return ((Invoke-Native $exe '-c "import numpy, scipy"' $false) -eq 0)
}

if (-not (Test-Deps $Python)) {
    $fallback = "C:\Users\liuhui\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
    if ((Test-Path $fallback) -and (Test-Deps $fallback)) {
        Write-Host "==> '$Python' lacks numpy/scipy; using fallback: $fallback"
        $Python = $fallback
    } else {
        Write-Host "ERROR: no python with numpy+scipy found. Use -Python <exe>."
        exit 1
    }
}

$tests = @("test_units.py", "test_init.py", "test_optimize.py")
foreach ($t in $tests) {
    Write-Host ""
    Write-Host "================ $t ================"
    $code = Invoke-Native $Python "`"$(Join-Path $pyDir $t)`"" $true
    if ($code -ne 0) {
        Write-Host "ERROR: $t FAILED (exit $code)."
        exit 1
    }
}

Write-Host ""
Write-Host "ALL PYTHON TESTS PASSED"
exit 0
