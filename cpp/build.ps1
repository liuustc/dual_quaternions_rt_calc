# build.ps1 - one-click MinGW build for the dual-quaternion C++ port.
#
# Usage:
#   .\build.ps1               # configure + build (MinGW Makefiles, Release)
#   .\build.ps1 -Test         # configure + build + run ctest
#   .\build.ps1 -Gcc <path>   # explicit g++.exe (default: C:\mingw64, then PATH)
#
# Requirements: CMake on PATH; MinGW-w64 (g++ and mingw32-make side by side).

param(
    [switch] $Test,
    [string] $Gcc
)

$ErrorActionPreference = "Stop"

$cppDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$buildDir = Join-Path $cppDir "build"

# --- locate g++ / mingw32-make --------------------------------------------
if (-not $Gcc) {
    $Gcc = @("C:/mingw64/bin/g++.exe", (Get-Command g++ -ErrorAction SilentlyContinue).Source) |
        Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}
if (-not $Gcc) {
    Write-Host "ERROR: g++ not found (looked at C:/mingw64 and PATH). Use -Gcc <path-to-g++>."
    exit 1
}
$binDir  = Split-Path -Parent $Gcc
$makeExe = Join-Path $binDir "mingw32-make.exe"
if (-not (Test-Path $makeExe)) {
    Write-Host "ERROR: mingw32-make.exe not found next to g++ ($binDir)."
    exit 1
}

$cmakeExe = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $cmakeExe) {
    Write-Host "ERROR: cmake not found on PATH."
    exit 1
}

# --- wipe build dir if it was configured with a different generator --------
$cache = Join-Path $buildDir "CMakeCache.txt"
if (Test-Path $cache) {
    $genLine = Select-String -Path $cache -Pattern "^CMAKE_GENERATOR:INTERNAL="
    if ($genLine -and $genLine.Line -notlike "*MinGW Makefiles*") {
        Write-Host "build/ was configured with '$($genLine.Line)'; wiping for MinGW."
        Remove-Item -Recurse -Force $buildDir
    }
}

# --- configure -----------------------------------------------------------------
Write-Host "==> Configure (g++: $Gcc)"
& $cmakeExe.Source -S $cppDir -B $buildDir -G "MinGW Makefiles" `
    -DCMAKE_CXX_COMPILER="$Gcc" `
    -DCMAKE_MAKE_PROGRAM="$makeExe" `
    -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: cmake configure failed."; exit 1 }

# --- build ---------------------------------------------------------------------
$cores = [Environment]::ProcessorCount
Write-Host "==> Build (-j $cores)"
& $cmakeExe.Source --build $buildDir --parallel $cores
if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: build failed."; exit 1 }

# --- test (optional) -----------------------------------------------------------
if ($Test) {
    Write-Host "==> Test"
    & ctest --test-dir $buildDir
    if ($LASTEXITCODE -ne 0) { Write-Host "ERROR: tests failed."; exit 1 }
}

Write-Host "Build OK: $buildDir"
exit 0
