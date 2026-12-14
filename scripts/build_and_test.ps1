# One-command build and verification script for Windows (MSYS2 UCRT64)
$ErrorActionPreference = "Stop"
$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "=== [1/3] Building Release Binary (-O3 -march=native + OpenMP + mlpack) ===" -ForegroundColor Cyan
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [2/3] Running C++ Correctness Suite ===" -ForegroundColor Cyan
.\build\test_correctness.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== [3/3] Cross-Checking Lloyd & Elkan vs. scikit-learn ===" -ForegroundColor Cyan
python scripts/verify_vs_sklearn.py --bin .\build\kmeans_bench.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nAll build and verification checks PASSED!" -ForegroundColor Green
