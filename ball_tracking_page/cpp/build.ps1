$ErrorActionPreference = "Stop"

$sourceDir = (Resolve-Path $PSScriptRoot).Path
$projectDir = (Resolve-Path (Join-Path $sourceDir "..")).Path
$coreDir = (Resolve-Path (Join-Path $projectDir "core")).Path
$buildDir = Join-Path $sourceDir "build"
$archive = Join-Path $sourceDir "ncnn.tar.gz"
$archiveArgs = @()
if (Test-Path -LiteralPath $archive) {
    $archiveArgs += "-DNCNN_SOURCE_ARCHIVE=$archive"
}

cmake -S $sourceDir -B $buildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    "-DPython_EXECUTABLE=$((Get-Command python).Source)" @archiveArgs
cmake --build $buildDir --config Release

$module = Get-ChildItem -LiteralPath $buildDir -Recurse -Filter "_ncnn_cpp*.pyd" | Select-Object -First 1
if ($null -eq $module) {
    throw "CMake completed but _ncnn_cpp*.pyd was not produced"
}
Copy-Item -LiteralPath $module.FullName -Destination (Join-Path $coreDir $module.Name) -Force
if ($null -ne (Get-Command g++ -ErrorAction SilentlyContinue)) {
    $runtimeDll = Join-Path (Split-Path (Get-Command g++).Source) "libwinpthread-1.dll"
    if (Test-Path -LiteralPath $runtimeDll) {
        Copy-Item -LiteralPath $runtimeDll -Destination $coreDir -Force
    }
}
Write-Output "Installed $($module.Name) to $coreDir"
