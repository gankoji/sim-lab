param(
    [string]$Prefix = "$env:LOCALAPPDATA\simlab-deps\ipopt",
    [string]$IpoptVersion = "3.14.20"
)

# Installs a self-contained Ipopt + MUMPS + MKL environment for the GNC project
# using micromamba. The environment is kept outside the repository.
$ErrorActionPreference = "Stop"
$mm = Join-Path $Prefix "micromamba.exe"
$envDir = Join-Path $Prefix "env"
New-Item -ItemType Directory -Force -Path $Prefix | Out-Null

if (-not (Test-Path $mm)) {
    Write-Host "Downloading micromamba to $mm ..."
    curl.exe -L --fail --max-time 180 -o $mm "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-win-64.exe"
    if ($LASTEXITCODE -ne 0) { throw "Failed to download micromamba." }
}

if (-not (Test-Path (Join-Path $envDir "Library\lib\ipopt.lib"))) {
    Write-Host "Creating Ipopt environment at $envDir ..."
    & $mm create -y -p $envDir -c conda-forge "ipopt=$IpoptVersion"
    if ($LASTEXITCODE -ne 0) { throw "micromamba create failed." }
}

Write-Host ""
Write-Host "Ipopt environment ready."
Write-Host "Configure with:"
Write-Host "  cmake -S gnc -B gnc/build -DIPOPT_ROOT=`"$envDir`""
Write-Host "and put this directory on PATH when running Ipopt-linked binaries directly:"
Write-Host "  `$env:PATH = `"$(Join-Path $envDir 'Library\bin');`$env:PATH`""
