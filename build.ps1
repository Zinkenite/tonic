<#
.SYNOPSIS
    Build script for Tonic (Windows Tauri v2 desktop app).

.DESCRIPTION
    Provides an interactive menu (or -Choice parameter) to:
      1. Build the exe only (no installer bundle)
      2. Build the exe and installer
      3. Build the exe and installer, then launch the installer

.EXAMPLE
    .\build.ps1
    .\build.ps1 -Choice 1
    .\build.ps1 3
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("1", "2", "3")]
    [string]$Choice
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot

function Read-BuildChoice {
    while ($true) {
        Write-Host ""
        Write-Host "Tonic Build Menu" -ForegroundColor Yellow
        Write-Host "================" -ForegroundColor DarkGray
        Write-Host "1. Build exe only"
        Write-Host "2. Build exe and installer"
        Write-Host "3. Build exe and installer, and launch installer"
        Write-Host "Q. Quit"
        Write-Host ""
        $inputChoice = (Read-Host "Select an option (1-3, Q)").Trim()
        if ($inputChoice -match "^[123]$") {
            return $inputChoice
        }
        if ($inputChoice -match "^[qQ]$") {
            return $null
        }
        Write-Host "Invalid selection '$inputChoice'. Please enter 1, 2, 3, or Q." -ForegroundColor Yellow
    }
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [string[]]$Arguments = @()
    )
    Write-Host "> $FilePath $($Arguments -join ' ')" -ForegroundColor Cyan
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

if (-not (Get-Command pnpm -ErrorAction SilentlyContinue)) {
    Write-Error "pnpm was not found on PATH. Install Node.js and pnpm, then try again."
    exit 1
}

if (-not $Choice) {
    $Choice = Read-BuildChoice
    if (-not $Choice) {
        Write-Host "Cancelled."
        exit 0
    }
}

Push-Location $RepoRoot
try {
    if (-not (Test-Path (Join-Path $RepoRoot "node_modules"))) {
        Write-Host "node_modules not found; running pnpm install..." -ForegroundColor Yellow
        Invoke-Checked -FilePath "pnpm" -Arguments @("install")
    }

    $releaseDir = Join-Path $RepoRoot "src-tauri\target\release"
    $exePath = Join-Path $releaseDir "tonic.exe"

    if ($Choice -eq "1") {
        Write-Host ""
        Write-Host "Building Tonic executable (without installer bundle)..." -ForegroundColor Green
        Invoke-Checked -FilePath "pnpm" -Arguments @("tauri", "build", "--no-bundle")
    }
    else {
        Write-Host ""
        Write-Host "Building Tonic executable and installer..." -ForegroundColor Green
        $tauriArgs = @("tauri", "build")
        $tempConfigPath = $null
        $hasSigningKey = -not [string]::IsNullOrWhiteSpace($env:TAURI_SIGNING_PRIVATE_KEY) -or -not [string]::IsNullOrWhiteSpace($env:TAURI_SIGNING_PRIVATE_KEY_PATH)
        if (-not $hasSigningKey) {
            Write-Host "TAURI_SIGNING_PRIVATE_KEY is not set; skipping signed updater artifacts for this local build." -ForegroundColor Yellow
            $tempConfigPath = Join-Path ([System.IO.Path]::GetTempPath()) ("tonic-local-build-{0}.json" -f [guid]::NewGuid().ToString("N"))
            '{"bundle":{"createUpdaterArtifacts":false}}' | Set-Content -Path $tempConfigPath -Encoding Ascii
            $tauriArgs += @("--config", $tempConfigPath)
        }
        try {
            Invoke-Checked -FilePath "pnpm" -Arguments $tauriArgs
        }
        finally {
            if ($tempConfigPath -and (Test-Path $tempConfigPath)) {
                Remove-Item -Path $tempConfigPath -Force -ErrorAction SilentlyContinue
            }
        }
    }

    if (Test-Path $exePath) {
        $exeInfo = Get-Item $exePath
        $exeMb = [math]::Round($exeInfo.Length / 1MB, 2)
        Write-Host ""
        Write-Host "Executable ready: $($exeInfo.FullName) ($exeMb MB)" -ForegroundColor Green
    }
    else {
        throw "Expected executable not found at: $exePath"
    }

    if ($Choice -in @("2", "3")) {
        $nsisDir = Join-Path $releaseDir "bundle\nsis"
        $msiDir = Join-Path $releaseDir "bundle\msi"

        $nsisInstallers = @()
        if (Test-Path $nsisDir) {
            $nsisInstallers = @(Get-ChildItem -Path $nsisDir -Filter "*.exe" -File | Sort-Object LastWriteTime -Descending)
        }

        $msiInstallers = @()
        if (Test-Path $msiDir) {
            $msiInstallers = @(Get-ChildItem -Path $msiDir -Filter "*.msi" -File | Sort-Object LastWriteTime -Descending)
        }

        $allInstallers = @($nsisInstallers + $msiInstallers)
        if ($allInstallers.Count -eq 0) {
            throw "Build completed, but no installer (.exe or .msi) was found under: $(Join-Path $releaseDir 'bundle')"
        }

        Write-Host "Installers built:" -ForegroundColor Green
        foreach ($inst in $allInstallers) {
            $instMb = [math]::Round($inst.Length / 1MB, 2)
            Write-Host "  - $($inst.FullName) ($instMb MB)"
        }

        if ($Choice -eq "3") {
            # Prefer NSIS setup .exe; fall back to MSI.
            $targetInstaller = if ($nsisInstallers.Count -gt 0) { $nsisInstallers[0] } else { $msiInstallers[0] }
            Write-Host ""
            Write-Host "Launching installer: $($targetInstaller.FullName)" -ForegroundColor Cyan
            if ($targetInstaller.Extension -ieq ".msi") {
                Start-Process -FilePath "msiexec.exe" -ArgumentList @("/i", "`"$($targetInstaller.FullName)`"")
            }
            else {
                Start-Process -FilePath $targetInstaller.FullName
            }
        }
    }

    Write-Host ""
    Write-Host "Done." -ForegroundColor Green
}
finally {
    Pop-Location
}
