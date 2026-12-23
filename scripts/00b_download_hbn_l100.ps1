<#
00b_download_hbn_l100.ps1
Downloads HBN-EEG 100 Hz BDF releases (R{n}_L100_bdf.zip) from the SCCN download server,
records SHA256 checksums, and extracts them into <data root>\raw\hbn_l100.
Decision: D009 (Proposed). Do not run until D009 is Accepted and the Paper 1 task is chosen.
Full release sizes (zip): R1 15G, R2 16G, R3 20G, R4 32G, R5 31G, R6 12G, R7 33G,
R8 22G, R9 26G, R10 22G, R11 30G. Total about 260 GB, plus space to extract.
Uses curl.exe (included in Windows 10 and 11) with resume, and tar.exe to extract.
Zips already downloaded with a browser can be moved into data\raw\hbn_l100_zips first;
complete files are detected by size and only hashed and extracted.
Examples, from the repository root:
  powershell -ExecutionPolicy Bypass -File scripts\00b_download_hbn_l100.ps1 -Releases R1
  powershell -ExecutionPolicy Bypass -File scripts\00b_download_hbn_l100.ps1 -Releases R1,R2 -Mini
  powershell -ExecutionPolicy Bypass -File scripts\00b_download_hbn_l100.ps1 -Releases R1 -KeepZip
#>
param(
  [Parameter(Mandatory=$true)][string[]]$Releases,
  [switch]$Mini,
  [switch]$KeepZip
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
# Data root (D013): PHYSIOML_DATA_ROOT if set, otherwise data\ inside the repository
$DataRoot = if ($env:PHYSIOML_DATA_ROOT) { $env:PHYSIOML_DATA_ROOT } else { Join-Path $Root "data" }
Write-Host "Data root: $DataRoot"
$Dest = Join-Path $DataRoot "raw\hbn_l100"
$Zips = Join-Path $DataRoot "raw\hbn_l100_zips"
$Sums = Join-Path $Root "data\checksums\hbn_l100_sha256.tsv"
New-Item -ItemType Directory -Force -Path $Dest, $Zips, (Split-Path $Sums) | Out-Null
if (-not (Test-Path $Sums)) { "file`tsha256`tbytes`tretrieved_utc" | Set-Content -Encoding utf8 $Sums }

foreach ($r in $Releases) {
  $name = if ($Mini) { "${r}_mini_L100_bdf.zip" } else { "${r}_L100_bdf.zip" }
  $url  = "https://sccn.ucsd.edu/download/eeg2025/$name"
  $zip  = Join-Path $Zips $name
  # Remote size, so a zip that is already complete (for example from a browser download moved
  # into data\raw\hbn_l100_zips) is not downloaded again
  $remote = $null
  $cl = curl.exe -sIL $url | Select-String -Pattern '^Content-Length:\s*(\d+)' | Select-Object -Last 1
  if ($cl) { $remote = [int64]$cl.Matches[0].Groups[1].Value }
  if ((Test-Path $zip) -and $remote -and ((Get-Item $zip).Length -eq $remote)) {
    Write-Host "$name already complete ($remote bytes), skipping download"
  } else {
    Write-Host "Downloading $url"
    curl.exe -L --fail --retry 5 -C - -o $zip $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
  }
  Write-Host "Hashing $name"
  $h = Get-FileHash -Algorithm SHA256 $zip
  $bytes = (Get-Item $zip).Length
  "$name`t$($h.Hash)`t$bytes`t$((Get-Date).ToUniversalTime().ToString('s'))Z" | Add-Content -Encoding utf8 $Sums
  Write-Host "Extracting $name"
  tar.exe -xf $zip -C $Dest
  if ($LASTEXITCODE -ne 0) { throw "Extraction failed: $name" }
  if (-not $KeepZip) { Remove-Item $zip }
}
Write-Host "Done. Checksums appended to $Sums (commit this file)."
