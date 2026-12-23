<#
00d_download_hbn_l100_tasks.ps1
Downloads selected task recordings (default: the four Tier 1 movies) of the HBN-EEG 100 Hz BDF
releases from the public S3 bucket, then records a SHA256 checksum for every downloaded file of
those tasks. Same route as 00c (D018); task selection per D032.
Estimated size for the four movies: roughly 50 to 60 GB for R1 to R11 (estimate, not measured).

Requires the AWS CLI (already installed for 00c).
Dry run first, then everything (safe to rerun; only missing files are fetched):
  powershell -ExecutionPolicy Bypass -File scripts\00d_download_hbn_l100_tasks.ps1 -Releases R1 -DryRun
  powershell -ExecutionPolicy Bypass -File scripts\00d_download_hbn_l100_tasks.ps1
Tier 2 later (D032):
  powershell -ExecutionPolicy Bypass -File scripts\00d_download_hbn_l100_tasks.ps1 -Tasks surroundSupp,contrastChangeDetection -Label tier2
#>
param(
  [string[]]$Tasks = @("DespicableMe","DiaryOfAWimpyKid","FunwithFractals","ThePresent"),
  [string]$Label = "tier1",
  [string[]]$Releases = @("R1","R2","R3","R4","R5","R6","R7","R8","R9","R10","R11"),
  [switch]$DryRun
)
$ErrorActionPreference = "Stop"
# With "powershell -File", a comma list arrives as one string ("a,b"), so split every element on commas
$Tasks = @($Tasks | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })
$Releases = @($Releases | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })
$Root = Split-Path -Parent $PSScriptRoot
$DataRoot = if ($env:PHYSIOML_DATA_ROOT) { $env:PHYSIOML_DATA_ROOT } else { Join-Path $Root "data" }
$Dest = Join-Path $DataRoot "raw\hbn_l100"
$Sums = Join-Path $Root "data\checksums\hbn_l100_${Label}_sha256.tsv"
$Bucket = "s3://nmdatasets/NeurIPS25"
New-Item -ItemType Directory -Force -Path $Dest, (Split-Path $Sums) | Out-Null
Write-Host "Data root: $DataRoot"
Write-Host "Tasks: $($Tasks -join ', ')"
if ($Tasks.Count -eq 0) { throw "No tasks given." }

if (-not (Get-Command aws -ErrorAction SilentlyContinue)) {
  throw "AWS CLI not found. Install with: winget install -e --id Amazon.AWSCLI  (then open a new PowerShell window)"
}

foreach ($r in $Releases) {
  $src = "$Bucket/${r}_L100_bdf/"
  $dst = Join-Path $Dest "${r}_L100_bdf"
  Write-Host "=== $r  $src"
  $syncArgs = @("s3", "sync", $src, $dst, "--no-sign-request", "--exclude", "*")
  foreach ($t in $Tasks) { $syncArgs += @("--include", "*task-${t}_*") }
  if ($DryRun) { $syncArgs += "--dryrun" }
  aws @syncArgs
  if ($LASTEXITCODE -ne 0) { throw "aws s3 sync failed for $r" }
}

if ($DryRun) { Write-Host "Dry run only. Nothing downloaded."; exit 0 }

Write-Host "Hashing downloaded files of the selected tasks ..."
$pattern = "task-(" + (($Tasks | ForEach-Object { [regex]::Escape($_) }) -join "|") + ")_"
$rows = @("file`tbytes`tsha256")
Get-ChildItem -Path $Dest -Recurse -File | Where-Object { $_.Name -match $pattern } |
  Sort-Object FullName | ForEach-Object {
    $rel = $_.FullName.Substring($Dest.Length + 1).Replace("\", "/")
    $rows += "$rel`t$($_.Length)`t$((Get-FileHash -Algorithm SHA256 $_.FullName).Hash)"
  }
[IO.File]::WriteAllText($Sums, (($rows -join "`n") + "`n"))
Write-Host "Done. $($rows.Count - 1) files. Checksums written to $Sums (commit this file)."
