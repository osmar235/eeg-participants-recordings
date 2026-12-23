<#
00c_download_hbn_l100_rest.ps1
Downloads ONLY the resting state recordings (plus dataset level metadata) of the HBN-EEG
100 Hz BDF releases from the public S3 bucket used by the 2025 EEG Foundation Challenge,
then records a SHA256 checksum for every downloaded file.
Decisions: D009 (100 Hz BDF version), D017 (resting state, age), D018 (this route).
Estimated size: about 15 MB per participant, roughly 40 GB for R1 to R11 (estimate, not measured).

Requires the AWS CLI (no AWS account needed):  winget install -e --id Amazon.AWSCLI
then open a NEW PowerShell window.

Run from the repository root. First a dry run on one release to confirm the paths:
  powershell -ExecutionPolicy Bypass -File scripts\00c_download_hbn_l100_rest.ps1 -Releases R1 -DryRun
Then everything (safe to rerun; aws s3 sync only fetches missing or changed files):
  powershell -ExecutionPolicy Bypass -File scripts\00c_download_hbn_l100_rest.ps1
#>
param(
  [string[]]$Releases = @("R1","R2","R3","R4","R5","R6","R7","R8","R9","R10","R11"),
  [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$DataRoot = if ($env:PHYSIOML_DATA_ROOT) { $env:PHYSIOML_DATA_ROOT } else { Join-Path $Root "data" }
$Dest = Join-Path $DataRoot "raw\hbn_l100"
$Sums = Join-Path $Root "data\checksums\hbn_l100_rest_sha256.tsv"
$Bucket = "s3://nmdatasets"
New-Item -ItemType Directory -Force -Path $Dest, (Split-Path $Sums) | Out-Null
Write-Host "Data root: $DataRoot"

if (-not (Get-Command aws -ErrorAction SilentlyContinue)) {
  throw "AWS CLI not found. Install with: winget install -e --id Amazon.AWSCLI  (then open a new PowerShell window)"
}

# The challenge documentation names both NeurIPS25 and NeurIPS2025; use whichever exists.
$Prefix = $null
$ErrorActionPreference = "Continue"   # Windows PowerShell treats redirected native stderr as errors
foreach ($p in @("NeurIPS25", "NeurIPS2025")) {
  $listing = aws s3 ls "$Bucket/$p/" --no-sign-request 2>$null
  if ($LASTEXITCODE -eq 0 -and $listing) { $Prefix = $p; break }
}
$ErrorActionPreference = "Stop"
if (-not $Prefix) { throw "Could not list $Bucket/NeurIPS25/ or $Bucket/NeurIPS2025/. Paste this message to the assistant." }
Write-Host "Using $Bucket/$Prefix/"

foreach ($r in $Releases) {
  $src = "$Bucket/$Prefix/${r}_L100_bdf/"
  $dst = Join-Path $Dest "${r}_L100_bdf"
  Write-Host "=== $r  $src"
  $syncArgs = @("s3", "sync", $src, $dst, "--no-sign-request",
            "--exclude", "*",
            "--include", "*task-RestingState*",
            "--include", "participants.tsv", "--include", "participants.json",
            "--include", "dataset_description.json", "--include", "README*", "--include", "CHANGES")
  if ($DryRun) { $syncArgs += "--dryrun" }
  aws @syncArgs
  if ($LASTEXITCODE -ne 0) { throw "aws s3 sync failed for $r" }
}

if ($DryRun) { Write-Host "Dry run only. Nothing downloaded. Paste the first lines above to the assistant if unsure."; exit 0 }

Write-Host "Hashing downloaded files (this takes a few minutes) ..."
$rows = @("file`tbytes`tsha256")
Get-ChildItem -Path $Dest -Recurse -File | Where-Object { $_.FullName -match "\\R\d+_L100_bdf\\" } |
  Sort-Object FullName | ForEach-Object {
    $rel = $_.FullName.Substring($Dest.Length + 1).Replace("\", "/")
    $rows += "$rel`t$($_.Length)`t$((Get-FileHash -Algorithm SHA256 $_.FullName).Hash)"
  }
[IO.File]::WriteAllText($Sums, (($rows -join "`n") + "`n"))
Write-Host "Done. $($rows.Count - 1) files. Checksums written to $Sums (commit this file)."
