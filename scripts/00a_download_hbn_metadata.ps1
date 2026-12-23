<#
00a_download_hbn_metadata.ps1
Shallow clones the eleven HBN-EEG OpenNeuro GitHub mirrors into <data root>\raw\hbn_metadata.
Only small text files (participants.tsv, events.tsv, JSON sidecars) arrive as real content;
EEG signal files are git-annex placeholders and are not downloaded. Total about 0.5 GB.
core.autocrlf=false keeps every file byte identical to the published dataset on any platform,
so input checksums in run manifests match across machines (D019).
Decision: D008. Requires git (https://git-scm.com).
Run from the repository root:
  powershell -ExecutionPolicy Bypass -File scripts\00a_download_hbn_metadata.ps1
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
# Data root (D013): PHYSIOML_DATA_ROOT if set, otherwise data\ inside the repository
$DataRoot = if ($env:PHYSIOML_DATA_ROOT) { $env:PHYSIOML_DATA_ROOT } else { Join-Path $Root "data" }
Write-Host "Data root: $DataRoot"
$Dest = Join-Path $DataRoot "raw\hbn_metadata"
$Log  = Join-Path $Root "data\checksums\hbn_metadata_commits.tsv"
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path $Log) | Out-Null

$Releases = [ordered]@{
  R1="ds005505"; R2="ds005506"; R3="ds005507"; R4="ds005508"; R5="ds005509"; R6="ds005510";
  R7="ds005511"; R8="ds005512"; R9="ds005514"; R10="ds005515"; R11="ds005516"
}

$pins = Import-Csv -LiteralPath $Log -Delimiter "`t"
$rows = @("release`taccession`tcommit`tretrieved_utc")
foreach ($r in $Releases.Keys) {
  $ds = $Releases[$r]
  $target = Join-Path $Dest $ds
  if (Test-Path $target) {
    Write-Host "$r ($ds) already present, skipping clone"
  } else {
    Write-Host "Cloning $r ($ds) ..."
    git -c core.symlinks=false -c core.autocrlf=false clone --quiet --depth 1 "https://github.com/OpenNeuroDatasets/$ds.git" $target
    if ($LASTEXITCODE -ne 0) { throw "git clone failed for $ds" }
  }
  $pin = ($pins | Where-Object { $_.accession -eq $ds }).commit
  if (!$pin) { throw "Missing commit for $ds" }
  if ((git -C $target rev-parse HEAD).Trim() -ne $pin) {
    git -C $target fetch --depth 1 origin $pin
    if ($LASTEXITCODE) { throw "Fetch failed for $ds" }
    git -C $target checkout --detach $pin
    if ($LASTEXITCODE) { throw "Checkout failed for $ds" }
  }
  $commit = (git -C $target rev-parse HEAD).Trim()
  $rows += "$r`t$ds`t$commit`t$((Get-Date).ToUniversalTime().ToString('s'))Z"
}
Write-Host "Metadata revisions verified."
