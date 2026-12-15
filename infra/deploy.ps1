# Deploy the model-serving API to Azure App Service (infra/main.bicep), then upload the code.
#   az login                                   # once
#   .\infra\deploy.ps1 -AppName p2p-payment-api-xyz [-WhatIfOnly]
# The zip holds what the Dockerfile copies: the serving code, the API and the JSON bundle.
param(
  [Parameter(Mandatory = $true)][string]$AppName,
  [string]$ResourceGroup = "rg-p2p-api",
  # Azure for Students allows only a few regions (policy "Allowed resource deployment regions",
  # checked 2026-12-14: indonesiacentral, koreacentral, japaneast, uaenorth, indiasouthcentral).
  # Indonesia Central is the closest to Thailand.
  [string]$Location = "indonesiacentral",
  [ValidateSet("F1", "B1")][string]$Sku = "F1",  # B1 (paid) only to debug when F1 quota runs out
  [switch]$WhatIfOnly
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

# "Stop" does not stop on a failed native command in PowerShell 5.1, so every az call goes
# through this wrapper: a failed step (e.g. the deployment) must not go on to upload code.
# tests/test_deploy_script.py fails if a bare az call is added.
function Invoke-Az {
  # az writes warnings to stderr; with output redirected, "Stop" turns them into errors.
  # Only the exit code decides here.
  $ErrorActionPreference = "Continue"
  $out = & az @args
  if ($LASTEXITCODE -ne 0) { throw "az $($args -join ' ') failed (exit $LASTEXITCODE)" }
  $out
}

Invoke-Az group create --name $ResourceGroup --location $Location --output none
Invoke-Az deployment group what-if --resource-group $ResourceGroup `
  --template-file "$root\infra\main.bicep" --parameters appName=$AppName skuName=$Sku
if ($WhatIfOnly) { return }

$url = Invoke-Az deployment group create --resource-group $ResourceGroup `
  --template-file "$root\infra\main.bicep" --parameters appName=$AppName skuName=$Sku `
  --query properties.outputs.url.value --output tsv

# package: p2p/ at the top level (instead of src/p2p) so imports work without PYTHONPATH
$stage = Join-Path ([System.IO.Path]::GetTempPath()) "p2p-api-package"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force "$stage\p2p\ml", "$stage\api", "$stage\models" | Out-Null
Copy-Item "$root\requirements-api.txt" "$stage\requirements.txt"
Copy-Item "$root\src\p2p\__init__.py" "$stage\p2p\"
Copy-Item "$root\src\p2p\ml\__init__.py", "$root\src\p2p\ml\serving.py" "$stage\p2p\ml\"
Copy-Item "$root\api\*.py" "$stage\api\"
Copy-Item "$root\models\serving_bundle.json" "$stage\models\"
$zip = "$stage.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
# tar.exe (bsdtar, ships with Windows): the PowerShell 5.1 zip cmdlet writes "api\main.py" with
# a backslash, which Linux reads as a file name, so the app had no api/ folder.
tar.exe -a -c -f $zip -C $stage requirements.txt api p2p models
if ($LASTEXITCODE -ne 0) { throw "tar failed (exit $LASTEXITCODE)" }

Invoke-Az webapp deploy --resource-group $ResourceGroup --name $AppName --src-path $zip --type zip

# a finished upload is not a working app: wait for /health (cold start, pip install) or fail
$healthy = $false
foreach ($try in 1..12) {
  try {
    $response = Invoke-WebRequest -Uri "$url/health" -UseBasicParsing -TimeoutSec 60
    if ($response.StatusCode -eq 200) { $healthy = $true; break }
  } catch {
    Write-Host "health check $try/12: $($_.Exception.Message)"
  }
  Start-Sleep -Seconds 20
}
if (-not $healthy) { throw "deployed, but $url/health did not answer 200: check az webapp log tail" }
"API: $url/docs"
