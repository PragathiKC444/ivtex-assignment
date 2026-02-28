$ErrorActionPreference = 'Stop'

Write-Host "[1/4] Preparing fresh demo run..."
New-Item -ItemType Directory -Force -Path models | Out-Null
New-Item -ItemType Directory -Force -Path reports | Out-Null

Write-Host "[2/4] Cleaning previous artifacts..."
if (Test-Path "models/routing_system.pkl") { Remove-Item "models/routing_system.pkl" -Force }
if (Test-Path "reports/metrics.json") { Remove-Item "reports/metrics.json" -Force }

Write-Host "[3/4] Training model from scratch..."
c:/python314/python.exe app.py train --num-officers 24 --num-complaints 1200 --model-dir models --report-dir reports

Write-Host "[4/4] Running demo inference..."
c:/python314/python.exe app.py predict --model-dir models --text "Emergency: suspicious activity reported near metro station" --language en --department-hint public_safety --location central_zone

Write-Host "Fresh demo run complete."
