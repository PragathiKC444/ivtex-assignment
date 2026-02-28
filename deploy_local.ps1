$ErrorActionPreference = 'Stop'

Write-Host "[1/3] Ensuring output folders..."
New-Item -ItemType Directory -Force -Path models | Out-Null
New-Item -ItemType Directory -Force -Path reports | Out-Null

if (-not (Test-Path "models/routing_system.pkl")) {
    Write-Host "[2/3] Training model..."
    c:/python314/python.exe app.py train --num-officers 24 --num-complaints 1200 --model-dir models --report-dir reports
} else {
    Write-Host "[2/3] Model already exists, skipping training."
}

Write-Host "[3/3] Running deployment smoke-test inference..."
c:/python314/python.exe app.py predict --model-dir models --text "Emergency: suspicious activity reported near metro station" --language en --department-hint public_safety --location central_zone

Write-Host "Deployment check complete."
