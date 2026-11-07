# Inicia PostgreSQL local, la API (FastAPI) y el frontend (Streamlit) en segundo plano (Windows).
# Uso:  powershell -ExecutionPolicy Bypass -File scripts\iniciar.ps1 [-ApiPort 8010] [-UiPort 8502]
# Puertos por defecto 8010 (API) y 8502 (frontend) para no chocar con otras aplicaciones en 8000/8501.
param([int]$ApiPort = 8010, [int]$UiPort = 8502)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
foreach ($port in $ApiPort, $UiPort) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
        throw "El puerto $port ya está en uso. Ejecute scripts\detener.ps1 o elija otro con -ApiPort / -UiPort"
    }
}
& $py scripts\pg_local.py start
New-Item -ItemType Directory -Force logs | Out-Null
$env:API_URL = "http://127.0.0.1:$ApiPort"   # el frontend llama a la API en este puerto
$api = Start-Process -FilePath $py -ArgumentList "-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","$ApiPort" `
        -WorkingDirectory $root -RedirectStandardOutput logs\api.out.log -RedirectStandardError logs\api.err.log -WindowStyle Hidden -PassThru
$ui = Start-Process -FilePath $py -ArgumentList "-m","streamlit","run","frontend\app.py","--server.port","$UiPort","--server.headless","true","--browser.gatherUsageStats","false" `
        -WorkingDirectory $root -RedirectStandardOutput logs\frontend.out.log -RedirectStandardError logs\frontend.err.log -WindowStyle Hidden -PassThru
"$($api.Id)`n$($ui.Id)" | Set-Content logs\pids.txt
"$UiPort" | Set-Content logs\ui_port.txt
$h = $null
for ($i = 0; $i -lt 90; $i++) {
    try { $h = Invoke-RestMethod "http://127.0.0.1:$ApiPort/api/v1/health" -TimeoutSec 2; if ($h.estado) { break } } catch { Start-Sleep 1 }
}
Write-Host "API:      http://127.0.0.1:$ApiPort/docs  (estado: $($h.estado))"
Write-Host "Frontend: http://localhost:$UiPort"
