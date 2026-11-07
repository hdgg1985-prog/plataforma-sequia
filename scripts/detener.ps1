# Detiene el frontend, la API y PostgreSQL local.
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (Test-Path logs\pids.txt) {
    Get-Content logs\pids.txt | ForEach-Object { if ($_) { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue } }
    Remove-Item logs\pids.txt
}
# procesos hijos de los lanzadores del entorno virtual
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "uvicorn backend.main|streamlit run frontend" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
& (Join-Path $root ".venv\Scripts\python.exe") scripts\pg_local.py stop
Write-Host "Servicios detenidos"
