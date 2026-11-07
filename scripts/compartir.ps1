# Publica temporalmente el frontend (localhost:8501) en internet con un túnel rápido de Cloudflare.
# - No requiere cuenta ni abrir puertos; la URL https://<aleatorio>.trycloudflare.com cambia en cada ejecución.
# - Sólo se expone el frontend; la API y PostgreSQL siguen accesibles únicamente desde este equipo.
# - Funciona mientras este equipo esté encendido. Para cerrar el túnel: scripts\compartir.ps1 -Detener
param([switch]$Detener)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root "tools\cloudflared\cloudflared.exe"
$log = Join-Path $root "logs\tunel.log"
$pidFile = Join-Path $root "logs\tunel.pid"

if ($Detener) {
    if (Test-Path $pidFile) {
        $tp = Get-Content $pidFile
        Stop-Process -Id $tp -Force -ErrorAction SilentlyContinue
        Remove-Item $pidFile -Force
        Write-Host "Túnel cerrado"
    } else { Write-Host "No hay túnel activo" }
    return
}

if (-not (Test-Path $exe)) {
    New-Item -ItemType Directory -Force (Split-Path $exe) | Out-Null
    Write-Host "Descargando cloudflared oficial (GitHub cloudflare/cloudflared)..."
    $ProgressPreference = "SilentlyContinue"
    Invoke-WebRequest -UseBasicParsing "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $exe
}
if ((Get-AuthenticodeSignature $exe).Status -ne "Valid") { throw "La firma de cloudflared.exe no es válida; no se ejecuta." }

$portFile = Join-Path $root "logs\ui_port.txt"
$uiPort = if (Test-Path $portFile) { (Get-Content $portFile | Select-Object -First 1).Trim() } else { "8502" }
try { Invoke-WebRequest -UseBasicParsing "http://localhost:$uiPort" -TimeoutSec 5 | Out-Null }
catch {
    Write-Host "El frontend no responde; iniciando servicios..."
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "iniciar.ps1")
    $uiPort = (Get-Content $portFile | Select-Object -First 1).Trim()
    Start-Sleep -Seconds 5
}

if (Test-Path $pidFile) { Stop-Process -Id (Get-Content $pidFile) -Force -ErrorAction SilentlyContinue }
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
if (Test-Path $log) { Remove-Item $log -Force }
$p = Start-Process -FilePath $exe -ArgumentList "tunnel","--no-autoupdate","--url","http://localhost:$uiPort","--logfile","`"$log`"" `
    -WindowStyle Hidden -PassThru
$p.Id | Set-Content $pidFile

$url = $null
for ($i = 0; $i -lt 40 -and -not $url; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $log) {
        $m = Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value }
    }
}
if (-not $url) { throw "No se obtuvo la URL del túnel; revise $log" }
Write-Host ""
Write-Host "Aplicativo publicado temporalmente en: $url"
Write-Host "Comparta la URL sólo con su colega. Para cerrar: scripts\compartir.ps1 -Detener"
