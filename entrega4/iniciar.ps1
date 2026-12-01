# Inicia el backend (FastAPI, puerto 8000) y el frontend (Vite, puerto 5180), cada uno en su
# propia ventana de PowerShell, y abre la aplicación en el navegador cuando ambos responden.
#
# Uso, desde la carpeta del proyecto (después de instalar.ps1):
#     powershell -ExecutionPolicy Bypass -File .\iniciar.ps1

$raiz = $PSScriptRoot
$py = "$raiz\.venv\Scripts\python.exe"
$ProgressPreference = 'SilentlyContinue'

function Fallo($mensaje) {
    Write-Host $mensaje -ForegroundColor Red
    exit 1
}

$instalar = "Ejecute primero:  powershell -ExecutionPolicy Bypass -File .\instalar.ps1"
if (-not (Test-Path "$raiz\.env")) { Fallo "Falta el archivo .env. $instalar" }
if (-not (Test-Path $py)) { Fallo "Falta el entorno de Python (.venv). $instalar" }
if (-not (Test-Path "$raiz\frontend\node_modules")) { Fallo "Faltan las dependencias del frontend. $instalar" }
try { & $py -c "import uvicorn" 2>$null } catch { }
if ($LASTEXITCODE -ne 0) { Fallo "El entorno .venv no funciona en este equipo (viene de otro computador o quedó a medias). $instalar" }

$servicios = @(Get-Service -Name 'postgresql*' -ErrorAction SilentlyContinue)
if ($servicios.Count -gt 0 -and -not ($servicios | Where-Object Status -eq 'Running')) {
    $s = $servicios[-1].Name
    try { Start-Service $s -ErrorAction Stop; Write-Host "Servicio $s de PostgreSQL iniciado." }
    catch { Fallo "PostgreSQL ($s) está detenido. Inícielo en Servicios de Windows (services.msc) y vuelva a ejecutar." }
}

foreach ($puerto in 8000, 5180) {
    if (Get-NetTCPConnection -LocalPort $puerto -State Listen -ErrorAction SilentlyContinue) {
        Fallo "El puerto $puerto ya está en uso: ¿quedaron abiertas las ventanas de una ejecución anterior? Ciérrelas y vuelva a intentar."
    }
}

# npm.cmd y no npm: el npm.ps1 de Node no corre si Windows bloquea los scripts.
Start-Process powershell -ArgumentList '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command',
    "`$Host.UI.RawUI.WindowTitle = 'Backend - no cerrar'; Set-Location -LiteralPath '$raiz'; & .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --reload-dir backend --reload-dir vision --timeout-graceful-shutdown 3"
Start-Process powershell -ArgumentList '-NoExit', '-ExecutionPolicy', 'Bypass', '-Command',
    "`$Host.UI.RawUI.WindowTitle = 'Frontend - no cerrar'; Set-Location -LiteralPath '$raiz\frontend'; npm.cmd run dev"

function Responde($url) {
    try { $null = Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 3; return $true } catch { return $false }
}

Write-Host "Arrancando el backend y el frontend (la primera vez puede tardar un minuto)..."
$listo = $false
for ($i = 0; $i -lt 60 -and -not $listo; $i++) {
    Start-Sleep -Seconds 2
    $listo = (Responde 'http://127.0.0.1:8000/docs') -and (Responde 'http://127.0.0.1:5180')
}
if (-not $listo) {
    Write-Host "Todavía no responden: revise los mensajes de las ventanas 'Backend' y 'Frontend'." -ForegroundColor Yellow
}

Start-Process "http://localhost:5180"
Write-Host "Aplicación: http://localhost:5180"
Write-Host "API:        http://localhost:8000/docs"
Write-Host "Para cerrarla, cierre las ventanas 'Backend' y 'Frontend'."
