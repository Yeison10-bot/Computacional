# Instala la aplicación en este equipo (se corre una sola vez, pero se puede repetir):
# crea el .env, el entorno de Python, los modelos de voz, la base de datos (con la copia de
# datos que trae la carpeta) y las dependencias del frontend.
#
# Sirve con la carpeta copiada tal cual de otro computador (por ejemplo, bajada de Drive):
# si el .venv que trae no funciona aquí lo crea de nuevo, y si la contraseña de PostgreSQL
# del .env no es la de este equipo la pide.
#
# Uso, desde la carpeta del proyecto:
#     powershell -ExecutionPolicy Bypass -File .\instalar.ps1

$ErrorActionPreference = 'Stop'
$raiz = $PSScriptRoot
Set-Location $raiz

function Fallo($mensaje) {
    Write-Host $mensaje -ForegroundColor Red
    exit 1
}

function Pedir-Clave {
    $segura = Read-Host "Contraseña del usuario postgres de PostgreSQL en este equipo" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($segura)
    try { $clave = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
    if (-not $clave) { Fallo "La contraseña no puede estar vacía." }
    return $clave
}

function Guardar-Clave($clave) {
    # Escribe DB_PASSWORD en el .env (si no existe, lo crea a partir de .env.example) sin tocar lo demás.
    $origen = if (Test-Path "$raiz\.env") { "$raiz\.env" } else { "$raiz\.env.example" }
    $lineas = @()
    $puesta = $false
    foreach ($l in (Get-Content $origen -Encoding UTF8)) {
        if ($l -match '^DB_PASSWORD=') { $lineas += "DB_PASSWORD=$clave"; $puesta = $true } else { $lineas += $l }
    }
    if (-not $puesta) { $lineas += "DB_PASSWORD=$clave" }
    [IO.File]::WriteAllLines("$raiz\.env", [string[]]$lineas, (New-Object Text.UTF8Encoding($false)))
}

# 1. Requisitos.
Write-Host "1/6 Verificando requisitos..."
# Lo que se baja de internet (Drive, correo) llega marcado y Windows puede bloquear los scripts.
try { Get-ChildItem $raiz -Filter *.ps1 | Unblock-File } catch { }

$faltan = @()
$hayPy = $false
try { $null = & py -3.11 --version 2>$null; $hayPy = ($LASTEXITCODE -eq 0) } catch { }
if (-not $hayPy) { $faltan += "Python 3.11 (con la casilla 'Add python.exe to PATH')" }

if (Get-Command node -ErrorAction SilentlyContinue) {
    $v = (node --version).TrimStart('v')
    if ([int]($v.Split('.')[0]) -lt 20) { $faltan += "Node.js 20 o superior (tiene $v; instale la versión 22 LTS)" }
} else {
    $faltan += "Node.js 22 LTS"
}
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { $faltan += "npm (viene con Node.js)" }

$servicios = @(Get-Service -Name 'postgresql*' -ErrorAction SilentlyContinue)
if ($servicios.Count -eq 0) { $faltan += "PostgreSQL 18 (anote la contraseña del usuario postgres)" }

if ($faltan.Count -gt 0) {
    Write-Host "Falta instalar:" -ForegroundColor Red
    $faltan | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    Fallo "Siga INSTALAR.md (enlaces de descarga), abra una PowerShell nueva y vuelva a ejecutar este script."
}

if (-not ($servicios | Where-Object Status -eq 'Running')) {
    $s = $servicios[-1].Name
    Write-Host "  El servicio $s de PostgreSQL está detenido; se intenta iniciar..."
    try { Start-Service $s } catch {
        Fallo "No se pudo iniciar el servicio $s. Inícielo en Servicios de Windows (services.msc) y vuelva a ejecutar este script."
    }
}

# Sin rutas largas habilitadas, Windows corta en 260 caracteres, y algunos archivos de
# PyTorch quedan a unos 150 caracteres de esta carpeta: pip fallaría a mitad de camino.
$rutasLargas = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -ErrorAction SilentlyContinue).LongPathsEnabled -eq 1
if (-not $rutasLargas -and $raiz.Length -gt 80) {
    Fallo ("La carpeta está en una ruta muy larga ({0} caracteres) para este Windows.`n" -f $raiz.Length +
           "Mueva la carpeta a una ruta corta, por ejemplo C:\entrega4, y vuelva a ejecutar este script.")
}

# 2. Archivo .env (si la carpeta ya trae uno, la contraseña se comprueba en el paso 5).
Write-Host "2/6 Configuración (.env)..."
if (Test-Path "$raiz\.env") {
    Write-Host "  .env ya existe, se conserva."
} else {
    if (-not (Test-Path "$raiz\.env.example")) { Fallo "Falta .env.example." }
    Guardar-Clave (Pedir-Clave)
    Write-Host "  .env creado."
}

# 3. Entorno de Python. Un .venv copiado de otro computador no funciona (apunta al Python de ese
# equipo): se reconoce porque su python.exe no arranca, y se crea de nuevo.
Write-Host "3/6 Entorno de Python (puede tardar varios minutos)..."
$py = "$raiz\.venv\Scripts\python.exe"
if (Test-Path "$raiz\.venv") {
    $version = $null
    try { $version = & $py -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null } catch { }
    if ("$version".Trim() -ne '3.11') {
        Write-Host "  El .venv de la carpeta no funciona en este equipo (viene de otro computador): se crea de nuevo."
        Remove-Item -Recurse -Force "$raiz\.venv"
    }
}
if (-not (Test-Path $py)) {
    py -3.11 -m venv "$raiz\.venv"
    if ($LASTEXITCODE -ne 0) { Fallo "No se pudo crear el entorno .venv." }
}

$bloqueo = "$raiz\requirements-lock.txt"
if (-not (Test-Path $bloqueo)) { Fallo "Falta requirements-lock.txt." }
$todas = Get-Content $bloqueo -Encoding UTF8 | ForEach-Object { $_.TrimStart([char]0xFEFF).Trim() } | Where-Object { $_ }
$torch = @($todas | Where-Object { $_ -match '^(torch|torchvision)==' } | ForEach-Object { $_ -replace '\+.*$', '' })
$resto = @($todas | Where-Object { $_ -notmatch '^(torch|torchvision)==' })
if ($torch.Count -ne 2) { Fallo "No se encontraron torch y torchvision en requirements-lock.txt." }

$gpu = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    try { $null = & nvidia-smi 2>$null; if ($LASTEXITCODE -eq 0) { $gpu = $true } } catch { }
}
if ($gpu) {
    $indice = 'https://download.pytorch.org/whl/cu126'
    Write-Host "  GPU NVIDIA detectada: PyTorch con CUDA."
} else {
    $indice = 'https://download.pytorch.org/whl/cpu'
    Write-Host "  Sin GPU NVIDIA: PyTorch para CPU."
}

& $py -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fallo "No se pudo actualizar pip." }
& $py -m pip install @torch --index-url $indice
if ($LASTEXITCODE -ne 0) { Fallo "Falló la instalación de PyTorch. Revise la conexión a internet y el mensaje de pip de arriba." }

$temporal = Join-Path $env:TEMP 'requirements-sin-torch.txt'
[IO.File]::WriteAllLines($temporal, [string[]]$resto, (New-Object Text.UTF8Encoding($false)))
& $py -m pip install -r $temporal
$codigo = $LASTEXITCODE
Remove-Item $temporal -ErrorAction SilentlyContinue
if ($codigo -ne 0) { Fallo "Falló la instalación de las dependencias de Python." }

# Pruebas automáticas y evaluación de voz (pytest, jiwer, num2words...). La aplicación no las
# necesita, así que un fallo aquí solo se avisa.
& $py -m pip install -r "$raiz\requirements-evaluacion.txt"
if ($LASTEXITCODE -ne 0) {
    Write-Host "  AVISO: no se instalaron las dependencias de las pruebas y la evaluación (la aplicación funciona igual)." -ForegroundColor Yellow
}

# 4. Modelos de voz locales (Parakeet y Piper, ~0,7 GB): si la carpeta ya los trae en modelos_voz\ no se
# vuelven a bajar, y después la aplicación funciona sin conexión. Si falla, se bajan al primer uso.
Write-Host "4/6 Modelos de voz..."
& $py -m backend.app.voz.descargar_modelos
if ($LASTEXITCODE -ne 0) {
    Write-Host "  AVISO: no se pudieron descargar los modelos de voz. Se intentará de nuevo al usar la voz, o ejecute:" -ForegroundColor Yellow
    Write-Host "         .venv\Scripts\python.exe -m backend.app.voz.descargar_modelos" -ForegroundColor Yellow
}

# 5. Base de datos. Si el .env trae la contraseña de otro equipo, PostgreSQL la rechaza (código 3) y se pide.
Write-Host "5/6 Base de datos..."
for ($intento = 1; ; $intento++) {
    & $py "$raiz\database\crear_bd.py"
    $codigo = $LASTEXITCODE
    if ($codigo -eq 0) { break }
    if ($codigo -eq 3 -and $intento -le 3) {
        Guardar-Clave (Pedir-Clave)
        continue
    }
    if ($codigo -eq 3) { Fallo "PostgreSQL sigue rechazando la contraseña. Corrija DB_PASSWORD en el archivo .env y vuelva a ejecutar este script." }
    Fallo "No se pudo crear la base de datos. Revise que el servicio de PostgreSQL esté iniciado y los datos DB_ del .env."
}
if (Test-Path "$raiz\database\copia_datos.json") {
    & $py "$raiz\database\copia_datos.py" importar "$raiz\database\copia_datos.json"
    if ($LASTEXITCODE -eq 2) {
        Write-Host "  La copia ya estaba cargada (la base ya tenía datos, no se tocó)."
    } elseif ($LASTEXITCODE -ne 0) {
        Fallo "Falló la importación de la copia de datos (código $LASTEXITCODE)."
    } else {
        Write-Host "  Copia de datos importada."
    }
}

# 6. Frontend (npm.cmd y no npm: el npm.ps1 de Node no corre si Windows bloquea los scripts).
Write-Host "6/6 Dependencias del frontend..."
Push-Location "$raiz\frontend"
if (Test-Path "package-lock.json") { npm.cmd ci } else { npm.cmd install }
$codigo = $LASTEXITCODE
Pop-Location
if ($codigo -ne 0) { Fallo "Falló la instalación de las dependencias del frontend." }

Write-Host ""
Write-Host "Instalación terminada." -ForegroundColor Green
Write-Host "Para abrir la aplicación:  powershell -ExecutionPolicy Bypass -File .\iniciar.ps1"
Write-Host "Se abre en http://localhost:5180"
