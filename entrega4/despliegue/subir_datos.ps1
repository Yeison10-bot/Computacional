# Sube al servidor lo que no va en GitHub: la copia de la base de datos, las fotos de las
# sesiones, las evidencias, el último entrenamiento y el modelo entrenado (best.pt y best.json).
# Se corre en el portátil, desde la carpeta entrega4, DESPUÉS de despliegue/desplegar.sh en el
# servidor (necesita los contenedores de inventario4 creados):
#
#     powershell -ExecutionPolicy Bypass -File .\despliegue\subir_datos.ps1
#
# La copia de la base solo se carga si la del servidor no tiene datos propios (no pisa nada);
# las fotos y el modelo se reemplazan por los del portátil.

param([string]$Servidor = 'yeison10@100.122.55.32')

$raiz = Split-Path $PSScriptRoot -Parent
Set-Location $raiz
$ssh = "$env:SystemRoot\System32\OpenSSH\ssh.exe"   # el ssh de Git Bash no tiene la llave del servidor
$scp = "$env:SystemRoot\System32\OpenSSH\scp.exe"
$tar = "$env:SystemRoot\System32\tar.exe"
$app = 'inventario4-app'

function Fallo($mensaje) {
    Write-Host $mensaje -ForegroundColor Red
    exit 1
}

function Subir-AlVolumen($carpeta, [string[]]$elementos, $volumen) {
    # Empaqueta en un .tar, lo copia al servidor y lo descomprime dentro del volumen de Docker.
    $local = Join-Path $env:TEMP "subir_$volumen.tar"
    & $tar -cf $local -C $carpeta @elementos
    if ($LASTEXITCODE -ne 0) { Fallo "No se pudo empaquetar $($elementos -join ', ')." }
    Write-Host ("  {0:N0} MB" -f ((Get-Item $local).Length / 1MB))
    & $scp -q $local "${Servidor}:/tmp/subir_$volumen.tar"
    $codigo = $LASTEXITCODE
    Remove-Item $local -ErrorAction SilentlyContinue
    if ($codigo -ne 0) { Fallo "No se pudo copiar al servidor." }
    & $ssh $Servidor "docker run --rm -v ${volumen}:/d -v /tmp/subir_$volumen.tar:/datos.tar:ro alpine tar -C /d -xf /datos.tar; c=`$?; rm -f /tmp/subir_$volumen.tar; exit `$c"
    if ($LASTEXITCODE -ne 0) { Fallo "No se pudo descomprimir en el volumen $volumen." }
}

& $ssh $Servidor "docker inspect $app > /dev/null"
if ($LASTEXITCODE -ne 0) { Fallo "No existe el contenedor $app en el servidor: ejecute primero despliegue/desplegar.sh allá." }

Write-Host "1/4 Copia de la base de datos..."
& .\.venv\Scripts\python.exe database\copia_datos.py exportar database\copia_datos.json
if ($LASTEXITCODE -ne 0) { Fallo "No se pudo exportar la base de datos del portátil." }
& $scp -q database\copia_datos.json "${Servidor}:/tmp/copia_datos.json"
if ($LASTEXITCODE -ne 0) { Fallo "No se pudo copiar la base al servidor." }
& $ssh $Servidor "docker cp /tmp/copia_datos.json ${app}:/tmp/copia_datos.json && rm /tmp/copia_datos.json && docker exec $app python database/copia_datos.py importar /tmp/copia_datos.json"
if ($LASTEXITCODE -eq 2) { Write-Host "  La base del servidor ya tenía datos: no se tocó." }
elseif ($LASTEXITCODE -ne 0) { Fallo "Falló la importación en el servidor." }

Write-Host "2/4 Fotos, evidencias y último entrenamiento..."
$elementos = @(@('imagenes', 'evidencias') | Where-Object { Test-Path "datos\$_" })
$ultimo = Get-ChildItem datos\entrenamientos -Directory -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
if ($ultimo) { $elementos += "entrenamientos/$($ultimo.Name)" }
if (-not $elementos) { Fallo "No hay fotos en datos\ para subir." }
Subir-AlVolumen "$raiz\datos" $elementos 'inventario4_datos'

Write-Host "3/4 Modelo entrenado (best.pt y best.json)..."
$modelos = @(@('best.pt', 'best.json') | Where-Object { Test-Path "vision\modelos\$_" })
if ('best.pt' -notin $modelos) { Fallo "Falta vision\modelos\best.pt." }
Subir-AlVolumen "$raiz\vision\modelos" $modelos 'inventario4_modelos'

Write-Host "4/4 Reiniciando la app para que cargue el modelo..."
& $ssh $Servidor "docker restart $app > /dev/null && for i in `$(seq 1 60); do curl -fsS http://127.0.0.1:8091/api/salud > /dev/null 2>&1 && exit 0; sleep 2; done; exit 1"
if ($LASTEXITCODE -ne 0) { Fallo "La app no volvió a responder: revise 'docker compose logs app' en el servidor." }

Write-Host ""
Write-Host "Datos subidos. https://entrega4.yeison.stream" -ForegroundColor Green
