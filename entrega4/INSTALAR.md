# Instalar la aplicación en otro equipo

Inventario de una vitrina con YOLO y un asistente de voz que responde preguntas sobre el inventario: catálogo, sesiones de captura con sus etiquetas, entrenamiento del modelo, monitoreo en vivo y consultas habladas o escritas.

## Requisitos

- Windows 10 u 11, con conexión a internet durante la instalación (después la aplicación, incluida la voz, funciona sin conexión).
- Espacio libre: unos 12 GB (PyTorch y demás dependencias de Python, los modelos de voz, Node y PostgreSQL), más el tamaño de la carpeta.
- Micrófono y parlantes para hablar con el asistente. Sin micrófono se le pueden escribir las preguntas.
- Una GPU NVIDIA ayuda al entrenar el detector, pero no es necesaria. El asistente de voz funciona en CPU.

Instale primero estos tres programas (una sola vez):

1. **Python 3.11**: <https://www.python.org/downloads/release/python-3119/>. En el instalador marque **«Add python.exe to PATH»**.
2. **Node.js 22 LTS**: <https://nodejs.org/en/download>.
3. **PostgreSQL 18**: <https://www.postgresql.org/download/windows/>. Anote la **contraseña del usuario `postgres`** que elija durante la instalación; deje el puerto **5432**.

## Pasos

1. Descargue la carpeta y déjela en una ruta corta, por ejemplo `C:\entrega4` (si la descarga llega como .zip, descomprímala ahí).
   Evite carpetas muy anidadas, como el Escritorio de OneDrive: Windows limita las rutas a 260
   caracteres y la instalación de PyTorch fallaría.
2. Abra PowerShell en esa carpeta (en el Explorador: clic derecho dentro de la carpeta con Mayús pulsada, «Abrir ventana de PowerShell aquí»).
3. Instale (una vez; pide la contraseña de PostgreSQL y tarda entre 10 y 30 minutos, según la conexión):

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\instalar.ps1
   ```

   El script crea el entorno de Python, descarga los modelos de voz si la carpeta no los trae (unos 0,7 GB), crea la base de datos con los datos del proyecto e instala el frontend. Si la carpeta trae un `.venv` o un `.env` de otro computador, rehace el entorno y pide la contraseña de PostgreSQL de este equipo.

4. Abra la aplicación:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\iniciar.ps1
   ```

   Se abren dos ventanas, «Backend» y «Frontend» (no las cierre), y cuando las dos responden, el navegador en <http://localhost:5180>. Para cerrar la aplicación, cierre esas dos ventanas.

## Qué va a ver

- **Asistente de voz**: el botón del micrófono, presente en todas las páginas, abre el asistente. Pulse para hablar, haga la pregunta y pulse otra vez para terminar; el asistente responde por escrito y en voz alta. Por ejemplo: «¿Cuántas galletas cuca quedan?», «¿Cuánto se vendió hoy?», «¿Qué producto está por agotarse?». La primera pregunta tarda unos segundos más, mientras se cargan los modelos. El navegador pide permiso para usar el micrófono: acéptelo.
- **Asistente de voz** (página del menú): cómo funciona el asistente por dentro y los resultados del clasificador de intenciones en el conjunto de prueba.
- **Grabar frases**: la página con la que se grabaron las frases para evaluar el reconocimiento de voz.
- **Vitrina en vivo**: el monitoreo con el modelo entrenado. Si se marca la casilla «Anunciar en voz alta las ventas y reposiciones», el asistente anuncia en voz alta las ventas y reposiciones que detecta la cámara. Sin cámara se puede probar subiendo una foto para un conteo puntual.
- **Catálogo**: los 5 productos con sus precios y colores.
- **Sesiones de captura**: S01 a S14, con sus fotos y las etiquetas (cajas) dibujadas.
- **Entrenar modelo**: el último entrenamiento realizado, con sus métricas y gráficas.

## Pruebas automáticas

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

Son 406 pruebas y tardan alrededor de un minuto. Las de `test_voz_real.py` usan los modelos de voz descargados.

## Cómo repetir la evaluación de voz

Los resultados están en `docs\evidencias\voz\resultados_voz.md` y la metodología en `docs\05_investigacion_modelos_voz.md`. Para volver a comparar los reconocedores con las grabaciones de `datos\voz` (descarga los modelos que falten y puede tardar):

```powershell
.\.venv\Scripts\python.exe -m backend.app.voz.evaluacion stt --modelos parakeet,whisper:small
.\.venv\Scripts\python.exe -m backend.app.voz.evaluacion informe
```

## Cómo replicar el entrenamiento del detector

1. Entre a **Exportar dataset** y genere el dataset a partir de las etiquetas.
2. Entre a **Entrenar modelo** y lance un entrenamiento nuevo.

En un equipo sin GPU NVIDIA el entrenamiento funciona, pero es mucho más lento (puede tardar horas); reduzca las épocas si solo quiere comprobar que funciona.

## Archivos originales

En las sesiones, los enlaces de «Archivos originales» no abren: las fotos y videos originales no van en la carpeta por su tamaño. Las imágenes y las etiquetas sí están.

## Problemas comunes

- **«La ejecución de scripts está deshabilitada»**: use los comandos con `-ExecutionPolicy Bypass` tal como aparecen arriba.
- **Contraseña de PostgreSQL incorrecta**: `instalar.ps1` la vuelve a pedir. También puede abrir el archivo `.env` con el Bloc de notas, corregir `DB_PASSWORD` y volver a ejecutar `instalar.ps1`.
- **No se encuentra Python, Node o npm**: instálelos como se indica arriba y abra una PowerShell nueva (la anterior no ve los cambios del PATH).
- **Puerto ocupado** (8000 o 5180): cierre el programa que lo usa o las ventanas de una ejecución anterior de `iniciar.ps1`.
- **PostgreSQL no responde**: verifique que el servicio `postgresql-x64-18` esté iniciado (Servicios de Windows).
- **El asistente no habla o no entiende**: revise que el navegador tenga permiso para el micrófono y que el volumen esté activo. Si la instalación avisó que no pudo bajar los modelos de voz, ejecute `.\.venv\Scripts\python.exe -m backend.app.voz.descargar_modelos`.
- `instalar.ps1` se puede volver a ejecutar: no pisa el `.env` ni los datos ya cargados.
