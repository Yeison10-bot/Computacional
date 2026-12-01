# Control automático de inventario de cafetería con visión computacional

Proyecto del tercer y cuarto corte de **Inteligencia Computacional II**.

Una cámara fija observa una vitrina con cinco tipos de productos. Un modelo YOLO
reconoce los productos en cada fotograma; cuando el conteo de un producto baja de
forma estable se registra un **retiro (venta)**, se descuenta del inventario en
PostgreSQL y se refleja en una interfaz web. Los aumentos estables se registran
como **reposición**.

En el cuarto corte se añade **lenguaje natural**: un asistente de voz al que se le pregunta en español
("¿cuántas leches hay?", "¿cuánto vendimos hoy?") y responde hablando con los datos reales del inventario.
Un clasificador de intenciones entrenado con frases propias entiende la pregunta (ver [docs/04_lenguaje_natural.md](docs/04_lenguaje_natural.md)).
La voz se reconoce y se sintetiza **en el propio equipo con modelos locales** (Whisper y Piper), sin servicios en la nube.

## Estructura

| Carpeta | Contenido |
|---|---|
| `docs/` | Alcance, arquitectura, informe y `evidencias/` (capturas, videos de demostración) |
| `datos/crudos/` | Fotos y videos originales sin procesar |
| `datos/dataset/` | Dataset en formato YOLO (`images/` y `labels/` con `train`, `val`, `test`) |
| `vision/` | Captura con OpenCV, detección con YOLO y lógica de eventos |
| `vision/entrenamiento/` | Scripts de entrenamiento y validación del modelo |
| `vision/modelos/` | Pesos entrenados |
| `backend/` | API con FastAPI |
| `backend/app/lenguaje/` | Asistente de voz: clasificador de intenciones, frases de entrenamiento y prueba, entidades y respuestas |
| `backend/app/voz/` | Voz local: decodificación de audio, detección de voz (Silero VAD), reconocimiento (Parakeet con onnx-asr; Whisper con faster-whisper como alternativa) y síntesis (Piper) |
| `backend/tests/` | Pruebas automáticas (pytest) del asistente y de la voz |
| `modelos_voz/` | Modelos de voz descargados (no se versiona; se crea con el paso de descarga) |
| `database/` | Esquema SQL y datos iniciales |
| `frontend/` | Interfaz web con React + Vite |

## Requisitos verificados en el equipo

- Python 3.11, Node.js 22, Git
- PostgreSQL 18 (puerto 5432)
- GPU NVIDIA RTX 3050 Laptop (4 GB)

## Instalación (una sola vez)

Todos los comandos se ejecutan en PowerShell, desde `D:\Tercer Corte\Vision_Computacional`.

```powershell
# 1. Entorno de Python (PyTorch con CUDA va primero y por separado)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe vision\verificar_entorno.py

# 1b. Modelos de voz locales (~0,7 GB, una sola vez; después la voz funciona sin internet)
.\.venv\Scripts\python.exe -m backend.app.voz.descargar_modelos

# 2. Configuración: copiar la plantilla y escribir la contraseña de PostgreSQL
Copy-Item .env.example .env
notepad .env

# 3. Base de datos: crea la BD, las tablas y los 5 productos
.\.venv\Scripts\python.exe database\crear_bd.py

# 4. Dependencias del frontend
cd frontend; npm install; cd ..
```

Para instalar en otro equipo (por ejemplo el del profesor) a partir de una copia de esta carpeta, vea [INSTALAR.md](INSTALAR.md). La carpeta debe llevar la copia de la base de datos, que se genera con `.\.venv\Scripts\python.exe database\copia_datos.py exportar database\copia_datos.json`.

## Ejecución

```powershell
powershell -ExecutionPolicy Bypass -File .\iniciar.ps1
```

Abre dos ventanas (backend y frontend) y el navegador en http://localhost:5180.
La documentación interactiva de la API queda en http://localhost:8000/docs.

## Asistente de voz (cuarto corte)

El modelo de intenciones ya viene entrenado (`backend/app/lenguaje/modelo/intenciones.joblib`). Para volver a
entrenarlo después de editar las frases de `backend/app/lenguaje/datos/` (compara tres modelos con validación
cruzada, evalúa en las frases de prueba y regenera el modelo, `metricas.json` y la matriz de confusión en
`docs/evidencias/`), desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe -m backend.app.lenguaje.entrenar
```

Pruebas automáticas (requieren pytest, jiwer y num2words: `.\.venv\Scripts\python.exe -m pip install -r requirements-evaluacion.txt`):

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

Si el archivo del modelo falta o no se puede leer, la API lo entrena en memoria al primer uso y sigue funcionando.

La voz usa modelos locales: Silero VAD (detecta si hay voz), Parakeet-TDT-0.6B-v3 `int8` con onnx-asr (voz a
texto, en CPU) y Piper `es_MX-claude-high` (texto a voz). Se descargan una sola vez con
`python -m backend.app.voz.descargar_modelos` (lo hace `instalar.ps1`) y quedan en `modelos_voz/`. Parakeet se
eligió por tener el menor error con las grabaciones reales; Whisper sigue disponible con
`VOZ_STT_MOTOR=faster-whisper` en el `.env` (`float16` en GPU NVIDIA, `int8` en CPU). Detalles, configuración y tiempos en
[docs/04_lenguaje_natural.md](docs/04_lenguaje_natural.md), sección 10.

## Interfaz web

| Sección | Para qué sirve |
|---|---|
| Panel | Existencias en vitrina, ventas e ingresos del día, stock bajo y últimos movimientos (se refresca cada 10 s) |
| Vitrina en vivo | Monitoreo continuo: la cámara fija (webcam o iPhone con Iriun) se analiza sin parar y cada retiro o reposición confirmado se registra solo. Muestra el video con las detecciones, el estado de cada producto y los eventos. También permite un conteo puntual subiendo una foto |
| Ventas y estadísticas | Unidades e ingresos por producto, por día y por hora; producto más vendido. Hoy, 7, 30 o 90 días |
| Historial | Todos los movimientos con fecha, origen, confianza del modelo y la foto que los produjo |
| Catálogo | Nombre, precio y stock mínimo de los 5 productos. Las existencias no se editan a mano: las actualiza la cámara. Incluye el botón **Reiniciar datos de prueba** |
| Sesiones de captura | Crear sesiones (S01, S02…) y subir videos y fotos. De los videos se extraen automáticamente los fotogramas quietos y distintos |
| Etiquetar | Dibujar las cajas de cada producto, con atajos de teclado |
| Exportar dataset | Ver el balance de cajas por categoría y generar `datos/dataset` en formato YOLO, dividido por video |
| Entrenar modelo | Entrenar YOLO11n en la GPU con el dataset exportado: avance por época, curvas, métricas por categoría en validación y prueba, matriz de confusión. Al terminar, el modelo nuevo (`vision/modelos/best.pt`) reemplaza al provisional |
| Asistente de voz | Preguntar con la voz o escribiendo ("¿cuántas galletas cuca hay?", "¿cuál es el producto más vendido?") y escuchar la respuesta. Muestra la intención detectada, la confianza, las entidades reconocidas y las métricas del clasificador. La voz se procesa en el servidor con modelos locales (no necesita internet una vez descargados); el micrófono requiere `localhost` o HTTPS |
