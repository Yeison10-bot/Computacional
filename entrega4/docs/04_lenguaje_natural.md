# Etapa 4 — Lenguaje natural: asistente de voz

## 1. Objetivo

Permitir consultar el inventario en español, hablando o escribiendo, y recibir la
respuesta por voz. Ejemplos: "¿cuántas leches hay?", "¿cuánto vendimos hoy?",
"¿qué productos hay que reponer?".

El componente de inteligencia artificial de este corte es un **clasificador de intenciones
entrenado** con frases propias (TF-IDF más un modelo lineal, en la línea del trabajo con
Naive Bayes y SVM de la entrega anterior). No es un conjunto de reglas con palabras clave:
la intención se aprende de ejemplos y se evalúa con frases que el modelo no vio.

## 2. Flujo completo

```mermaid
flowchart LR
    VOZ["Voz del usuario"] -->|"POST /api/voz/transcribir<br/>(VAD + Whisper local)"| TXT["Texto"]
    TXT -->|"POST /api/asistente/preguntar"| NORM["Normalización"]
    NORM --> CLF["Clasificador<br/>de intención"]
    NORM --> ENT["Entidades<br/>producto y periodo"]
    CLF --> CONS["Consulta a<br/>PostgreSQL"]
    ENT --> CONS
    CONS --> RESP["Redacción de la<br/>respuesta"]
    RESP -->|"POST /api/voz/sintetizar<br/>(Piper local)"| SINT["Audio WAV"]
    SINT --> OIDO["Respuesta hablada"]
```

| Paso | Dónde ocurre | Qué hace |
|---|---|---|
| Voz → texto | Backend (`voz/`) | El navegador graba el audio y lo envía; el servidor detecta si hay voz (Silero VAD) y la transcribe con Parakeet (onnx-asr), todo en local |
| Texto → intención | Backend (`lenguaje/clasificador.py`) | Clasifica la pregunta; si la confianza es baja, la intención es `desconocida` |
| Texto → entidades | Backend (`lenguaje/entidades.py`) | Detecta el producto y el periodo mencionados |
| Consulta | Backend (`lenguaje/consultas.py`) | Lee de la base solo lo que la intención necesita (solo lectura) |
| Respuesta | Backend (`lenguaje/respuestas.py`) | Redacta un texto listo para ser hablado |
| Texto → voz | Backend (`voz/`) | Piper convierte la respuesta en un audio WAV que el navegador reproduce |

El texto se normaliza antes de clasificar y de buscar entidades (`lenguaje/texto.py`):
minúsculas, sin tildes ni signos de puntuación, `ñ` como `n`, separador de miles
eliminado (`3.500` → `3500`) y números escritos con letras convertidos a dígitos
(`siete días` → `7 dias`). Así el resultado no depende de si el reconocedor de voz
puso o no tildes y puntuación.

## 3. Intenciones

Las claves son fijas porque la interfaz las usa.

| Clave | Qué responde | Ejemplos |
|---|---|---|
| `existencias` | Unidades en vitrina de un producto o de todos | "¿Cuántas avenas hay?", "¿Cuántas galletas cuca quedan?" |
| `ventas` | Unidades e ingresos vendidos en un periodo | "¿Cuánto vendimos hoy?", "¿Cuántas leches se vendieron esta semana?" |
| `mas_vendido` | Producto con más unidades vendidas en un periodo | "¿Cuál es el producto más vendido?", "¿Qué se vendió más ayer?" |
| `stock_bajo` | Productos con existencias en o por debajo del stock mínimo | "¿Qué productos tienen stock bajo?", "¿Qué hay que reponer?" |
| `precio` | Precio de un producto o lista de precios | "¿Cuánto cuesta la leche?", "Dime los precios." |
| `ultimo_movimiento` | Último retiro, reposición o ajuste registrado | "¿Cuál fue el último movimiento?", "¿Qué acaba de pasar?" |
| `saludo` | Saludo y presentación del asistente | "Hola", "Buenos días" |
| `ayuda` | Qué puede hacer el asistente | "¿Qué puedes hacer?", "Necesito ayuda" |
| `agradecimiento` | Cierre cortés | "Gracias", "Muchas gracias" |
| `desconocida` | Pregunta fuera de lo que el asistente sabe: responde con ejemplos de lo que sí puede contestar | "¿Cuál es la capital de Japón?" |

`stock_bajo` usa el mismo criterio que la interfaz: existencias **menores o iguales** al
stock mínimo del producto.

## 4. Entidades

**Producto.** Se identifica por sinónimos de cada categoría del detector y por las
palabras del nombre que tenga el producto en el catálogo (que el usuario puede editar).
Tolera errores de escritura y de reconocimiento con `difflib`, siempre que la palabra empiece
con la misma letra (por ejemplo "craqueña" por "crakeña", "lecha" por "leche"). Si la pregunta nombra dos
productos distintos, no se elige ninguno y la respuesta cubre todos.

Una palabra que nombra a **dos o más productos activos** no identifica a ninguno por sí sola:
"galleta" está en Crakeña, Ducales y Cuca, así que "¿cuántas galletas hay?" se contesta con todos
los productos y "¿cuántas galletas cuca hay?" con Cuca. Si solo quedara una galleta activa, "galletas" sí la
identificaría.

| Categoría | Producto | Sinónimos |
|---|---|---|
| `avena_original` | Avena original | avena, avenita |
| `galleta_crakena` | Galleta Crakeña | crakeña, craqueña, crakenita, cracker, craker, galleta, galletita, galletica |
| `galleta_ducales` | Galletas Ducales | ducales, ducal, ducalita, galleta, galletita, galletica |
| `leche_entera` | Leche entera | leche, lechita, lechecita |
| `galleta_cuca` | Galleta Cuca | cuca, cuquita, galleta, galletita, galletica |

Los plurales ("cucas", "leches") se reconocen sin listarlos.

**Periodo.** `hoy` (1 día), `ayer` (1 día), `semana` (7 días), `mes` (30 días) y `total`
(sin límite de fecha). En `ventas` y `mas_vendido`, si no se menciona ninguno, se usa
`hoy`. Los días se cuentan igual que en la página de Estadísticas (los últimos N días
incluyen hoy), por lo que las cifras coinciden. Se reconocen expresiones como "esta semana",
"últimos siete días", "este mes", "en total", "histórico" o "desde siempre".

## 5. Dataset de frases

Archivos en `backend/app/lenguaje/datos/`, con el formato `intencion,frase`:

| Archivo | Frases | Uso |
|---|---|---|
| `frases_entrenamiento.csv` | 319 (31 a 33 por intención y 35 de `desconocida`) | Entrenar y comparar modelos con validación cruzada |
| `frases_prueba.csv` | 100 (10 por cada una de las 10 clases) | Medir la generalización: frases con otra redacción, ninguna copiada del entrenamiento |

Las frases están en español colombiano e incluyen variantes habituales del reconocimiento
de voz: sin tildes, sin signos de puntuación y con sinónimos de producto. La clase
`desconocida` del entrenamiento reúne preguntas fuera de tema ("¿qué hora es?", "cuéntame
un chiste") y funciona como clase de rechazo; el umbral de confianza actúa además como
segunda protección. Una prueba automática verifica que ninguna frase de prueba aparezca en
el entrenamiento.

## 6. Modelo y resultados

### 6.1 Representación y modelos comparados

Cada frase se normaliza y se convierte en un vector TF-IDF que une dos vistas:

- palabras sueltas y pares de palabras (n-gramas de 1 a 2);
- n-gramas de caracteres de 2 a 5 dentro de cada palabra (`char_wb`), que ayudan con las
  frases cortas y con las palabras mal escritas o mal reconocidas.

Se compararon tres clasificadores sobre el mismo vector, con validación cruzada
estratificada de 5 pliegues sobre las frases de entrenamiento:

| Modelo | Exactitud (CV) | F1 macro (CV) | Desviación del F1 | Log loss (CV) |
|---|---|---|---|---|
| Naive Bayes multinomial | 0,8778 | 0,8729 | 0,0645 | 0,520 |
| **Regresión logística** | 0,8622 | 0,8605 | 0,0772 | **0,413** |
| SVM lineal (calibrado) | 0,8591 | 0,8587 | 0,0735 | 0,529 |

Las diferencias de F1 entre los tres son menores que la desviación entre pliegues, es
decir, hay un empate técnico. La regla de elección (`entrenar.py`) es: entre los modelos
cuyo F1 macro está dentro de una desviación estándar del mejor, se elige el de menor
*log loss*, porque es el que entrega probabilidades más confiables y esa probabilidad es la
confianza que usa el umbral. El modelo elegido es la **regresión logística**
(C = 30). Naive Bayes tiende a dar confianzas cercanas a 1 incluso en frases ajenas; el SVM
necesita calibración adicional para producir probabilidades.

### 6.2 Resultados en el conjunto de prueba

Con el umbral de 0,45 (elegido con validación cruzada, sección 7), sobre 100 frases nunca vistas:

- **Exactitud: 0,91**
- **F1 macro: 0,9129**

| Intención | Precisión | Recall | F1 | Soporte |
|---|---|---|---|---|
| existencias | 1,00 | 0,90 | 0,95 | 10 |
| ventas | 0,83 | 1,00 | 0,91 | 10 |
| mas_vendido | 1,00 | 0,90 | 0,95 | 10 |
| stock_bajo | 1,00 | 0,90 | 0,95 | 10 |
| precio | 1,00 | 0,90 | 0,95 | 10 |
| ultimo_movimiento | 1,00 | 0,80 | 0,89 | 10 |
| saludo | 1,00 | 0,80 | 0,89 | 10 |
| ayuda | 0,77 | 1,00 | 0,87 | 10 |
| agradecimiento | 1,00 | 1,00 | 1,00 | 10 |
| desconocida | 0,69 | 0,90 | 0,78 | 10 |

Matriz de confusión (filas: intención real; columnas: intención predicha). Imagen:
`docs/evidencias/matriz_confusion_intenciones.png`.

![Matriz de confusión](evidencias/matriz_confusion_intenciones.png)

Los errores son pocos y de tipo semántico: dos frases sobre el producto más vendido y el último
movimiento ("quién lidera en ventas hoy", "hace cuánto se vendió algo") se clasificaron como `ventas`
(comparten vocabulario como "vende" o "ventas"), dos saludos coloquiales ("qué onda", "cómo amaneció") y
una frase fuera de tema ("me puedes decir la hora exacta") como `ayuda`, y cuatro frases válidas quedaron
como `desconocida` por su baja confianza. Una de ellas, "dime el número de cucas disponibles", cae por
una palabra de marca ("cucas") que el modelo casi no vio en el entrenamiento: las marcas del catálogo
son el punto débil del clasificador, y por eso las frases de entrenamiento y de prueba las incluyen.
Con 10 frases por clase, una frase equivale a 10 puntos porcentuales de recall en su clase: las cifras
son indicativas, no definitivas.

## 7. Umbral de confianza

La confianza es la probabilidad que el modelo asigna a la intención más probable. Si es
menor que **0,45**, la intención se declara `desconocida` y la respuesta lista lo que sí se
puede preguntar. En ese caso, `confianza` conserva la probabilidad de la mejor
alternativa, y `alternativas` muestra las tres intenciones más probables.

El valor se elige **solo con los datos de entrenamiento**, nunca con el conjunto de prueba.
`entrenar.py` calcula, con la misma validación cruzada estratificada de 5 pliegues, la
probabilidad "fuera de pliegue" de cada frase de entrenamiento (el modelo no la vio al
calcularla), aplica la misma regla que usa la aplicación (confianza menor que el umbral ->
`desconocida`) y recorre la rejilla de umbrales. Se elige el de mayor F1 macro; si dos empatan,
el más pequeño. El resultado queda guardado junto al modelo (`intenciones.joblib`) y en
`metricas.json` (`modelo.umbral_confianza` y `barrido_umbral_cv`), y es el que usa el asistente
en ejecución (`GET /api/asistente/modelo` lo informa). El conjunto de prueba se evalúa una sola
vez, con el umbral ya fijado.

Barrido en validación cruzada (319 frases de entrenamiento):

| Umbral | 0,25 | 0,30 | 0,35 | 0,40 | **0,45** | 0,50 | 0,55 | 0,60 | 0,70 |
|---|---|---|---|---|---|---|---|---|---|
| Exactitud | 0,868 | 0,862 | 0,865 | 0,865 | **0,872** | 0,868 | 0,856 | 0,840 | 0,774 |
| F1 macro | 0,869 | 0,864 | 0,869 | 0,871 | **0,880** | 0,880 | 0,873 | 0,861 | 0,812 |

El máximo de F1 macro está en **0,45**, que coincide con el valor usado antes de separar la
selección. Con umbrales bajos el modelo responde casi siempre, aunque sea con poca seguridad;
con umbrales altos descarta preguntas válidas como `desconocida`, y el rendimiento cae por
encima de 0,50 (0,45 y 0,50 casi empatan; se elige el menor). Como el umbral no se ajustó con las frases de prueba, la exactitud de 0,91 de
la sección 6.2 no está sesgada por esa elección (sigue siendo una estimación con solo 100 frases).
Si el modelo se entrena en memoria (sin el archivo guardado ni el barrido), se usa 0,45 como valor de respaldo.

## 8. Respuestas habladas

Las respuestas se construyen con funciones puras (`respuestas.py`) que reciben datos simples
y no tocan la base, por lo que se prueban sin base de datos. Reglas para que suenen bien:

- Precios con la palabra "pesos": "3.500 pesos", no "$3.500"; "1 unidad", "3 unidades".
- Sin símbolos: el nombre del catálogo se adapta ("Galleta / avena (sin sal)" se dice "Galleta o
  avena, sin sal").
- Sin producto, `existencias` y `precio` listan todos los productos activos.
- Tiempos relativos: "hace 5 minutos", "hace 2 horas".

Ejemplo: "Hoy se vendieron 2 unidades, por 6.000 pesos."

## 9. API

Las rutas exigen sesión, igual que el resto de `/api/*` (middleware de `auth.py`).

`POST /api/asistente/preguntar` con `{"texto": "..."}` (1 a 300 caracteres) responde:

```json
{
  "texto": "cuántas crakeñas hay",
  "intencion": "existencias",
  "confianza": 0.9838,
  "alternativas": [{"intencion": "existencias", "confianza": 0.9838},
                   {"intencion": "ventas", "confianza": 0.008},
                   {"intencion": "stock_bajo", "confianza": 0.002}],
  "entidades": {
    "producto": {"id": 2, "nombre": "Galleta Crakeña", "categoria": "galleta_crakena"},
    "periodo": null
  },
  "respuesta": "De Galleta Crakeña hay 1 unidad en la vitrina."
}
```

`GET /api/asistente/modelo` devuelve las intenciones con ejemplos, los datos del modelo
(nombre, cantidad de frases, umbral, fecha de entrenamiento) y las métricas guardadas
(comparación de modelos y resultados de prueba con la matriz de confusión).

Rutas de voz (sección 10), también con sesión:

| Ruta | Función |
|---|---|
| `POST /api/voz/transcribir` | Audio (`audio`, y `modelo` opcional) → `{texto, hay_voz, modelo, duracion_audio_s, duracion_voz_s, tiempo_s}`. 400 si no se puede decodificar; 413 si dura más de 30 s o pesa más de 10 MB |
| `POST /api/voz/sintetizar` | `{"texto": "..."}` (1 a 500 caracteres) → audio WAV; cabeceras `X-Modelo` y `X-Tiempo-S` |
| `GET /api/voz/modelos` | Motores activos y si ya están cargados en memoria |
| `GET /api/voz/grabaciones/frases` | Frases a grabar de un `hablante` y su estado |
| `POST /api/voz/grabaciones` | Guarda (o reemplaza) la grabación de una frase |
| `GET /api/voz/grabaciones/audio/{hablante}/{frase_id}` | Reproduce una grabación |
| `DELETE /api/voz/grabaciones/{hablante}/{frase_id}` | Elimina una grabación |

El `hablante` debe cumplir `^[a-z0-9_-]{1,30}$` y la `frase_id` debe existir (si no, 422 o 404).

## 10. Voz local (reconocimiento y síntesis)

Hasta la versión anterior la voz usaba la Web Speech API del navegador, que en Chrome y Edge
envía el audio a un servicio en la nube. Ahora **todo se ejecuta en el equipo donde corre el
backend**, sin servicios externos; solo la descarga inicial de los modelos requiere internet.

### 10.1 Pipeline

```mermaid
flowchart LR
    MIC["Micrófono<br/>(webm/opus)"] --> DEC["Decodificación<br/>16 kHz mono (PyAV)"]
    DEC --> VAD["VAD<br/>Silero"]
    VAD -->|"sin voz"| NADA["hay_voz = false<br/>(no se transcribe)"]
    VAD -->|"con voz, recortada"| ASR["Parakeet<br/>(onnx-asr)"]
    ASR --> TXT["Texto"]
```

1. **Decodificación** (`voz/audio.py`): acepta webm/opus (lo que produce `MediaRecorder`), ogg y
   wav, y lo convierte a 16 kHz, mono, `float32`. Rechaza audios de más de 30 s o archivos de
   más de 10 MB.
2. **VAD** (`voz/vad.py`): Silero VAD calcula los tramos con voz. Se recorta el silencio del
   inicio y del final (con 0,25 s de margen) y, si no hay voz, se responde `hay_voz: false`
   **sin llamar al reconocedor**: Whisper, por ejemplo, inventa texto ("Gracias por ver el video") cuando recibe
   silencio o ruido.
3. **Reconocimiento** (`voz/stt.py`): Parakeet-TDT-0.6B-v3 de NVIDIA en su versión `int8`,
   ejecutado en la CPU con ONNX Runtime mediante `onnx-asr`, sin PyTorch ni NeMo. Se eligió porque
   tuvo el menor error de palabras con las grabaciones reales y es rápido en CPU
   ([resultados](evidencias/voz/resultados_voz.md)). Whisper (faster-whisper) queda como alternativa
   con `VOZ_STT_MOTOR=faster-whisper`: recibe un *prompt* inicial con el vocabulario de la cafetería
   (los nombres de los productos activos del catálogo, como Crakeña, Ducales o Cuca, y palabras como
   existencias o ventas) para sesgar la transcripción hacia esas palabras; `POST /api/voz/transcribir`
   lo arma con la base y, si no puede leerla, usa un texto fijo con el catálogo inicial; se puede
   desactivar con `VOZ_STT_PROMPT=false`. Parakeet no admite *prompt*.
4. **Síntesis** (`voz/tts.py`): Piper genera el WAV de la respuesta.

### 10.2 Modelos

| Etapa | Modelo | Tamaño | Notas |
|---|---|---|---|
| VAD | Silero VAD v6 (ONNX) | ~2 MB | Viene dentro del paquete `faster-whisper`; no se descarga |
| Reconocimiento | Parakeet-TDT-0.6B-v3 `int8` (onnx-asr, ONNX Runtime) | ~640 MB | Predeterminado |
| Reconocimiento (alternativa) | Whisper `small` (faster-whisper, CTranslate2) | ~460 MB | Con `VOZ_STT_MOTOR=faster-whisper`. También `tiny`, `base`, `medium`, `large-v3`, `turbo` |
| Síntesis | Piper `es_MX-claude-high` | ~63 MB | Español de México, calidad alta |

Cada etapa es un **registro de motores** (`MOTORES_STT`, `MOTORES_TTS`). Hay tres reconocedores
registrados: `parakeet`, `faster-whisper` y `vosk` (este último necesita `requirements-evaluacion.txt`).
Agregar otro (wav2vec2, por ejemplo) consiste en una clase nueva con `@registrar_stt("nombre")`, sin
tocar la API; el motor activo se elige en el `.env`.

### 10.3 Dónde quedan los archivos y cómo descargarlos

Los modelos se guardan en `modelos_voz/` (en la raíz del proyecto, fuera de git):
`modelos_voz/parakeet/tdt-0.6b-v3/`, `modelos_voz/whisper/<tamaño>/` (solo si se usa Whisper) y
`modelos_voz/piper/<voz>.onnx`. Para dejar todo listo y
trabajar sin conexión:

```powershell
.\.venv\Scripts\python.exe -m backend.app.voz.descargar_modelos
# además Whisper, para usarlo como alternativa: ... descargar_modelos --whisper small
```

`instalar.ps1` ejecuta este paso. Lo que ya está descargado no se vuelve a bajar. Si falta un
modelo y `VOZ_DESCARGA_AUTOMATICA=true` (valor por defecto), se descarga la primera vez que se
usa; con `false` la API responde 503 y pide ejecutar el comando anterior. Los modelos se cargan
en memoria al primer uso (la primera petición tarda más) y se reutilizan después.

### 10.4 Configuración (`.env`)

| Clave | Valor por defecto | Significado |
|---|---|---|
| `VOZ_STT_MODELO` | `tdt-0.6b-v3` | Modelo del reconocedor; con `faster-whisper`, el tamaño de Whisper (`small` por defecto) |
| `VOZ_STT_DISPOSITIVO` | `auto` | Solo Whisper: `auto` usa la GPU NVIDIA si hay y si no la CPU; también `cpu` o `cuda`. Parakeet usa la CPU |
| `VOZ_STT_PROMPT` | `true` | Solo Whisper: prompt inicial con vocabulario del dominio |
| `VOZ_TTS_VOZ` | `es_MX-claude-high` | Voz de Piper |
| `VOZ_STT_MOTOR`, `VOZ_TTS_MOTOR` | `parakeet`, `piper` | Motor activo de cada etapa (reconocimiento: `parakeet`, `faster-whisper` o `vosk`) |
| `VOZ_MODELOS_DIR` | `modelos_voz` | Carpeta de modelos |
| `VOZ_DESCARGA_AUTOMATICA` | `true` | Descargar al primer uso lo que falte |
| `VOZ_AUDIO_MAX_S`, `VOZ_SUBIDA_MAX_MB` | `30`, `10` | Límites de duración y de tamaño del audio |
| `VOZ_GRABACIONES_DIR` | `datos/voz` | Carpeta de las grabaciones de evaluación |

Todas son opcionales: sin ellas se usan los valores por defecto.

### 10.5 CPU frente a GPU

Parakeet corre en la CPU: con las 100 grabaciones de prueba, en un portátil con Intel Core i5-12500H,
tardó en promedio 0,50 s por frase (RTF de 0,24), frente a 1,89 s de Whisper `small` (RTF de 0,90).

En CPU, faster-whisper usa cuantización `int8`; con GPU NVIDIA usa `float16` (necesita las
librerías CUDA/cuBLAS instaladas). Con `VOZ_STT_DISPOSITIVO=auto`, si la GPU se anuncia pero
falla al cargar, el servicio vuelve a la CPU y sigue funcionando. Medición de humo con modelos
reales **en CPU** (Whisper `small` int8, frases de 1,4 a 2,8 s de voz, una sola prueba, sin
repeticiones): transcripción ≈ 1,2 s por frase una vez cargado el modelo (≈ 2,4 s la primera
vez, que incluye la carga), VAD ≈ 0,01 s y síntesis de Piper ≈ 0,1 s por frase. No se midió en GPU.
Si se usa Whisper en una CPU lenta, conviene `VOZ_STT_MODELO=base`, que es más rápido y algo menos exacto.

### 10.6 Grabaciones para evaluar la transcripción

Para medir el error de palabras (WER) de cada modelo con voces reales, la API guarda
grabaciones de las frases de `frases_prueba.csv` y `frases_entrenamiento.csv`:
`datos/voz/<hablante>/<frase_id>.wav` (16 kHz, mono) y `datos/voz/metadatos.csv`. Los ids
(`p001`..., `e001`...) son la posición de la fila en cada CSV. No usan la base de datos y
`datos/voz/` está en `.gitignore`.

| Requisito | Detalle |
|---|---|
| Navegador | Cualquiera que permita grabar con `MediaRecorder` |
| Contexto seguro | El micrófono solo se habilita en `localhost` o con HTTPS |
| Permisos | El navegador pide permiso para usar el micrófono |
| Alternativa | Escribir la pregunta en la caja de texto equivale a hablarla |

## 11. Reproducir el entrenamiento y las pruebas

Desde la raíz del proyecto:

```powershell
# Entrenar, comparar modelos, evaluar y guardar modelo, métricas y matriz de confusión
.\.venv\Scripts\python.exe -m backend.app.lenguaje.entrenar

# Pruebas automáticas (requiere pip install pytest)
.\.venv\Scripts\python.exe -m pytest backend\tests -q

# Descargar los modelos de voz (Parakeet y Piper) para trabajar sin conexión
.\.venv\Scripts\python.exe -m backend.app.voz.descargar_modelos

# Prueba de humo con los modelos reales (se omite si no están descargados); -s muestra los tiempos
.\.venv\Scripts\python.exe -m pytest backend\tests\test_voz_real.py -s
```

Archivos generados: `backend/app/lenguaje/modelo/intenciones.joblib` (unos 190 KB),
`backend/app/lenguaje/modelo/metricas.json` y `docs/evidencias/matriz_confusion_intenciones.png`.
En ejecución, la API carga el modelo la primera vez que se usa; si el archivo falta, está
dañado o fue creado con otra versión de scikit-learn, lo entrena en memoria con el CSV y sigue
funcionando. Versiones fijadas en `requirements-lock.txt`: scikit-learn 1.9.1, SciPy 1.17.1,
joblib 1.6.0, narwhals 2.29.0 y threadpoolctl 3.8.0.

## 12. Limitaciones

- El vocabulario es el de unas 320 frases: expresiones muy distintas o jerga local pueden
  clasificarse mal o caer en `desconocida`.
- Solo se entiende **una pregunta por frase** y un producto a la vez; "avena y leche" se trata
  como pregunta sobre todos los productos.
- Los periodos son los cinco fijos; no se interpretan fechas ni rangos como "del 3 al 10".
- El asistente solo **consulta**: no registra ventas, no repone ni cambia precios.
- El conjunto de prueba es pequeño (100 frases) y lo redactó el mismo equipo que el
  entrenamiento, por lo que la exactitud real con otras personas puede ser menor.
- La calidad de la transcripción depende del modelo de Whisper elegido, del micrófono y del ruido
  ambiente; en CPU, los modelos grandes (`medium`, `large-v3`) son demasiado lentos para conversar.
- Whisper puede equivocar nombres propios o palabras poco frecuentes; el prompt con vocabulario
  ayuda pero no lo garantiza.
- Las transcripciones de un mismo modelo se atienden de una en una: si dos personas piden a la vez,
  la segunda espera.
