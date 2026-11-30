# Etapa 4 — Investigación de modelos para el asistente de voz local

Fecha de la investigación: 28 de noviembre de 2026.

## 0. Contexto y criterios

El asistente de voz de la aplicación de inventario debe funcionar **100 % en local**
(sin APIs en la nube), en español de Colombia, con este flujo:

micrófono → detección de voz (VAD) → voz a texto (ASR) → clasificador de intenciones
TF-IDF (ya entrenado) → respuesta → texto a voz (TTS).

Restricciones de hardware:

- Portátil del estudiante: Windows, Python 3.11, NVIDIA RTX 3050 Laptop con 4 GB de VRAM.
- El computador del profesor puede **no tener GPU**, por lo que el uso en vivo debe ser
  viable en CPU.

Criterios de comparación: calidad en español (WER publicado), velocidad en CPU,
tamaño, licencia e instalación en Windows con Python 3.11.

Convenciones del documento:

- **WER** = tasa de error de palabras (menor es mejor). **MLS** = Multilingual
  LibriSpeech. **FLEURS** = corpus multilingüe de lectura de frases. **RTF** = factor
  de tiempo real (tiempo de proceso / duración del audio; menor que 1 es más rápido
  que el tiempo real). **RTFx** = inverso del RTF (mayor es mejor).
- "no publicado" significa que la fuente consultada no entrega ese dato. No se
  estimaron cifras sin respaldo.
- Los números entre corchetes, por ejemplo [3], remiten a la sección 7. Los WER de
  distintos corpus **no son comparables entre sí** (cada corpus tiene su dificultad).
- Las versiones de paquetes corresponden a las páginas de PyPI consultadas en la fecha
  indicada.

---

## 1. Voz a texto (ASR)

### 1.1 Familia Whisper (OpenAI) con faster-whisper

**Qué es.** Modelo codificador-decodificador Transformer entrenado con 680.000 horas de
audio con transcripciones recopiladas de internet: 438.000 h de inglés, 126.000 h de
otros idiomas con transcripción en inglés y 117.000 h de otros idiomas con su propia
transcripción, en 98 idiomas [1][2]. La tarjeta del modelo no indica las horas de
español [2]. **faster-whisper** es una reimplementación sobre **CTranslate2** que
permite cuantización int8 en CPU y GPU y trae Silero VAD integrado [3].

**Tamaños** (tabla del repositorio oficial [1]; la velocidad relativa se midió en una
A100 con inglés, por lo que es solo orientativa):

| Modelo | Parámetros | VRAM aprox. | Velocidad relativa |
|---|---|---|---|
| tiny | 39 M | ~1 GB | ~10x |
| base | 74 M | ~1 GB | ~7x |
| small | 244 M | ~2 GB | ~4x |
| medium | 769 M | ~5 GB | ~2x |
| large (v2/v3) | 1.550 M | ~10 GB | 1x |
| turbo (large-v3-turbo) | 809 M | ~6 GB | ~8x |

`turbo` es `large-v3` podado: el decodificador pasa de 32 a 4 capas y se ajustó
nuevamente [4]. No sirve para traducción, pero sí para transcribir [1].

**Calidad en español.** El artículo original de Whisper [5] publica el WER en español
(Apéndice D.2, tablas de MLS y FLEURS, lectura de la fila "Spanish"):

| Modelo | WER FLEURS español (%) | WER MLS español (%) |
|---|---|---|
| tiny | 15,9 | 19,2 |
| base | 9,9 | 12,8 |
| small | 5,6 | 7,8 |
| medium | 3,6 | 5,3 |
| large | 3,5 | 5,4 |
| large-v2 | 3,0 | 4,2 |

Para `large-v3` y `turbo` el repositorio de Whisper solo muestra un gráfico por idioma
[1][6]; **no hay cifra de español en texto** (no publicado). Como referencia de la
Open ASR Leaderboard, el WER promedio en español (alemán/francés/italiano/español/
portugués, corpus multilingües) de `Whisper large-v3` es 3,32 [7]. `turbo` no aparece
en ese artículo [7].

**Velocidad en CPU.** El README de faster-whisper [3] mide 13 minutos de audio con el
modelo `small` en un Intel Core i7-12700K (8 hilos, beam 5):

| Implementación | Precisión | Tiempo | RTF calculado | RAM |
|---|---|---|---|---|
| openai/whisper | fp32 | 6 min 58 s | 0,54 | 2335 MB |
| faster-whisper | fp32 | 2 min 37 s | 0,20 | 2257 MB |
| faster-whisper | int8 | 1 min 42 s | 0,13 | 1477 MB |

(RTF = tiempo / 780 s; el cálculo es nuestro a partir de los tiempos publicados.)
Para `tiny`, `base`, `medium` y `turbo` en CPU **no hay tiempos publicados** en esa
fuente; se medirán en el proyecto.

**Licencia.** MIT (código y pesos de Whisper [1]; faster-whisper [3]; turbo [4]).

**Instalación en Windows + Python 3.11.** `pip install faster-whisper` (versión 1.2.1,
31-oct-2025, Python ≥ 3.9). **No requiere ffmpeg**: decodifica con PyAV, que trae sus
propias librerías. Los modelos se descargan de Hugging Face en formato CTranslate2 la
primera vez. En GPU requiere cuBLAS y cuDNN 9 para CUDA 12 [3]. Con 4 GB de VRAM caben
`small`, `medium` en int8 y `turbo` en int8 solo de forma ajustada (no medido; verificar
en pruebas). Riesgo: la descarga de cuBLAS/cuDNN en Windows es el paso más frágil.

### 1.2 Vosk (Kaldi)

**Qué es.** Kit de reconocimiento basado en Kaldi (arquitectura híbrida DNN-HMM, con
modelo de lenguaje por n-gramas), diseñado para uso sin conexión, en streaming y con CPU
[8]. El modelo grande de español usa un grafo de decodificación más pesado; el pequeño
está pensado para Android y Raspberry Pi [8].

| Modelo | Tamaño | WER Common Voice test | WER MTEDx test | WER MLS |
|---|---|---|---|---|
| vosk-model-small-es-0.42 | 39 MB | 16,02 | 16,72 | 11,21 |
| vosk-model-es-0.42 | 1,4 GB | 7,50 | 10,05 | 5,84 |

(Fuente: tabla de modelos de Vosk [8].) RTF en CPU: **no publicado** por Vosk para
estos modelos. Licencia: Apache 2.0 (modelos [8] y paquete [9]).

**Instalación.** `pip install vosk` (versión 0.3.45, diciembre de 2022). Existe la
rueda `vosk-0.3.45-py3-none-win_amd64.whl` (14 MB); como la etiqueta es `py3-none`, no
depende de la versión de Python y debería funcionar en 3.11 (la página no lo confirma
explícitamente) [9]. No requiere ffmpeg ni GPU. Riesgo: el paquete no se actualiza
desde 2022 (los modelos más nuevos sí se publican) y no incluye puntuación ni
mayúsculas.

### 1.3 wav2vec2 / XLS-R (ajustes finos en español)

**Qué es.** Codificador Transformer preentrenado de forma autosupervisada sobre audio
sin transcribir y ajustado con pérdida **CTC** sobre audio con transcripción. Es el
caso de `jonatasgrosman/wav2vec2-large-xlsr-53-spanish`, ajustado desde
`facebook/wav2vec2-large-xlsr-53` con las particiones de entrenamiento y validación de
Common Voice 6.1 [10]. Número de parámetros: no publicado en la tarjeta (el modelo
base "large" tiene del orden de 300 M; dato no verificado en esta investigación).

| Medida (Common Voice 6.0 es, test) | Sin modelo de lenguaje | Con modelo de lenguaje |
|---|---|---|
| WER | 8,82 % | 6,27 % |
| CER | 2,58 % | 2,06 % |

(Autorreportado en la tarjeta del modelo; el modelo de lenguaje usado no se describe
[10].) Licencia: Apache 2.0 [10]. Velocidad en CPU: no publicada. Instalación:
`pip install transformers torch` y cargar con `Wav2Vec2ForCTC`; requiere audio a
16 kHz [10]. La salida es en minúsculas y sin puntuación, y al estar entrenado con
frases de lectura de Common Voice puede generalizar peor a habla espontánea.

### 1.4 NVIDIA Parakeet y Canary multilingües

**Parakeet-TDT-0.6B-v3.** Modelo de 0,6 B parámetros con codificador **FastConformer**
y decodificador **TDT** (Token-and-Duration Transducer), 25 idiomas europeos incluido
el español, detección automática del idioma, licencia CC-BY-4.0 [11]. Entrenamiento:
10.000 h de datos transcritos por humanos (NeMo ASR Set 3.0) y 660.000 h pseudoetiquetadas
(Granary), sin desglose por idioma [11]. WER en español con decodificación voraz, sin
modelo de lenguaje, sin puntuación ni mayúsculas [11]:

| Corpus | WER español (%) |
|---|---|
| FLEURS | 3,45 |
| MLS | 4,39 |
| CoVoST | 3,41 |

RTFx de la Open ASR Leaderboard: 3.332,74 (medido en GPU y en la pista de inglés, no
es un dato de CPU ni de español) [7][11]. Promedio en español de la leaderboard
multilingüe: 3,72 [7].

**Canary-1B-v2.** Modelo codificador-decodificador (FastConformer de 32 capas +
decodificador Transformer de 8 capas), unos 978 M parámetros, 25 idiomas, CC-BY-4.0
[12]. FLEURS promedio de los 25 idiomas: 8,40 %; el WER de español por corpus no
aparece en la tarjeta [12]. Promedio en español de la leaderboard: 3,22 [7]. RTFx
749 [12].

**Cómo ejecutarlos sin NeMo.** El paquete **onnx-asr** (v0.12.0, 15-jul-2026, MIT)
ejecuta Parakeet v2/v3, Canary v1/v2 y Whisper exportados a ONNX con solo
NumPy y ONNX Runtime: no requiere PyTorch, Transformers ni FFmpeg, funciona en
Windows en CPU con `pip install onnx-asr[cpu,hub]` y soporta Python 3.10 o superior
[13]. El repositorio `istupakov/parakeet-tdt-0.6b-v3-onnx` (CC-BY-4.0) se carga con
`onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")` [14]. Los tamaños de archivo
(fp32/int8) y la velocidad en CPU **no están publicados** en esa página [14]; se
medirán. Alternativa: NeMo directo (`nemo_toolkit[asr]`), pesado y problemático en
Windows [11].

### 1.5 Otros modelos recientes relevantes

| Modelo | Qué es | Dato verificado | Observación |
|---|---|---|---|
| Qwen3-ASR-0.6B (Alibaba) | ASR basado en el modelo base Qwen3-Omni, 30 idiomas incl. español | ~0,9 B parámetros, Apache 2.0; promedio multilingüe 7,57 (FLEURS) y 12,75 (Common Voice), sin desglose por idioma [15] | Los ejemplos usan CUDA y entorno con Python 3.12; viabilidad en CPU no documentada [15]. Un espejo de la leaderboard en español lista 5,72 para el 0,6B y 3,7 para el 1,7B [16] (fuente secundaria, a confirmar) |
| Voxtral Mini 3B (Mistral) | ASR/LLM de audio | Promedio español 3,81 en la leaderboard [7] | 3 B parámetros: demasiado grande para CPU en vivo |
| Distil-Whisper (distil-large-v3) | Whisper destilado | Citado en el README de faster-whisper (en inglés: 13,527 % WER en YT Commons en GPU) [3] | Orientado a inglés; no es candidato para español |

Se descartan para el proyecto los modelos de más de 1 B parámetros sin ruta de ejecución
en CPU documentada.

### 1.6 Resumen comparativo ASR

| Candidato | Parámetros | WER español publicado (corpus) | CPU | Licencia | Instalación Windows/Py 3.11 |
|---|---|---|---|---|---|
| Whisper tiny/base (faster-whisper) | 39 M / 74 M | 15,9 / 9,9 (FLEURS) [5] | RTF no publicado para estos | MIT | `pip install faster-whisper`, sin ffmpeg |
| Whisper small | 244 M | 5,6 (FLEURS), 7,8 (MLS) [5] | RTF ≈ 0,13 int8 en i7-12700K [3] | MIT | igual |
| Whisper medium | 769 M | 3,6 (FLEURS), 5,3 (MLS) [5] | no publicado | MIT | igual |
| Whisper large-v3 | 1.550 M | 3,32 prom. leaderboard [7] | pesado en CPU | MIT | igual; no cabe en 4 GB sin cuantizar |
| Whisper turbo | 809 M | no publicado por idioma [4] | no publicado | MIT | igual |
| Vosk small-es-0.42 | 39 MB | 16,02 CV; 11,21 MLS [8] | ligero (RTF no publicado) | Apache 2.0 | `pip install vosk`, rueda win_amd64 |
| Vosk es-0.42 | 1,4 GB | 7,50 CV; 5,84 MLS [8] | RTF no publicado | Apache 2.0 | igual |
| wav2vec2 XLSR-53 es | no publicado | 8,82 CV 6.0 (6,27 con LM) [10] | no publicado | Apache 2.0 | transformers + torch |
| Parakeet-TDT-0.6B-v3 | 0,6 B | 3,45 FLEURS; 4,39 MLS [11] | no publicado (usar onnx-asr) | CC-BY-4.0 | `pip install onnx-asr[cpu,hub]` |
| Canary-1B-v2 | ~0,98 B | 3,22 prom. leaderboard [7] | no publicado | CC-BY-4.0 | onnx-asr o NeMo |
| Qwen3-ASR-0.6B | ~0,9 B | 5,72 (espejo) [16] | no documentado | Apache 2.0 | `pip install qwen-asr`, ejemplos en CUDA |

---

## 2. Texto a voz (TTS)

### 2.1 Piper (VITS)

**Qué es.** Motor neuronal local que usa modelos **VITS** (autocodificador variacional
con flujos normalizadores y entrenamiento adversarial) exportados a ONNX; incorpora
espeak-ng para la fonemización [17]. El proyecto activo es `OHF-Voice/piper1-gpl`
(Open Home Foundation), que reporta estar buscando mantenedores [17].
Nota: la descripción de arquitectura VITS proviene de la documentación general del
proyecto original y no se pudo confirmar en las páginas consultadas.

**Voces en español** (repositorio `rhasspy/piper-voices` [18]): hay tres localizaciones,
`es_AR`, `es_ES` y `es_MX`.

- `es_MX`: `ald` (carpetas `medium` y `x_low`) y `claude` (solo `high`, 63,3 MB en total)
  [18].
- `es_ES`: `carlfm`, `davefx`, `mls_10246`, `mls_9972`, `sharvard` (los niveles de
  calidad de cada una no se pudieron listar en la consulta) [18].
- `es_AR`: existe la carpeta; sus voces no se detallaron.
- Ninguna es de Colombia; `es_MX` es el acento latinoamericano neutro más cercano.

MOS o WER de inteligibilidad publicado: **no publicado**. RTF en CPU: **no publicado**
en las fuentes consultadas; se medirá.

**Licencia.** El paquete `piper-tts` es **GPL-3.0-or-later** [19]. Es válido para un
trabajo académico, pero implica obligaciones de copyleft si se distribuye. La licencia
de cada voz depende del conjunto de datos de origen (revisar la tarjeta de cada voz).

**Instalación.** `pip install piper-tts` (v1.8.0, 4-sep-2026, Python ≥ 3.9). Hay rueda
`piper_tts-1.8.0-cp39-abi3-win_amd64.whl` (34,1 MB), válida para Python 3.11 [19]. El
repositorio indica que embebe espeak-ng, por lo que no se requiere instalación aparte
[17]. Las voces `.onnx` + `.onnx.json` se descargan de Hugging Face [18].

### 2.2 Kokoro-82M

**Qué es.** Modelo de 82 M parámetros basado en **StyleTTS 2** e **ISTFTNet**, solo
decodificador, sin difusión; la versión 1.0 admite 8 idiomas y 54 voces, entrenada con
"unos cientos de horas" [20]. Voces en español (código de idioma `e`): `ef_dora`
(femenina), `em_alex` y `em_santa` (masculinas) [21]. La tarjeta no publica calidad por
voz ni RTF en CPU (no publicado) [20][21].

**Licencia.** Apache 2.0 (pesos y paquete) [20][22].

**Instalación.** `pip install kokoro` (v0.9.4, 5-abr-2025; Python ≥ 3.10 y < 3.13, es
decir, 3.11 es válido). Usa la librería de fonemización `misaki` y **espeak-ng** como
respaldo para idiomas distintos del inglés (en Windows, mediante instalador MSI). Requiere
PyTorch en la práctica [22]. Riesgo: dependencia de espeak-ng instalada aparte.

### 2.3 Meta MMS-TTS (spa)

**Qué es.** `facebook/mms-tts-spa`: modelo **VITS** con codificador de texto Transformer,
capas de acoplamiento con flujos, decodificador tipo HiFi-GAN y predictor estocástico de
duraciones; 36,3 M parámetros [23]. Es no determinista (requiere fijar semilla) y no
tiene calidad publicada en su tarjeta [23].

**Licencia: CC-BY-NC 4.0 (solo uso no comercial)** [23]. Aceptable para el curso, no
para un producto.

**Instalación.** `pip install transformers torch scipy` (Transformers ≥ 4.33), clase
`VitsModel` [23]. Sin espeak-ng. Una sola voz sintética, sin selección de acento.

### 2.4 Coqui XTTS-v2

**Qué es.** Modelo generativo multilingüe (17 idiomas, incluido español) con clonación
de voz a partir de unos 6 segundos de audio de referencia [24]. La latencia de
streaming "menor a 200 ms" se declara para XTTS en general (no para CPU) [25].

**Licencia.** Coqui Public Model License (CPML), restrictiva para uso comercial [24].
**Instalación.** El paquete original `TTS` está abandonado; la bifurcación mantenida
es `coqui-tts` (v0.28.0, 19-oct-2026, MPL-2.0, Python ≥ 3.10 y < 3.15, rueda pura Python).
Desde la 0.27.4 **no incluye PyTorch**; hay que instalarlo aparte (con torchaudio y
torchcodec en PyTorch ≥ 2.9) [25]. Modelo grande (cientos de millones de parámetros;
cifra no verificada) y lento en CPU; con 4 GB de VRAM es ajustado. No recomendado como
voz por defecto.

### 2.5 Modelos recientes (2025-2026)

| Modelo | Qué es | Dato verificado | Observación para el proyecto |
|---|---|---|---|
| Kyutai Pocket TTS | TTS compacto de unos 100 M parámetros, 7 idiomas incl. español | MIT; ~6x tiempo real con 2 núcleos de un MacBook Air M4 y ~200 ms al primer fragmento; en una VM x86 de 4 vCPU, 2,3 a 2,5x tiempo real; `pip install pocket-tts`; Python 3.10 a 3.14; PyTorch ≥ 2.5; hay binarios sin Python para Windows; única voz española predefinida: "lola" [26] | Candidato más interesante en CPU. Corpus de entrenamiento no descrito en la página; licencias de voces aparte |
| MOSS-TTS-Nano (OpenMOSS) | ~100 M parámetros, LLM autorregresivo + tokenizador de audio, 20 idiomas incl. español | Funciona en un núcleo de CPU según el README (sin RTF); ruta ONNX; instalación documentada con conda y Python 3.12; Windows no mencionado; licencia ambigua (barra lateral Apache-2.0, README dice "aún sin licencia de redistribución") [27] | Demasiado incierto para Windows y licencia |
| Chatterbox Multilingual (Resemble AI) | 0,5 B parámetros (base Llama), 23 idiomas incl. español | MIT; `pip install chatterbox-tts`; ejemplos con `device="cuda"` [28] | Requiere GPU en la práctica; no apto para CPU |

### 2.6 Resumen comparativo TTS

| Candidato | Parámetros | Calidad en español publicada | CPU | Licencia | Instalación Windows/Py 3.11 |
|---|---|---|---|---|---|
| Piper `es_MX` (claude/ald) | pequeño (ONNX, `claude` 63,3 MB) | no publicado | no publicado (se medirá) | GPL-3.0 (paquete) | rueda abi3 win_amd64; espeak-ng incluido |
| Kokoro-82M | 82 M | no publicado | no publicado | Apache 2.0 | `pip install kokoro` + espeak-ng + torch |
| MMS-TTS spa | 36,3 M | no publicado | no publicado | CC-BY-NC 4.0 | transformers + torch |
| XTTS-v2 | no verificado | no publicado | lento | CPML | `coqui-tts` + torch |
| Pocket TTS | ~100 M | no publicado | 2,3 a 2,5x tiempo real en 4 vCPU x86 [26] | MIT | `pip install pocket-tts` |

---

## 3. Detección de actividad de voz (VAD)

### 3.1 Candidatos

| Candidato | Tipo | Tamaño / velocidad | Licencia | Instalación Windows/Py 3.11 |
|---|---|---|---|---|
| Umbral de energía | Regla: energía (RMS) del fragmento frente a un umbral | Sin modelo; coste despreciable | Propia del proyecto | Solo NumPy |
| WebRTC VAD | Modelo estadístico (mezcla de gaussianas) de Google, tramos de 10/20/30 ms, 4 niveles de agresividad (dato de la documentación del paquete original, no verificado aquí) [29] | Muy ligero | MIT (`webrtcvad-wheels`) [30] | `pip install webrtcvad-wheels` (v2.0.14.post1, oct-2026): hay rueda `cp311-win_amd64`, 20,7 kB [30]. El paquete original `webrtcvad` exige compilador en Windows |
| Silero VAD | Red neuronal; modelo JIT de unos 2 MB; < 1 ms por fragmento de 30+ ms en un hilo de CPU; 8 y 16 kHz; entrenado con datos de más de 6.000 idiomas [31] | ~2 MB | MIT [31][32] | `pip install silero-vad` (v6.3, 23-nov-2026): requiere `torch`; ruta ONNX con `silero-vad[onnx-cpu]` (onnxruntime ≥ 1.16.1) [32]. faster-whisper ya lo incorpora [3] |
| TEN VAD | Detector por fotogramas, bajo consumo; bibliotecas de 464 a 508 kB en Windows; RTF 0,0086 (TEN) frente a 0,0127 (Silero) en un Xeon Gold 6348, medido por los mantenedores [33] | ~0,5 MB | Apache 2.0 con condiciones adicionales [33] | DLL para Windows; los enlaces de Python están optimizados para Linux x64; sin paquete estable en PyPI para Windows (instalación desde GitHub) [33]. Afirma "mayor precisión" que Silero y WebRTC solo en curvas PR propias, sin cifras |

La literatura advierte que Silero v5 llega solo a 61 % de exactitud por enunciado en
ESC-50 (ruido ambiental), por lo que no elimina todo el ruido [34]. Esto justifica la
evaluación propia de la sección 6.

### 3.2 Alucinación de Whisper con silencio y cómo la reduce el VAD

Whisper puede generar texto ("Subtítulos por...", frases repetidas en bucle) cuando
recibe silencio, ruido o música sin voz. Barański et al. (ICASSP 2025) caracterizaron
estas alucinaciones con audio sin voz y construyeron una "bolsa de alucinaciones"
(BoH) para filtrarlas [35]. En su comparación de mitigaciones, un VAD eficaz como Silero
reduce de forma significativa el WER y la incidencia de alucinaciones respecto de un
VAD menos eficaz (WebRTC) o de simples ajustes de Whisper (`beam size` 1, umbral de
silencio); aun así, **ningún enfoque es una solución completa** [35]. Otros trabajos
proponen ajustar las cabezas de atención más propensas a alucinar (Calm-Whisper, más de
80 % de reducción en no-habla con menos de 0,1 % de degradación de WER en LibriSpeech)
[34]. Decisión del proyecto: usar VAD antes de Whisper y, además, descartar
transcripciones vacías o de la lista de alucinaciones conocidas.

---

## 4. Palabra de activación y supresión de ruido

**Palabra de activación (openWakeWord).** Código Apache 2.0, pero **los modelos
preentrenados solo existen en inglés** y su licencia es CC BY-NC-SA 4.0. Entrenar una
palabra propia es posible con un cuaderno de Colab, pero genera datos sintéticos con
modelos TTS en inglés. En Windows solo se instala onnxruntime (sin tflite) [36].
**Veredicto: no vale la pena.** El proyecto usará un botón "pulsar para hablar" en la
interfaz React, que es más fiable en un salón de clase con ruido y evita falsos
positivos.

**Supresión de ruido (DeepFilterNet, RNNoise).** El paquete `deepfilternet` en PyPI
tiene su última versión 0.5.6 de agosto de 2023 (licencia MIT, Python 3.8 a 3.11, sin
descripción del autor) [37]. El estudio de Barański et al. probó supresión con DCCRN y
**no ayudó contra las alucinaciones** [35]. Además, los modelos modernos de ASR ya son
robustos al ruido moderado. **Veredicto: no se incluye por defecto**; solo se medirá si
la evaluación de la sección 6 muestra una degradación fuerte a SNR bajo. No se pudo
verificar RNNoise en esta investigación.

---

## 5. Lista corta para evaluar en este proyecto

### 5.1 ASR (4 candidatos)

| # | Candidato | Justificación |
|---|---|---|
| 1 | faster-whisper `small` int8 | Mejor equilibrio: WER FLEURS 5,6 [5]; RTF ≈ 0,13 en CPU de escritorio [3]; instalación simple, sin ffmpeg |
| 2 | faster-whisper `medium` o `turbo` (int8) | Techo de calidad en el portátil con GPU (WER FLEURS 3,6 para `medium` [5]); referencia para medir cuánto se pierde con `small` |
| 3 | Parakeet-TDT-0.6B-v3 vía onnx-asr | WER FLEURS 3,45 con 0,6 B parámetros [11]; ruta ONNX sin PyTorch ni NeMo [13]; velocidad en CPU por medir |
| 4 | Vosk `small-es-0.42` | Línea base ligera de arquitectura distinta (DNN-HMM, 39 MB) [8]; muestra el costo de bajar el tamaño |

Se deja `tiny`/`base` como prueba rápida opcional y Qwen3-ASR-0.6B como candidato
condicional (solo si hay tiempo y se verifica su ruta en CPU).

### 5.2 TTS (3 candidatos)

| # | Candidato | Justificación |
|---|---|---|
| 1 | Piper `es_MX` (`claude` high, `ald` medium) | Rueda lista para Windows y cp311, sin dependencias externas, voz latinoamericana; es la opción de menor riesgo [17][19] |
| 2 | Kokoro-82M (`ef_dora`, `em_alex`) | Calidad esperada alta con 82 M parámetros y Apache 2.0 [20]; riesgo de espeak-ng y PyTorch |
| 3 | Kyutai Pocket TTS | Diseñado para CPU, MIT, con cifra publicada de tiempo real [26]; solo una voz española predefinida |

MMS-TTS (licencia no comercial) y XTTS-v2 (CPML, lento) se mantienen como referencias
opcionales para el estudio de calidad, no como candidatos de uso en vivo.

### 5.3 VAD (3 candidatos)

| # | Candidato | Justificación |
|---|---|---|
| 1 | Silero VAD (ONNX) | Mejor eficacia documentada frente a alucinaciones [35]; ya integrado en faster-whisper [3] |
| 2 | WebRTC VAD (`webrtcvad-wheels`) | Línea base clásica, ligera y con rueda para cp311 [30] |
| 3 | Umbral de energía | Línea base mínima para mostrar el aporte de los modelos |

TEN VAD queda como candidato opcional si se logra la instalación en Windows.

### 5.4 Configuración recomendada por defecto (uso en vivo en CPU)

- **ASR:** faster-whisper `small` en int8 con `language="es"` y `vad_filter=True`.
  Si la medición real en la CPU del profesor da RTF < 0,3 y el WER de la sección 6 es
  aceptable, se mantiene; si no, bajar a `base`. Si el equipo tiene GPU, subir a `medium`.
- **TTS:** Piper `es_MX-claude-high` (o `ald-medium` si la latencia es alta).
- **VAD:** Silero VAD, con ajuste previo a Whisper para evitar alucinaciones.
- **Activación:** botón de pulsar para hablar. Sin palabra de activación ni supresión de ruido.

---

## 6. Metodología de evaluación

**Alcance.** Entrenar un ASR o un TTS desde cero requiere miles de horas de audio
(Whisper usa 680.000 h [2]; Parakeet usa del orden de 10.000 h de datos transcritos
por humanos más 660.000 h pseudoetiquetadas [11]), inalcanzable en este curso. Por eso
el proyecto **compara modelos preentrenados** y solo haría ajuste fino si los errores
de dominio (nombres de productos de la cafetería, números, cantidades) lo justifican.
El clasificador de intenciones TF-IDF ya está entrenado.

**Corpus de prueba.** Grabaciones propias de los integrantes (idealmente con acentos
colombianos distintos) de unas 100 a 200 frases del dominio: consultas de inventario
("¿cuántas galletas cuca quedan?", "¿cuánto cuesta la leche entera?"), ventas y reposición. Cada frase con su transcripción de
referencia y su intención esperada. Se grabará a 16 kHz mono.

**Métricas y procedimiento**

1. **WER** (word error rate) = (S + D + I) / N, donde S son sustituciones, D omisiones,
   I inserciones y N el número de palabras de la referencia. **CER** es lo mismo a nivel
   de caracteres. Se normaliza el texto (minúsculas, sin signos de puntuación, números
   unificados) antes de comparar, con la biblioteca `jiwer`.
2. **Velocidad:** RTF = tiempo de procesamiento / duración del audio, medido en las dos
   máquinas (portátil con GPU y CPU sola) con el mismo audio, tras una pasada de
   calentamiento y promediando varias repeticiones. Además, la **latencia de extremo a
   extremo**: desde el fin de la voz hasta el primer audio de respuesta.
3. **Exactitud de intención de extremo a extremo:** audio → VAD → ASR → clasificador
   TF-IDF, comparando la intención predicha con la esperada; se contrasta con la
   exactitud del clasificador sobre el texto de referencia (el límite superior) para
   aislar el error aportado por el ASR.
4. **Inteligibilidad del TTS por ida y vuelta:** sintetizar las frases de respuesta,
   transcribirlas con un ASR fijo de buena calidad (`medium`) y calcular el WER contra
   el texto original. Un TTS inteligible da WER bajo.
5. **Prueba MOS pequeña:** 5 a 10 oyentes puntúan de 1 a 5 la naturalidad de unas
   10 frases por voz, con orden aleatorio y sin conocer qué modelo es. Se informa la
   media y el intervalo de confianza; es una prueba informal por el tamaño de la
   muestra.
6. **VAD:** etiquetas por fotograma (voz / no voz) a partir de grabaciones limpias con
   marcas manuales o automáticas revisadas. Se mezclan con ruido (ruido de cafetería,
   ventilador, música) a **SNR de 20, 10, 5 y 0 dB**. Se calculan precisión, exhaustividad
   (recall) y F1 por fotograma = 2PR/(P+R), y se observa también cuántas alucinaciones
   de Whisper aparecen sobre segmentos sin voz con y sin VAD.

**Criterio de decisión.** Se elige el modelo de menor WER cuyo RTF en CPU sea
inferior a 0,5 y cuya latencia total permita una respuesta en pocos segundos. Los
resultados se registran en una tabla única por componente.

---

## 7. Referencias

1. OpenAI. Whisper (README: tamaños, turbo, licencia). https://github.com/openai/whisper/blob/main/README.md
2. OpenAI. Whisper model card (datos de entrenamiento). https://github.com/openai/whisper/blob/main/model-card.md
3. SYSTRAN. faster-whisper (README, benchmarks y VAD) y PyPI. https://github.com/SYSTRAN/faster-whisper ; https://pypi.org/project/faster-whisper/
4. OpenAI. whisper-large-v3-turbo (Hugging Face). https://huggingface.co/openai/whisper-large-v3-turbo
5. Radford et al. "Robust Speech Recognition via Large-Scale Weak Supervision" (2022), Apéndice D.2 (tablas MLS y FLEURS). https://arxiv.org/abs/2212.04356
6. OpenAI. Anuncio de large-v3 (gráfico por idioma). https://github.com/openai/whisper/discussions/1762
7. "Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation", Tablas 3 y 4. https://arxiv.org/abs/2510.06961
8. Alpha Cephei. Modelos de Vosk. https://alphacephei.com/vosk/models
9. PyPI. vosk. https://pypi.org/project/vosk/
10. J. Grosman. wav2vec2-large-xlsr-53-spanish. https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-spanish
11. NVIDIA. parakeet-tdt-0.6b-v3. https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
12. NVIDIA. canary-1b-v2. https://huggingface.co/nvidia/canary-1b-v2
13. PyPI. onnx-asr. https://pypi.org/project/onnx-asr/
14. I. Stupakov. parakeet-tdt-0.6b-v3-onnx. https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx
15. Qwen. Qwen3-ASR-0.6B. https://huggingface.co/Qwen/Qwen3-ASR-0.6B
16. Espejo de la Open ASR Leaderboard, pista de español (fuente secundaria). https://paperswithcode.co/benchmark/open-asr-leaderboard-spanish
17. Open Home Foundation. piper1-gpl. https://github.com/OHF-Voice/piper1-gpl
18. rhasspy. piper-voices (es_AR, es_ES, es_MX). https://huggingface.co/rhasspy/piper-voices/tree/main/es
19. PyPI. piper-tts. https://pypi.org/project/piper-tts/
20. hexgrad. Kokoro-82M. https://huggingface.co/hexgrad/Kokoro-82M
21. hexgrad. Kokoro-82M, VOICES.md. https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md
22. PyPI. kokoro. https://pypi.org/project/kokoro/
23. Meta. mms-tts-spa. https://huggingface.co/facebook/mms-tts-spa
24. Coqui. XTTS-v2. https://huggingface.co/coqui/XTTS-v2
25. PyPI. coqui-tts. https://pypi.org/project/coqui-tts/
26. Kyutai. pocket-tts. https://github.com/kyutai-labs/pocket-tts
27. OpenMOSS. MOSS-TTS-Nano. https://github.com/OpenMOSS/MOSS-TTS-Nano
28. Resemble AI. Chatterbox. https://huggingface.co/ResembleAI/chatterbox
29. J. Wiseman. py-webrtcvad. https://github.com/wiseman/py-webrtcvad
30. PyPI. webrtcvad-wheels. https://pypi.org/project/webrtcvad-wheels/
31. Silero. silero-vad. https://github.com/snakers4/silero-vad
32. PyPI. silero-vad. https://pypi.org/project/silero-vad/
33. TEN Framework. ten-vad. https://github.com/TEN-framework/ten-vad
34. Calm-Whisper: Reduce Whisper Hallucination On Non-Speech By Calming Crazy Heads Down. https://arxiv.org/abs/2505.12969
35. Barański et al. "Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio" (ICASSP 2025), sección 5 y Tabla VII. https://arxiv.org/abs/2501.11378
36. D. Scripka. openWakeWord. https://github.com/dscripka/openWakeWord
37. PyPI. deepfilternet. https://pypi.org/project/deepfilternet/

## 8. Vacíos conocidos

- Cifras de español de Whisper `large-v3` y `turbo` por corpus, RTF en CPU de `tiny`,
  `base`, `medium`, `turbo`, Parakeet, Kokoro y Piper: no publicadas; se medirán.
- Calidad (MOS) publicada de Piper, Kokoro, MMS-TTS y Pocket TTS en español: no
  publicada.
- Tamaños de archivo de los modelos ONNX de Parakeet, parámetros exactos de wav2vec2
  XLSR-53 y de XTTS-v2, y niveles de calidad de las voces `es_ES` y `es_AR` de Piper:
  no verificados.
- Cifras de WER de Qwen3-ASR por idioma provienen de un espejo (fuente secundaria).
