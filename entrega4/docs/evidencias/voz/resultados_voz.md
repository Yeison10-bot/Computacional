# Resultados de la evaluación de modelos de voz

Generado por `python -m backend.app.voz.evaluacion informe` a partir de los JSON de esta carpeta. Metodología: docs/05_investigacion_modelos_voz.md, sección 6.

## Equipo de medición

Resultados: stt_grabaciones
- Procesador: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel (16 núcleos)
- Sistema: Windows-10-10.0.26200-SP0
- Python: 3.11.0
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- Paquetes: faster-whisper 1.2.1, ctranslate2 4.9.1, onnxruntime 1.32.0, onnx-asr 0.12.0, vosk 0.3.45, piper-tts 1.8.0, kokoro-onnx 0.6.1, jiwer 4.0.0, numpy 2.4.6

Resultados: stt_sintetico, vad, tts
- Procesador: AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD (24 núcleos)
- Sistema: Windows-2022Server-10.0.20348-SP0
- Python: 3.12.7
- GPU: ninguna
- Paquetes: faster-whisper 1.2.1, ctranslate2 4.9.1, onnxruntime 1.32.0, onnx-asr 0.12.0, vosk 0.3.45, piper-tts 1.8.0, jiwer 4.0.0, numpy 2.4.6

Los tiempos (RTF, latencia) solo se pueden comparar entre ejecuciones del mismo equipo.

## 1. Reconocimiento de voz (ASR)

WER y CER sobre texto normalizado (números en palabras). RTF = tiempo del reconocedor / duración del audio que recibe (sin el VAD). "Intención (texto ref.)" es el límite superior: lo que acierta el clasificador con el texto perfecto.

### 1.1 Grabaciones reales

100 clips; VAD previo: silero-vad.

| Configuración | Estado | Dispositivo | WER | CER | RTF | Latencia media (s) | Latencia p90 (s) | Intención (ASR) | Intención (texto ref.) | Producto | Palabras del dominio | Tamaño (MB) | Carga (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whisper:tiny | ok | cpu | 0.693 | 0.421 | 0.31 | 0.65 | 1.31 | 0.50 | 0.91 | 0.47 | 0.37 | 75 | 0.2 |
| whisper:base | ok | cpu | 0.587 | 0.325 | 0.53 | 1.12 | 2.57 | 0.52 | 0.91 | 0.42 | 0.42 | 141 | 0.4 |
| whisper:small | ok | cpu | 0.396 | 0.246 | 0.90 | 1.89 | 1.99 | 0.66 | 0.91 | 0.68 | 0.63 | 464 | 0.9 |
| whisper:small:sin_prompt | ok | cpu | 0.431 | 0.264 | 1.31 | 2.77 | 4.08 | 0.63 | 0.91 | 0.37 | 0.50 | 464 | 0.9 |
| parakeet | ok | cpu | 0.337 | 0.242 | 0.24 | 0.50 | 0.61 | 0.76 | 0.91 | 0.42 | 0.62 | 639 | 1.8 |
| vosk | ok | cpu | 0.469 | 0.309 | 0.18 | 0.39 | 0.52 | 0.62 | 0.91 | 0.42 | 0.44 | 57 | 0.4 |

### 1.2 Conjunto sintético (SINTÉTICO)

50 clips; VAD previo: silero-vad.

**SINTÉTICO**: las frases las dicen voces de Piper (que la aplicación no usa) mezcladas con ruido artificial. Sirve para medir robustez y validar los scripts, pero no es voz humana: sus cifras NO sustituyen a las de las grabaciones reales.

| Configuración | Estado | Dispositivo | WER | CER | RTF | Latencia media (s) | Latencia p90 (s) | Intención (ASR) | Intención (texto ref.) | Producto | Palabras del dominio | Tamaño (MB) | Carga (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whisper:small | ok | cpu | 0.207 | 0.097 | 0.92 | 2.33 | 2.94 | 0.78 | 0.90 | 0.80 | 0.77 | 464 | 0.9 |
| parakeet | ok | cpu | 0.200 | 0.106 | 0.08 | 0.20 | 0.25 | 0.84 | 0.90 | 0.72 | 0.66 | 639 | 1.7 |

WER por condición de ruido:

| Configuración | limpio | snr20 | snr10 | snr5 | snr0 |
|---|---|---|---|---|---|
| whisper:small | 0.111 | 0.056 | 0.074 | 0.278 | 0.518 |
| parakeet | 0.074 | 0.093 | 0.130 | 0.167 | 0.537 |

### 1.3 Decisión

Regla (docs/05, sección 6): se elige el reconocedor de menor WER con RTF en CPU menor que 0,5. Las configuraciones medidas en GPU no cuentan.

**Elegido: `parakeet`** (WER 0.337, RTF 0.24 en CPU).

Palabras del dominio: exhaustividad 0.62 < 0.90. Candidatas a ajuste fino (o a más vocabulario en el prompt):

| Palabra | Exhaustividad | Encontradas | Apariciones |
|---|---|---|---|
| ducales | 0.00 | 0 | 3 |
| leche | 0.40 | 2 | 5 |
| crakena | 0.00 | 0 | 2 |
| cuca | 0.00 | 0 | 2 |
| cucas | 0.00 | 0 | 2 |
| galletas | 0.67 | 4 | 6 |
| avena | 0.50 | 1 | 2 |
| cuesta | 0.50 | 1 | 2 |
| cuquitas | 0.00 | 0 | 1 |
| stock | 0.00 | 0 | 1 |
| vendimos | 0.00 | 0 | 1 |
| vendio | 0.67 | 2 | 3 |

## 2. Detección de actividad de voz (VAD)

Clips: sintético 500, grabaciones 0, ruido 13 (sin voz). Reconocedor de los experimentos de alucinación y WER: `whisper:small`.

| Detector | Estado | RTF | F1 global (sintético) | Falsa alarma en ruido | Detección en grabaciones |
|---|---|---|---|---|---|
| silero-vad | ok | 0.0010 | 0.905 | 0.00 | - |
| webrtc-2 | ok | 0.0001 | 0.728 | 0.85 | - |
| webrtc-3 | ok | 0.0001 | 0.753 | 0.23 | - |
| energia | ok | 0.0000 | 0.633 | 0.31 | - |

F1 por cuadros de 10 ms según la SNR (SINTÉTICO, voz exacta conocida):

**SINTÉTICO**: las frases las dicen voces de Piper (que la aplicación no usa) mezcladas con ruido artificial. Sirve para medir robustez y validar los scripts, pero no es voz humana: sus cifras NO sustituyen a las de las grabaciones reales.

| Detector | limpio | snr20 | snr10 | snr5 | snr0 |
|---|---|---|---|---|---|
| silero-vad | 0.974 | 0.908 | 0.874 | 0.902 | 0.874 |
| webrtc-2 | 0.837 | 0.691 | 0.695 | 0.721 | 0.718 |
| webrtc-3 | 0.896 | 0.739 | 0.721 | 0.733 | 0.692 |
| energia | 0.948 | 0.870 | 0.478 | 0.322 | 0.193 |

Alucinaciones de `whisper:small` sobre clips sin voz (ruido y silencio):

| Detrás de | Clips con texto | Clips | Tasa | Llamadas al reconocedor |
|---|---|---|---|---|
| sin_vad | 13 | 13 | 1.00 | 13 |
| silero-vad | 0 | 13 | 0.00 | 0 |
| webrtc-2 | 11 | 13 | 0.85 | 11 |
| webrtc-3 | 3 | 13 | 0.23 | 3 |
| energia | 4 | 13 | 0.31 | 4 |

Ejemplos de texto inventado sin VAD: "¡Suscríbete!" (ruido_silencio); "¡Suscríbete!" (ruido_blanco_-50dBFS); "¡Suscríbete!" (ruido_blanco_-40dBFS); "¡Suscríbete!" (ruido_blanco_-30dBFS); "¡Suscríbete!" (ruido_blanco_-20dBFS)

WER de `whisper:small` con y sin el recorte del VAD (silero-vad), conjunto sintetico (SINTÉTICO):

| Entrada | WER | CER | Clips sin voz detectada |
|---|---|---|---|
| Clip entero (sin VAD) | 0.184 | 0.091 | - |
| Recortado por el VAD | 0.195 | 0.096 | 0 |

El WER con recorte es mayor que con el clip entero (diferencia 0.011): revise si el VAD corta palabras. Con pocos clips la diferencia puede ser ruido del propio Whisper, que a veces muestrea al azar al reintentar una frase dudosa; repita con el conjunto completo.

## 3. Síntesis de voz (TTS)

29 respuestas reales del asistente. Inteligibilidad = WER/CER de `whisper:medium:sin_prompt` sobre el audio sintetizado contra el texto con los números en palabras (un WER bajo no mide naturalidad).

| Voz | Estado | WER | CER | RTF | Latencia media (s) | Latencia p90 (s) | Tamaño (MB) | Frecuencia (Hz) | Carga (s) |
|---|---|---|---|---|---|---|---|---|---|
| piper:es_MX-claude-high | ok | 0.068 | 0.024 | 0.05 | 0.29 | 0.49 | 60 | 22050 | 1.1 |
| piper:es_MX-ald-medium | ok | 0.107 | 0.043 | 0.02 | 0.12 | 0.20 | 60 | 22050 | 0.4 |
| piper:es_ES-davefx-medium | ok | 0.073 | 0.022 | 0.03 | 0.12 | 0.21 | 60 | 22050 | 0.5 |
| piper:es_AR-daniela-high | ok | 0.164 | 0.058 | 0.09 | 0.39 | 0.59 | 109 | 22050 | 1.2 |
| kokoro:ef_dora | ok | 0.057 | 0.038 | 0.33 | 1.53 | 2.26 | 115 | 24000 | 0.7 |
| kokoro:em_alex | ok | 0.050 | 0.025 | 0.21 | 0.99 | 1.77 | 115 | 24000 | 0.7 |

## Gráficas

![asr wer vs rtf](asr_wer_vs_rtf.png)
![asr wer por snr](asr_wer_por_snr.png)
![vad f1 por snr](vad_f1_por_snr.png)
![tts inteligibilidad vs rtf](tts_inteligibilidad_vs_rtf.png)
