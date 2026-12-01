"""Prueba de humo con los modelos reales (CPU): Piper sintetiza, el VAD recorta y el reconocedor configurado
en la aplicación (Parakeet por defecto, o el que diga VOZ_STT_MOTOR) transcribe.

Se omite si los modelos no están descargados (python -m backend.app.voz.descargar_modelos). Para ver los
tiempos:  pytest backend/tests/test_voz_real.py -s

Piper sintetiza con ruido aleatorio, así que el audio cambia en cada corrida. Con 8 síntesis de cada frase,
Parakeet transcribió las 24 sin errores; Whisper small quedó justo en el límite con «Dime cuánto se vendió
hoy» (similitud mínima de 0,80, y a veces 0,73).
"""

import difflib
import re
import time
import unicodedata

import numpy as np
import pytest

from backend.app.voz import audio, config, stt, tts, vad

CARPETA = config.carpeta_modelos()
VOZ = config.tts_voz()
RECONOCEDOR = stt.crear_stt(config.stt_motor(), config.stt_modelo(), dispositivo="cpu", carpeta=CARPETA,
                            descarga_automatica=False)   # crearlo no carga el modelo


def _reconocedor_descargado():
    if isinstance(RECONOCEDOR, stt.Parakeet):
        return RECONOCEDOR.descargado()
    return (RECONOCEDOR.ruta_modelo / "model.bin").exists()   # Whisper


pytestmark = pytest.mark.skipif(
    not (_reconocedor_descargado() and (CARPETA / "piper" / f"{VOZ}.onnx").exists()),
    reason="faltan los modelos de voz (ver descargar_modelos.py)")

FRASES = ["Cuántas botellas de agua quedan en la vitrina", "Dime cuánto se vendió hoy",
          "Cuál fue el último movimiento de la gaseosa"]


def normalizar(texto):
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ]", "", texto).split()


@pytest.fixture(scope="module")
def motores():
    sintetizador = tts.Piper(VOZ, carpeta=CARPETA, descarga_automatica=False)
    return RECONOCEDOR, sintetizador, vad.DetectorSilero()


def test_ida_y_vuelta_texto_voz_texto(motores):
    reconocedor, sintetizador, detector = motores
    for frase in FRASES:
        t0 = time.perf_counter()
        wav = sintetizador.sintetizar(frase)
        t_tts = time.perf_counter() - t0

        muestras = audio.decodificar(wav)  # el WAV de Piper (22 kHz) se lleva a 16 kHz mono
        relleno = np.zeros(16000, dtype=np.float32)  # un segundo de silencio a cada lado, como una grabación real
        muestras = np.concatenate([relleno, muestras, relleno])

        t0 = time.perf_counter()
        resultado = vad.analizar(muestras, detector)
        t_vad = time.perf_counter() - t0
        assert resultado.hay_voz and resultado.duracion_audio_s - len(resultado.audio) / 16000 > 1.0  # recortó silencio

        t0 = time.perf_counter()
        texto = reconocedor.transcribir(resultado.audio)
        t_stt = time.perf_counter() - t0

        similitud = difflib.SequenceMatcher(None, normalizar(frase), normalizar(texto)).ratio()
        print(f"\n  '{frase}' -> '{texto}'  similitud={similitud:.2f}  "
              f"[TTS {t_tts:.2f}s, VAD {t_vad:.2f}s, STT {t_stt:.2f}s, audio {resultado.duracion_voz_s:.1f}s de voz]")
        assert similitud >= 0.8


def test_silencio_no_llega_al_reconocedor(motores):
    _, _, detector = motores
    assert vad.analizar(np.zeros(16000 * 3, dtype=np.float32), detector).hay_voz is False
