"""Detección de actividad de voz (VAD) con Silero VAD.

Se usa para dos cosas: recortar el silencio al inicio y al final y, sobre todo, saber si hay voz. Whisper
inventa texto cuando recibe silencio o ruido, así que si no hay voz no se llama al reconocedor.

Silero VAD v6 viaja dentro del paquete faster-whisper como modelo ONNX (se ejecuta con onnxruntime), por lo
que no necesita descargas ni torchaudio; es el mismo modelo del paquete `silero-vad`.
"""

import threading
from dataclasses import dataclass

import numpy as np

from .audio import FRECUENCIA, duracion_s

RELLENO_S = 0.25  # margen que se conserva alrededor de la voz para no cortar consonantes iniciales/finales


@dataclass
class ResultadoVAD:
    hay_voz: bool
    audio: np.ndarray            # audio recortado (vacío si no hay voz)
    segmentos: list              # [(inicio, fin)] en muestras, sobre el audio original
    duracion_voz_s: float        # suma de los segmentos con voz
    duracion_audio_s: float      # duración del audio original


def recortar(muestras: np.ndarray, segmentos, relleno_muestras: int) -> np.ndarray:
    """Desde el inicio del primer segmento hasta el fin del último, con relleno; los huecos internos se conservan."""
    if not segmentos:
        return muestras[:0]
    inicio = max(0, segmentos[0][0] - relleno_muestras)
    fin = min(len(muestras), segmentos[-1][1] + relleno_muestras)
    return muestras[inicio:fin]


def analizar(muestras: np.ndarray, detector, relleno_s: float = RELLENO_S) -> ResultadoVAD:
    segmentos = [(int(i), int(f)) for i, f in detector.detectar(muestras)]
    voz = sum(f - i for i, f in segmentos) / FRECUENCIA
    return ResultadoVAD(
        hay_voz=bool(segmentos),
        audio=recortar(muestras, segmentos, int(relleno_s * FRECUENCIA)),
        segmentos=segmentos,
        duracion_voz_s=voz,
        duracion_audio_s=duracion_s(muestras),
    )


class DetectorSilero:
    nombre = "silero-vad"

    def __init__(self, umbral: float = 0.5, voz_minima_ms: int = 250, silencio_minimo_ms: int = 500):
        self._opciones = dict(threshold=umbral, min_speech_duration_ms=voz_minima_ms,
                              min_silence_duration_ms=silencio_minimo_ms, speech_pad_ms=0)
        self._cargado = False
        self._cerrojo = threading.Lock()

    @property
    def cargado(self) -> bool:
        return self._cargado

    def detectar(self, muestras: np.ndarray):
        """Segmentos con voz como lista de (inicio, fin) en muestras."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        with self._cerrojo:  # el modelo ONNX tiene estado interno: una detección a la vez
            tramos = get_speech_timestamps(np.asarray(muestras, dtype=np.float32), VadOptions(**self._opciones))
            self._cargado = True
        return [(t["start"], t["end"]) for t in tramos]
