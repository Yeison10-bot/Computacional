"""Detectores de actividad de voz que se comparan, todos con la misma interfaz.

    detectar(muestras) -> [(inicio_s, fin_s)]      muestras: float32 mono a 16 kHz

- silero-vad: el detector de la aplicación (se envuelve para devolver segundos).
- webrtc-2 / webrtc-3: WebRTC VAD clásico, con cuadros de 30 ms y suavizado de cola ("hangover").
- energia: línea base mínima, energía por cuadro frente a un suelo de ruido estimado.

Los dos últimos comparten el mismo suavizado (segmentos_desde_cuadros) para que la diferencia entre ellos sea
la decisión por cuadro y no el postproceso.
"""

import numpy as np

from .. import errores, stt, vad
from ..audio import FRECUENCIA

MODOS_WEBRTC = (0, 1, 2, 3)
CUADRO_WEBRTC_MS = 30       # WebRTC solo acepta cuadros de 10, 20 o 30 ms


def segmentos_desde_cuadros(activos, paso_s: float, voz_minima_s: float, hangover_s: float) -> list:
    """De una máscara de cuadros activos a segmentos (inicio_s, fin_s).

    Un tramo activo más corto que `voz_minima_s` se descarta (chasquidos); a cada tramo se le añade una cola de
    `hangover_s` (la voz no se corta en una pausa breve) y los tramos que se tocan quedan unidos.
    """
    activos = np.asarray(activos, dtype=bool)
    n = len(activos)
    if not n or not activos.any():
        return []
    bordes = np.flatnonzero(np.diff(np.concatenate([[False], activos, [False]]).astype(np.int8)))
    tramos = []
    for ini, fin in zip(bordes[::2], bordes[1::2]):
        if (fin - ini) * paso_s + 1e-9 >= voz_minima_s:
            tramos.append([int(ini), min(n, int(fin) + int(round(hangover_s / paso_s)))])
    unidos = []
    for ini, fin in tramos:
        if unidos and ini <= unidos[-1][1]:
            unidos[-1][1] = max(unidos[-1][1], fin)
        else:
            unidos.append([ini, fin])
    return [(ini * paso_s, fin * paso_s) for ini, fin in unidos]


def recortar_segmentos(muestras: np.ndarray, segmentos_s, relleno_s: float = vad.RELLENO_S) -> np.ndarray:
    """El recorte que hace la aplicación (del primer al último segmento, con relleno), con segmentos en segundos."""
    en_muestras = [(int(ini * FRECUENCIA), int(fin * FRECUENCIA)) for ini, fin in segmentos_s]
    return vad.recortar(muestras, en_muestras, int(relleno_s * FRECUENCIA))


# ---------------------------------------------------------------- energía

class DetectorEnergia:
    """Cuadros de 20 ms cuya energía supera en `margen_db` al suelo de ruido (percentil 10 del propio clip).

    Es la línea base: no distingue voz de otros sonidos fuertes y falla si todo el clip es voz (no hay suelo).
    """

    nombre = "energia"

    def __init__(self, paso_ms: int = 20, margen_db: float = 12.0, suelo_dbfs: float = -60.0,
                 voz_minima_ms: int = 150, hangover_ms: int = 150):
        self.paso_ms, self.margen_db, self.suelo_dbfs = paso_ms, margen_db, suelo_dbfs
        self.voz_minima_ms, self.hangover_ms = voz_minima_ms, hangover_ms
        self.parametros = {"paso_ms": paso_ms, "margen_db": margen_db, "suelo_dbfs": suelo_dbfs,
                           "voz_minima_ms": voz_minima_ms, "hangover_ms": hangover_ms}

    def detectar(self, muestras) -> list:
        x = np.asarray(muestras, dtype=np.float64)
        paso = int(FRECUENCIA * self.paso_ms / 1000)
        n = len(x) // paso
        if n == 0:
            return []
        rms = np.sqrt(np.mean(x[:n * paso].reshape(n, paso) ** 2, axis=1))
        db = 20 * np.log10(rms + 1e-10)
        umbral = max(float(np.percentile(db, 10)) + self.margen_db, self.suelo_dbfs)
        return segmentos_desde_cuadros(db > umbral, self.paso_ms / 1000, self.voz_minima_ms / 1000,
                                       self.hangover_ms / 1000)


# ---------------------------------------------------------------- WebRTC

def _fabrica_webrtc(modo: int):
    try:
        import webrtcvad
    except ImportError as e:
        raise errores.BibliotecaNoInstalada(
            f"Falta la biblioteca 'webrtcvad-wheels'. {stt.PISTA_INSTALACION}") from e
    return webrtcvad.Vad(modo)


class DetectorWebRTC:
    """WebRTC VAD (modo 0 = permisivo ... 3 = el más estricto) con cuadros de 30 ms y suavizado de cola."""

    def __init__(self, modo: int = 3, fabrica=None, voz_minima_ms: int = 90, hangover_ms: int = 180):
        if modo not in MODOS_WEBRTC:
            raise ValueError(f"Modo de WebRTC no válido: {modo!r}. Disponibles: {list(MODOS_WEBRTC)}")
        self.modo, self.voz_minima_ms, self.hangover_ms = modo, voz_minima_ms, hangover_ms
        self.nombre = f"webrtc-{modo}"
        self.parametros = {"modo": modo, "cuadro_ms": CUADRO_WEBRTC_MS, "voz_minima_ms": voz_minima_ms,
                           "hangover_ms": hangover_ms}
        self._vad = (fabrica or _fabrica_webrtc)(modo)

    def detectar(self, muestras) -> list:
        x = np.clip(np.asarray(muestras, dtype=np.float32), -1.0, 1.0)
        enteros = (x * 32767).astype("<i2")
        cuadro = FRECUENCIA * CUADRO_WEBRTC_MS // 1000
        n = len(enteros) // cuadro
        activos = np.array([self._vad.is_speech(enteros[i * cuadro:(i + 1) * cuadro].tobytes(), FRECUENCIA)
                            for i in range(n)], dtype=bool)
        return segmentos_desde_cuadros(activos, CUADRO_WEBRTC_MS / 1000, self.voz_minima_ms / 1000,
                                       self.hangover_ms / 1000)


# ---------------------------------------------------------------- Silero

class DetectorSileroSegundos:
    """Envuelve el detector de la aplicación (que devuelve muestras) para que devuelva segundos."""

    def __init__(self, interno=None):
        self._interno = interno or vad.DetectorSilero()
        self.nombre = getattr(self._interno, "nombre", "silero-vad")
        self.parametros = dict(getattr(self._interno, "_opciones", {}))

    def detectar(self, muestras) -> list:
        return [(ini / FRECUENCIA, fin / FRECUENCIA) for ini, fin in self._interno.detectar(muestras)]


# ---------------------------------------------------------------- registro

FABRICAS = {
    "silero-vad": DetectorSileroSegundos,
    "webrtc-2": lambda: DetectorWebRTC(2),
    "webrtc-3": lambda: DetectorWebRTC(3),
    "energia": DetectorEnergia,
}
