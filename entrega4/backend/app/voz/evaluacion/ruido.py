"""Generadores de ruido y mezcla con la voz a una relación señal/ruido (SNR) dada.

Todo es determinista: el azar viene de un `np.random.Generator` con semilla que pasa quien llama.
"""

import numpy as np

from ..audio import FRECUENCIA

TIPOS = ("blanco", "rosa", "marron", "babble")
NIVEL_BASE_DBFS = -20.0   # nivel RMS con el que salen los generadores; la mezcla lo reescala según la SNR
BABBLE_MINIMO = 6         # voces superpuestas para que el murmullo no se pueda entender


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0


def con_nivel_dbfs(x: np.ndarray, nivel_dbfs: float) -> np.ndarray:
    """Reescala la señal para que su RMS sea `nivel_dbfs` (0 dBFS = amplitud 1)."""
    actual = _rms(x)
    if actual == 0.0:
        return np.asarray(x, dtype=np.float32).copy()
    return (np.asarray(x, dtype=np.float64) * (10 ** (nivel_dbfs / 20) / actual)).astype(np.float32)


def silencio(n: int) -> np.ndarray:
    return np.zeros(n, dtype=np.float32)


def blanco(n: int, rng) -> np.ndarray:
    return con_nivel_dbfs(rng.standard_normal(n), NIVEL_BASE_DBFS)


def _con_pendiente(n: int, rng, exponente: float) -> np.ndarray:
    """Ruido con densidad de potencia proporcional a 1/f^exponente (1 = rosa, 2 = marrón)."""
    espectro = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FRECUENCIA)
    f[0] = f[1]                     # evita dividir por cero; la componente continua se anula abajo
    espectro = espectro * f ** (-exponente / 2)
    espectro[0] = 0.0
    return con_nivel_dbfs(np.fft.irfft(espectro, n), NIVEL_BASE_DBFS)


def rosa(n: int, rng) -> np.ndarray:
    return _con_pendiente(n, rng, 1.0)


def marron(n: int, rng) -> np.ndarray:
    return _con_pendiente(n, rng, 2.0)


def _ajustar_largo(x: np.ndarray, n: int, rng) -> np.ndarray:
    """Repite el audio (con un desfase al azar) hasta tener n muestras."""
    return np.resize(np.roll(x, int(rng.integers(len(x)))), n)


def babble(n: int, rng, enunciados, cantidad: int = BABBLE_MINIMO) -> np.ndarray:
    """Murmullo de varias personas: suma de `cantidad` enunciados distintos, cada uno a un nivel similar."""
    if len(enunciados) < cantidad:
        raise ValueError(f"El murmullo necesita al menos {cantidad} enunciados distintos (hay {len(enunciados)}).")
    elegidos = rng.choice(len(enunciados), size=cantidad, replace=False)
    suma = np.zeros(n, dtype=np.float64)
    for i in elegidos:
        suma += _ajustar_largo(con_nivel_dbfs(enunciados[i], NIVEL_BASE_DBFS), n, rng)
    return con_nivel_dbfs(suma, NIVEL_BASE_DBFS)


def generar(tipo: str, n: int, rng, enunciados=None) -> np.ndarray:
    if tipo == "blanco":
        return blanco(n, rng)
    if tipo == "rosa":
        return rosa(n, rng)
    if tipo == "marron":
        return marron(n, rng)
    if tipo == "babble":
        return babble(n, rng, enunciados or [])
    raise ValueError(f"Tipo de ruido desconocido: {tipo!r}. Disponibles: {list(TIPOS)}")


def _mascara_activa(voz: np.ndarray, segmentos) -> np.ndarray:
    """Muestras con voz: las de los segmentos (en segundos) o, sin ellos, las de tramos de 20 ms con energía."""
    if segmentos is not None:
        mascara = np.zeros(len(voz), dtype=bool)
        for ini, fin in segmentos:
            mascara[int(round(ini * FRECUENCIA)):int(round(fin * FRECUENCIA))] = True
        return mascara
    paso = int(0.02 * FRECUENCIA)
    n_tramos = len(voz) // paso
    if n_tramos == 0:
        return np.ones(len(voz), dtype=bool)
    rms = np.sqrt(np.mean(voz[:n_tramos * paso].reshape(n_tramos, paso).astype(np.float64) ** 2, axis=1))
    activos = np.repeat(rms > 0.1 * rms.max(), paso)
    return np.concatenate([activos, np.zeros(len(voz) - len(activos), dtype=bool)])


def mezclar(voz: np.ndarray, ruido: np.ndarray, snr_db: float, segmentos=None) -> np.ndarray:
    """Suma `ruido` a `voz` de modo que potencia(voz activa) / potencia(ruido) = SNR.

    La potencia de la voz se mide solo donde hay voz (segmentos en segundos, o los tramos con energía):
    medirla sobre todo el clip, con sus silencios, haría que la SNR dependiera de cuánto silencio hay.
    Si la suma satura, toda la mezcla se baja por igual (la SNR no cambia).
    """
    voz = np.asarray(voz, dtype=np.float32)
    activa = voz[_mascara_activa(voz, segmentos)]
    ruido = np.resize(np.asarray(ruido, dtype=np.float64), len(voz))
    p_voz, p_ruido = float(np.mean(activa.astype(np.float64) ** 2)) if len(activa) else 0.0, float(np.mean(ruido ** 2))
    if p_voz == 0.0 or p_ruido == 0.0:
        return voz.copy()
    escala = np.sqrt(p_voz / (p_ruido * 10 ** (snr_db / 10)))
    mezcla = voz.astype(np.float64) + ruido * escala
    pico = np.max(np.abs(mezcla))
    if pico > 0.99:
        mezcla *= 0.99 / pico
    return mezcla.astype(np.float32)
