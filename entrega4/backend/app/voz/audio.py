"""Audio: decodificar lo que sube el navegador a 16 kHz mono float32 y escribir WAV de 16 bits.

PyAV (dependencia de faster-whisper) lee webm/opus de MediaRecorder, ogg y wav con las mismas llamadas.
"""

import io
import wave

import av
import numpy as np

FRECUENCIA = 16000


class AudioInvalido(ValueError):
    """Los bytes no son un audio que se pueda decodificar."""


class AudioDemasiadoLargo(AudioInvalido):
    """El audio dura más del máximo permitido."""


def decodificar(datos: bytes, maximo_s: float | None = None) -> np.ndarray:
    """Devuelve un arreglo float32 de una dimensión, en [-1, 1], a 16 kHz mono.

    Con maximo_s se detiene apenas el audio lo supera (AudioDemasiadoLargo), sin decodificarlo entero.
    """
    if not datos:
        raise AudioInvalido("El archivo de audio está vacío.")
    trozos, total = [], 0
    try:
        with av.open(io.BytesIO(datos), mode="r") as contenedor:
            if not contenedor.streams.audio:
                raise AudioInvalido("El archivo no contiene audio.")
            remuestreador = av.AudioResampler(format="s16", layout="mono", rate=FRECUENCIA)
            for cuadro in contenedor.decode(audio=0):
                for convertido in remuestreador.resample(cuadro):
                    trozos.append(convertido.to_ndarray().reshape(-1))
                    total += trozos[-1].size
                if maximo_s is not None and total > maximo_s * FRECUENCIA:
                    raise AudioDemasiadoLargo(f"El audio dura más de {maximo_s:g} s.")
            for convertido in remuestreador.resample(None):  # vacía lo que quedó en el remuestreador
                trozos.append(convertido.to_ndarray().reshape(-1))
    except AudioInvalido:  # incluye AudioDemasiadoLargo
        raise
    except (av.error.FFmpegError, ValueError, OSError, EOFError) as e:
        raise AudioInvalido(f"No se pudo decodificar el audio: {e}") from e
    if not trozos:
        raise AudioInvalido("El audio no tiene muestras.")
    return np.concatenate(trozos).astype(np.float32) / 32768.0


def a_wav(muestras: np.ndarray, frecuencia: int = FRECUENCIA) -> bytes:
    """WAV PCM de 16 bits, mono, a partir de muestras float32 en [-1, 1] (los valores fuera de rango se recortan)."""
    enteros = (np.clip(np.asarray(muestras, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    salida = io.BytesIO()
    with wave.open(salida, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(frecuencia)
        w.writeframes(enteros.tobytes())
    return salida.getvalue()


def duracion_s(muestras: np.ndarray, frecuencia: int = FRECUENCIA) -> float:
    return len(muestras) / frecuencia
