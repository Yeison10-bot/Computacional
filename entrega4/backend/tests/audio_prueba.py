"""Utilidades de las pruebas de voz: audio sintético y codificación en los formatos del navegador."""

import io

import av
import numpy as np


def tono(duracion_s=1.0, frecuencia=440.0, tasa=16000, amplitud=0.5):
    t = np.arange(int(duracion_s * tasa)) / tasa
    return (amplitud * np.sin(2 * np.pi * frecuencia * t)).astype(np.float32)


def codificar(muestras, formato, codec, tasa=48000, canales=1):
    """Codifica un arreglo float32 (canales, n) o (n,) con PyAV; devuelve los bytes del contenedor."""
    muestras = np.asarray(muestras, dtype=np.float32)
    if muestras.ndim == 1:
        muestras = np.tile(muestras, (canales, 1))
    entrada = (muestras * 32767).astype(np.int16)
    salida = io.BytesIO()
    with av.open(salida, "w", format=formato) as contenedor:
        flujo = contenedor.add_stream(codec, rate=tasa)
        flujo.layout = "mono" if canales == 1 else "stereo"
        tamano = 1024
        for inicio in range(0, entrada.shape[1], tamano):
            trozo = np.ascontiguousarray(entrada[:, inicio:inicio + tamano].T.reshape(1, -1))
            cuadro = av.AudioFrame.from_ndarray(trozo, format="s16", layout=flujo.layout.name)
            cuadro.sample_rate = tasa
            for paquete in flujo.encode(cuadro):
                contenedor.mux(paquete)
        for paquete in flujo.encode(None):
            contenedor.mux(paquete)
    return salida.getvalue()
