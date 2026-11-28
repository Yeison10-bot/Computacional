"""Decodificación de audio: lo que sube el navegador (webm/opus, ogg) y WAV, a 16 kHz mono float32."""

import io
import wave

import numpy as np
import pytest

from backend.app.voz import audio
from backend.tests.audio_prueba import codificar, tono


def test_wav_de_ida_y_vuelta():
    original = tono(1.0)
    datos = audio.a_wav(original)
    with wave.open(io.BytesIO(datos)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    leido = audio.decodificar(datos)
    assert leido.dtype == np.float32 and leido.ndim == 1
    assert len(leido) == len(original)
    assert np.max(np.abs(leido - original)) < 1e-3  # solo error de cuantización a 16 bits


def test_a_wav_recorta_valores_fuera_de_rango():
    leido = audio.decodificar(audio.a_wav(np.array([2.0, -2.0, 0.0], dtype=np.float32)))
    assert leido[0] == pytest.approx(1.0, abs=1e-3) and leido[1] == pytest.approx(-1.0, abs=1e-3)


def test_wav_estereo_44k_se_convierte_a_mono_16k():
    datos = codificar(tono(1.0, tasa=44100), "wav", "pcm_s16le", tasa=44100, canales=2)
    leido = audio.decodificar(datos)
    assert leido.ndim == 1
    assert abs(len(leido) - 16000) < 400  # la conversión de frecuencia puede variar unas muestras


@pytest.mark.parametrize("formato,codec", [("webm", "libopus"), ("ogg", "libopus")])
def test_formatos_del_navegador(formato, codec):
    datos = codificar(tono(1.5, frecuencia=300.0, tasa=48000), formato, codec)
    leido = audio.decodificar(datos)
    assert leido.dtype == np.float32 and leido.ndim == 1
    assert 1.3 < audio.duracion_s(leido) < 1.7
    assert np.max(np.abs(leido)) > 0.2  # el tono sobrevivió a la compresión


@pytest.mark.parametrize("basura", [b"", b"esto no es audio", b"\x00" * 2000])
def test_audio_no_decodificable(basura):
    with pytest.raises(audio.AudioInvalido):
        audio.decodificar(basura)


def test_duracion():
    assert audio.duracion_s(np.zeros(8000, dtype=np.float32)) == pytest.approx(0.5)


def test_decodificar_se_detiene_al_superar_el_maximo():
    datos = audio.a_wav(tono(5.0))
    with pytest.raises(audio.AudioDemasiadoLargo):
        audio.decodificar(datos, maximo_s=2.0)
    assert audio.duracion_s(audio.decodificar(datos, maximo_s=6.0)) == pytest.approx(5.0, abs=0.01)
