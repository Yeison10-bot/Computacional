"""VAD: lógica de recorte de silencios (con un detector falso) y el detector Silero real sobre silencio."""

import numpy as np
import pytest

from backend.app.voz import vad

FS = 16000


class DetectorFalso:
    nombre = "falso"
    cargado = True

    def __init__(self, segmentos):
        self.segmentos = segmentos

    def detectar(self, muestras):
        return self.segmentos


def test_sin_voz_no_hay_audio_ni_voz():
    r = vad.analizar(np.zeros(FS * 2, dtype=np.float32), DetectorFalso([]))
    assert r.hay_voz is False
    assert len(r.audio) == 0 and r.duracion_voz_s == 0.0
    assert r.duracion_audio_s == pytest.approx(2.0)


def test_recorta_silencio_inicial_y_final_con_relleno():
    muestras = np.arange(FS * 5, dtype=np.float32)
    r = vad.analizar(muestras, DetectorFalso([(FS * 2, FS * 3)]), relleno_s=0.25)
    assert r.hay_voz is True
    # voz de 2 s a 3 s más 0,25 s de relleno por lado
    assert len(r.audio) == int(FS * 1.5)
    assert r.audio[0] == muestras[int(FS * 1.75)]
    assert r.duracion_voz_s == pytest.approx(1.0)


def test_conserva_silencios_internos_entre_segmentos():
    muestras = np.zeros(FS * 6, dtype=np.float32)
    r = vad.analizar(muestras, DetectorFalso([(FS * 1, FS * 2), (FS * 4, FS * 5)]), relleno_s=0.0)
    assert len(r.audio) == FS * 4        # de 1 s a 5 s: el hueco de 2 s queda dentro
    assert r.duracion_voz_s == pytest.approx(2.0)  # pero solo cuenta la voz detectada


def test_el_relleno_no_se_sale_del_audio():
    muestras = np.zeros(FS * 2, dtype=np.float32)
    r = vad.analizar(muestras, DetectorFalso([(100, FS * 2 - 50)]), relleno_s=0.5)
    assert len(r.audio) == FS * 2


def test_recortar_directo():
    muestras = np.arange(100, dtype=np.float32)
    assert list(vad.recortar(muestras, [(10, 20), (30, 40)], relleno_muestras=0)) == list(range(10, 40))
    assert len(vad.recortar(muestras, [], relleno_muestras=5)) == 0


def test_silero_real_no_detecta_voz_en_silencio_ni_en_ruido_bajo():
    detector = vad.DetectorSilero()
    assert detector.cargado is False
    assert detector.detectar(np.zeros(FS * 2, dtype=np.float32)) == []
    ruido = (np.random.default_rng(0).standard_normal(FS * 2) * 0.001).astype(np.float32)
    assert vad.analizar(ruido, detector).hay_voz is False
    assert detector.cargado is True
