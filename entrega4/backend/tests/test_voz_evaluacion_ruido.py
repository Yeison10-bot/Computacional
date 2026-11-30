"""Generadores de ruido y mezcla a una SNR dada."""

import numpy as np
import pytest

from backend.app.voz.evaluacion import ruido

FS = 16000


def pendiente_espectral(x):
    """Pendiente de log10(potencia) contra log10(frecuencia): 0 blanco, -1 rosa, -2 marrón."""
    f = np.fft.rfftfreq(len(x), 1 / FS)[1:]
    p = np.abs(np.fft.rfft(x))[1:] ** 2
    banda = (f > 100) & (f < 6000)
    return np.polyfit(np.log10(f[banda]), np.log10(p[banda]), 1)[0]


@pytest.mark.parametrize("tipo,esperada", [("blanco", 0.0), ("rosa", -1.0), ("marron", -2.0)])
def test_color_espectral(tipo, esperada):
    x = ruido.generar(tipo, 8 * FS, np.random.default_rng(1))
    assert x.dtype == np.float32 and len(x) == 8 * FS
    assert pendiente_espectral(x) == pytest.approx(esperada, abs=0.35)


@pytest.mark.parametrize("tipo", ["blanco", "rosa", "marron"])
def test_mismo_semilla_mismo_ruido(tipo):
    a = ruido.generar(tipo, FS, np.random.default_rng(7))
    b = ruido.generar(tipo, FS, np.random.default_rng(7))
    c = ruido.generar(tipo, FS, np.random.default_rng(8))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_tipo_desconocido():
    with pytest.raises(ValueError):
        ruido.generar("verde", FS, np.random.default_rng(1))


def test_nivel_rms_en_dbfs():
    x = ruido.generar("blanco", FS, np.random.default_rng(1))
    y = ruido.con_nivel_dbfs(x, -30.0)
    assert 20 * np.log10(np.sqrt(np.mean(y ** 2))) == pytest.approx(-30.0, abs=0.05)


def test_babble_suma_al_menos_seis_enunciados_distintos():
    rng = np.random.default_rng(3)
    # tonos de frecuencias distintas y que caben en un número entero de ciclos: cada uno deja un pico propio
    enunciados = [(0.1 * np.sin(2 * np.pi * (200 + 100 * i) * np.arange(FS) / FS)).astype(np.float32) for i in range(8)]
    x = ruido.generar("babble", FS, rng, enunciados=enunciados)
    assert len(x) == FS and x.dtype == np.float32
    espectro = np.abs(np.fft.rfft(x))
    assert (espectro > 0.2 * espectro.max()).sum() >= 6
    assert 20 * np.log10(np.sqrt(np.mean(x ** 2))) == pytest.approx(-20.0, abs=0.1)  # nivel normalizado


def test_babble_exige_enunciados_suficientes():
    with pytest.raises(ValueError):
        ruido.generar("babble", FS, np.random.default_rng(3), enunciados=[np.ones(FS, np.float32)] * 3)


def potencia(x):
    return float(np.mean(np.asarray(x, dtype=np.float64) ** 2))


@pytest.mark.parametrize("snr", [20, 10, 5, 0])
def test_mezclar_logra_la_snr_pedida_sobre_la_parte_con_voz(snr):
    rng = np.random.default_rng(5)
    voz = np.zeros(4 * FS, np.float32)
    voz[FS:3 * FS] = 0.2 * np.sin(2 * np.pi * 300 * np.arange(2 * FS) / FS)
    r = ruido.generar("blanco", 4 * FS, rng)
    mezcla = ruido.mezclar(voz, r, snr, segmentos=[(1.0, 3.0)])
    ruido_resultante = mezcla - voz
    obtenida = 10 * np.log10(potencia(voz[FS:3 * FS]) / potencia(ruido_resultante))
    assert obtenida == pytest.approx(snr, abs=0.05)
    assert mezcla.dtype == np.float32 and len(mezcla) == len(voz)


def test_mezclar_sin_segmentos_estima_la_parte_activa_por_energia():
    voz = np.zeros(4 * FS, np.float32)
    voz[FS:2 * FS] = 0.3 * np.sin(2 * np.pi * 300 * np.arange(FS) / FS)
    r = ruido.generar("rosa", 4 * FS, np.random.default_rng(2))
    mezcla = ruido.mezclar(voz, r, 10)
    obtenida = 10 * np.log10(potencia(voz[FS:2 * FS]) / potencia(mezcla - voz))
    assert obtenida == pytest.approx(10, abs=0.5)


def test_mezclar_repite_el_ruido_si_es_mas_corto_y_no_satura():
    voz = (0.9 * np.sin(2 * np.pi * 300 * np.arange(2 * FS) / FS)).astype(np.float32)
    r = ruido.generar("blanco", FS // 2, np.random.default_rng(2))
    mezcla = ruido.mezclar(voz, r, 0)
    assert len(mezcla) == len(voz) and np.max(np.abs(mezcla)) <= 1.0


def test_silencio_digital():
    assert not ruido.silencio(FS).any()
