"""Conjuntos de evaluación: grabaciones reales, voz sintética con segmentos exactos y clips de ruido."""

import numpy as np
import pytest

from backend.app.voz import audio, grabaciones
from backend.app.voz.evaluacion import conjuntos

FS = audio.FRECUENCIA
VOCES = ("es_ES-davefx-medium", "es_MX-ald-medium", "es_AR-daniela-high")


class SintetizadorFalso:
    """Devuelve un tono por frase, con silencio de 0,3 s a cada lado como hace Piper, y cuenta las llamadas."""

    def __init__(self):
        self.llamadas = []

    def __call__(self, voz, texto):
        self.llamadas.append((voz, texto))
        n = int(0.5 * FS) + 100 * len(texto)
        tono = 0.3 * np.sin(2 * np.pi * (200 + 40 * len(self.llamadas)) * np.arange(n) / FS)
        silencio = np.zeros(int(0.3 * FS))
        return audio.a_wav(np.concatenate([silencio, tono, silencio]).astype(np.float32))


@pytest.fixture
def carpeta(tmp_path, monkeypatch):
    monkeypatch.setenv("VOZ_GRABACIONES_DIR", str(tmp_path / "voz"))
    return tmp_path / "voz"


def sintetico(carpeta, **opciones):
    opciones.setdefault("sintetizador", SintetizadorFalso())
    opciones.setdefault("voces", VOCES)
    return conjuntos.cargar_sintetico(**opciones), opciones["sintetizador"]


def test_sintetico_genera_cinco_condiciones_por_frase(carpeta):
    muestras, _ = sintetico(carpeta, limite=4)
    assert len(muestras) == 4 * 5
    assert [m.condicion for m in muestras[:5]] == ["limpio", "snr20", "snr10", "snr5", "snr0"]
    primera = muestras[0]
    assert primera.id == "p001_limpio" and primera.audio.dtype == np.float32
    assert primera.intencion and primera.texto


def test_sintetico_usa_las_voces_en_rotacion(carpeta):
    muestras, fake = sintetico(carpeta, limite=6)
    assert [v for v, _ in fake.llamadas[:6]] == [VOCES[i % 3] for i in range(6)]
    assert {m.hablante for m in muestras} == set(VOCES)


def test_sintetico_segmentos_exactos_y_relleno_entre_medio_y_un_segundo(carpeta):
    muestras, _ = sintetico(carpeta, limite=6)
    for m in muestras:
        (ini, fin), = m.segmentos_voz
        assert 0.5 <= ini <= 1.0
        assert 0.5 <= len(m.audio) / FS - fin <= 1.0 + 1e-3
        if m.condicion == "limpio":
            # la voz está dentro del segmento y fuera hay silencio digital
            fuera = np.concatenate([m.audio[:int(ini * FS) - 1], m.audio[int(fin * FS) + 1:]])
            assert not fuera.any()
            assert np.abs(m.audio[int(ini * FS):int(fin * FS)]).max() > 0.1


def test_sintetico_recorta_el_silencio_propio_del_sintetizador(carpeta):
    muestras, _ = sintetico(carpeta, limite=1)
    (ini, fin), = muestras[0].segmentos_voz
    # el tono falso dura 0,5 s + 100 muestras/letra; los 0,3 s de silencio a cada lado no cuentan como voz
    texto = muestras[0].texto
    esperada = (0.5 * FS + 100 * len(texto)) / FS
    assert fin - ini == pytest.approx(esperada, abs=0.05)


def test_sintetico_es_determinista_y_la_semilla_cambia_el_resultado(carpeta):
    a, _ = sintetico(carpeta, limite=3, semilla=42, usar_cache=False)
    b, _ = sintetico(carpeta, limite=3, semilla=42, usar_cache=False)
    c, _ = sintetico(carpeta, limite=3, semilla=7, usar_cache=False)
    assert all(np.array_equal(x.audio, y.audio) for x, y in zip(a, b))
    assert a[0].segmentos_voz != c[0].segmentos_voz


def test_sintetico_reutiliza_la_cache_si_coinciden_los_parametros(carpeta):
    primero, fake = sintetico(carpeta, limite=3)
    llamadas = len(fake.llamadas)
    assert llamadas > 0
    otra = SintetizadorFalso()
    segundo, _ = sintetico(carpeta, limite=3, sintetizador=otra)
    assert otra.llamadas == []                      # no sintetizó nada: leyó los WAV guardados
    assert len(segundo) == len(primero)
    # los WAV son de 16 bits: la lectura coincide con el original salvo la cuantización
    assert np.allclose(segundo[2].audio, primero[2].audio, atol=1e-4)
    assert segundo[2].segmentos_voz == primero[2].segmentos_voz
    assert (carpeta / "_sintetico" / "manifiesto.csv").exists()


def test_sintetico_invalida_la_cache_si_cambia_la_semilla(carpeta):
    sintetico(carpeta, limite=2, semilla=42)
    otra = SintetizadorFalso()
    sintetico(carpeta, limite=2, semilla=7, sintetizador=otra)
    assert otra.llamadas != []


def test_sintetico_marca_las_condiciones_con_ruido_y_registra_tipo_y_snr(carpeta):
    muestras, _ = sintetico(carpeta, limite=2)
    con_ruido = [m for m in muestras if m.condicion != "limpio"]
    assert {m.metadatos["snr_db"] for m in con_ruido} == {20, 10, 5, 0}
    assert {m.metadatos["ruido"] for m in con_ruido} <= {"blanco", "rosa", "marron", "babble"}
    assert all(m.metadatos["sintetico"] for m in muestras)


def test_ruido_incluye_blanco_rosa_marron_a_varios_niveles_y_silencio_digital(carpeta):
    muestras = conjuntos.cargar_ruido(semilla=1)
    ids = {m.id for m in muestras}
    assert "ruido_silencio" in ids
    assert len([m for m in muestras if m.id.startswith("ruido_blanco")]) >= 3
    assert any(m.id.startswith("ruido_rosa") for m in muestras) and any(m.id.startswith("ruido_marron") for m in muestras)
    for m in muestras:
        assert len(m.audio) == 3 * FS and m.texto == "" and m.segmentos_voz == []
        assert m.condicion == "ruido"
    silencio = next(m for m in muestras if m.id == "ruido_silencio")
    assert not silencio.audio.any()


def test_ruido_incorpora_wavs_del_usuario(carpeta):
    carpeta_ruido = carpeta / "_ruido"
    carpeta_ruido.mkdir(parents=True)
    (carpeta_ruido / "cafeteria.wav").write_bytes(audio.a_wav(0.1 * np.ones(FS, np.float32)))
    muestras = conjuntos.cargar_ruido(semilla=1)
    propia = [m for m in muestras if m.id == "ruido_usuario_cafeteria"]
    assert len(propia) == 1 and len(propia[0].audio) == FS


def test_ruido_es_determinista():
    a = conjuntos.cargar_ruido(semilla=5)
    b = conjuntos.cargar_ruido(semilla=5)
    assert all(np.array_equal(x.audio, y.audio) for x, y in zip(a, b))


def test_grabaciones_vacias_explican_como_grabar(carpeta, capsys):
    assert conjuntos.cargar_grabaciones() == []
    salida = capsys.readouterr().out
    assert "/grabaciones" in salida


def test_grabaciones_lee_los_audios_y_metadatos_guardados(carpeta):
    senal = (0.2 * np.sin(2 * np.pi * 300 * np.arange(FS) / FS)).astype(np.float32)
    grabaciones.guardar("ana", "p001", "prueba", senal)
    grabaciones.guardar("luis", "p002", "prueba", senal)
    muestras = conjuntos.cargar_grabaciones()
    assert [(m.id, m.hablante) for m in muestras] == [("ana_p001", "ana"), ("luis_p002", "luis")]
    m = muestras[0]
    assert m.texto == grabaciones.buscar_frase("p001").texto
    assert m.intencion == grabaciones.buscar_frase("p001").intencion
    assert m.condicion == "limpio" and m.segmentos_voz is None
    assert m.audio.dtype == np.float32 and len(m.audio) == FS


def test_grabaciones_respeta_el_limite(carpeta):
    senal = np.zeros(FS, np.float32)
    for frase in ("p001", "p002", "p003"):
        grabaciones.guardar("ana", frase, "prueba", senal)
    assert len(conjuntos.cargar_grabaciones(limite=2)) == 2


def test_grabaciones_usa_por_defecto_solo_las_frases_de_prueba(carpeta):
    senal = np.zeros(FS, np.float32)
    grabaciones.guardar("ana", "p001", "prueba", senal)
    grabaciones.guardar("ana", "e001", "entrenamiento", senal)
    assert [m.id for m in conjuntos.cargar_grabaciones()] == ["ana_p001"]
    assert [m.id for m in conjuntos.cargar_grabaciones(frases="entrenamiento")] == ["ana_e001"]
    assert len(conjuntos.cargar_grabaciones(frases="todas")) == 2
    assert conjuntos.cargar_grabaciones()[0].metadatos["conjunto"] == "prueba"


def test_cargar_por_nombre(carpeta):
    assert conjuntos.cargar("grabaciones") == []
    with pytest.raises(ValueError):
        conjuntos.cargar("inexistente")
