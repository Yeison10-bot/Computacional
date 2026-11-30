"""Detectores de voz (energía, WebRTC, Silero en segundos) y los experimentos del subcomando vad, con falsos."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.voz import errores
from backend.app.voz.evaluacion import __main__ as cli
from backend.app.voz.evaluacion import comparar_vad, conjuntos, detectores_vad

FS = 16000


def clip(inicio_s=1.0, fin_s=2.0, total_s=3.0, ruido_dbfs=-60.0, amplitud=0.3, semilla=0):
    """Ruido muy bajo y un tono entre inicio y fin: la voz de juguete cuyos límites se conocen."""
    rng = np.random.default_rng(semilla)
    n = int(total_s * FS)
    x = rng.standard_normal(n) * 10 ** (ruido_dbfs / 20)
    i, f = int(inicio_s * FS), int(fin_s * FS)
    x[i:f] += amplitud * np.sin(2 * np.pi * 220 * np.arange(f - i) / FS)
    return x.astype(np.float32)


# ---------------------------------------------------------------- segmentos a partir de cuadros

def test_segmentos_desde_cuadros_une_huecos_cortos_y_extiende_el_final():
    activos = np.array([0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)
    segs = detectores_vad.segmentos_desde_cuadros(activos, paso_s=0.1, voz_minima_s=0.1, hangover_s=0.2)
    assert segs == [pytest.approx((0.1, 0.8))]          # el hueco de 1 cuadro se une; el final se extiende 2 cuadros


def test_segmentos_desde_cuadros_descarta_los_tramos_mas_cortos_que_la_voz_minima():
    activos = np.array([0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0], dtype=bool)
    segs = detectores_vad.segmentos_desde_cuadros(activos, paso_s=0.1, voz_minima_s=0.3, hangover_s=0.0)
    assert segs == [pytest.approx((0.6, 1.0))]


def test_segmentos_desde_cuadros_sin_actividad_no_devuelve_nada():
    assert detectores_vad.segmentos_desde_cuadros(np.zeros(10, dtype=bool), 0.1, 0.1, 0.1) == []


def test_el_hangover_no_pasa_del_final_del_audio():
    activos = np.array([0, 0, 1, 1], dtype=bool)
    segs = detectores_vad.segmentos_desde_cuadros(activos, 0.1, 0.1, 1.0)
    assert segs[0][1] == pytest.approx(0.4)


# ---------------------------------------------------------------- energía

def test_energia_encuentra_el_tono_y_respeta_los_limites():
    segs = detectores_vad.DetectorEnergia().detectar(clip())
    assert len(segs) == 1
    assert segs[0][0] == pytest.approx(1.0, abs=0.06) and segs[0][1] == pytest.approx(2.0, abs=0.25)


def test_energia_no_detecta_nada_en_silencio_digital_ni_en_ruido_estacionario():
    d = detectores_vad.DetectorEnergia()
    assert d.detectar(np.zeros(3 * FS, dtype=np.float32)) == []
    assert d.detectar(clip(amplitud=0.0, ruido_dbfs=-40.0)) == []


def test_energia_ignora_un_chasquido_mas_corto_que_la_voz_minima():
    assert detectores_vad.DetectorEnergia().detectar(clip(1.0, 1.04)) == []


def test_energia_con_audio_mas_corto_que_un_cuadro_no_falla():
    assert detectores_vad.DetectorEnergia().detectar(np.zeros(10, dtype=np.float32)) == []


# ---------------------------------------------------------------- WebRTC

class VadFalso:
    """Marca como voz los cuadros con amplitud media alta; guarda lo que recibe para comprobar el formato."""

    def __init__(self, modo):
        self.modo, self.cuadros = modo, []

    def is_speech(self, datos, frecuencia):
        self.cuadros.append((len(datos), frecuencia))
        return bool(np.abs(np.frombuffer(datos, dtype="<i2")).mean() > 1000)


def test_webrtc_usa_cuadros_de_30_ms_en_pcm16_y_devuelve_segundos():
    creados = []

    def fabrica(modo):
        creados.append(VadFalso(modo))
        return creados[-1]

    d = detectores_vad.DetectorWebRTC(modo=2, fabrica=fabrica, hangover_ms=0, voz_minima_ms=30)
    segs = d.detectar(clip(1.0, 2.0, amplitud=0.5))
    assert creados[0].modo == 2
    assert set(creados[0].cuadros) == {(960, 16000)}         # 480 muestras de 2 bytes = 30 ms
    assert len(segs) == 1 and segs[0][0] == pytest.approx(1.0, abs=0.04) and segs[0][1] == pytest.approx(2.0, abs=0.04)
    assert d.nombre == "webrtc-2"


def test_webrtc_el_hangover_alarga_el_final_del_segmento():
    sin = detectores_vad.DetectorWebRTC(3, fabrica=VadFalso, hangover_ms=0).detectar(clip(amplitud=0.5))
    con = detectores_vad.DetectorWebRTC(3, fabrica=VadFalso, hangover_ms=300).detectar(clip(amplitud=0.5))
    assert con[0][1] - sin[0][1] == pytest.approx(0.3, abs=0.04)


def test_webrtc_rechaza_un_modo_invalido():
    with pytest.raises(ValueError):
        detectores_vad.DetectorWebRTC(7, fabrica=VadFalso)


def test_webrtc_sin_la_biblioteca_indica_como_instalarla(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "webrtcvad", None)       # import falla como si no estuviera instalada
    with pytest.raises(errores.BibliotecaNoInstalada, match="requirements-evaluacion"):
        detectores_vad.DetectorWebRTC(2)


# ---------------------------------------------------------------- Silero en segundos

def test_silero_convierte_las_muestras_a_segundos():
    interno = SimpleNamespace(detectar=lambda x: [(16000, 32000), (48000, 56000)], nombre="silero-vad")
    d = detectores_vad.DetectorSileroSegundos(interno)
    assert d.detectar(np.zeros(FS)) == [(1.0, 2.0), (3.0, 3.5)]
    assert d.nombre == "silero-vad"


def test_recortar_segmentos_conserva_el_relleno_y_los_huecos_internos():
    x = np.arange(10 * FS, dtype=np.float32)
    r = detectores_vad.recortar_segmentos(x, [(2.0, 3.0), (5.0, 6.0)], relleno_s=0.5)
    assert len(r) == int(5.0 * FS) and r[0] == 1.5 * FS
    assert len(detectores_vad.recortar_segmentos(x, [], relleno_s=0.5)) == 0


# ---------------------------------------------------------------- experimentos

class DetectorFijo:
    """Detecta siempre los segmentos dados (en segundos)."""

    def __init__(self, nombre, segmentos):
        self.nombre, self.segmentos, self.parametros = nombre, segmentos, {}

    def detectar(self, muestras):
        return list(self.segmentos)


def muestra(id_, cond="limpio", segmentos=((1.0, 2.0),), audio=None, **meta):
    return conjuntos.Muestra(id=id_, hablante="h", texto="vendi dos leches", intencion="ventas",
                             audio=clip() if audio is None else audio, condicion=cond,
                             segmentos_voz=None if segmentos is None else list(segmentos), metadatos=meta)


def test_f1_por_condicion_agrega_los_cuadros_de_todos_los_clips():
    muestras = [muestra("a", "limpio"), muestra("b", "snr0")]
    exacto = DetectorFijo("exacto", [(1.0, 2.0)])
    dobles = DetectorFijo("anchos", [(1.0, 3.0)])          # predice el doble de lo que hay
    det = comparar_vad.detectar_todo(exacto, muestras)
    r = comparar_vad.f1_por_condicion(muestras, det)
    assert r["limpio"]["f1"] == pytest.approx(1.0) and r["global"]["f1"] == pytest.approx(1.0)
    det = comparar_vad.detectar_todo(dobles, muestras)
    r = comparar_vad.f1_por_condicion(muestras, det)
    assert r["snr0"]["recall"] == pytest.approx(1.0) and r["snr0"]["precision"] == pytest.approx(0.5, abs=0.01)
    assert set(r) == {"limpio", "snr0", "global"}


def test_detectar_todo_mide_tiempo_y_duracion():
    det = comparar_vad.detectar_todo(DetectorFijo("x", [(1.0, 2.0)]), [muestra("a"), muestra("b")])
    assert set(det.segmentos) == {"a", "b"} and det.duracion_s == pytest.approx(6.0) and det.tiempo_s >= 0


def test_tasa_de_deteccion_y_falsa_alarma():
    muestras = [muestra("a"), muestra("b"), muestra("c")]
    det = comparar_vad.Detecciones({"a": [(1.0, 2.0)], "b": [], "c": [(0.5, 1.0)]}, 0.1, 9.0)
    r = comparar_vad.tasa_deteccion(muestras, det)
    assert r["clips"] == 3 and r["con_voz"] == 2 and r["tasa"] == pytest.approx(2 / 3)
    ruido = [muestra("r1", "ruido", segmentos=[], tipo="blanco"), muestra("r2", "ruido", segmentos=[], tipo="rosa"),
             muestra("r3", "ruido", segmentos=[], tipo="blanco")]
    det = comparar_vad.Detecciones({"r1": [(0.0, 1.0)], "r2": [], "r3": []}, 0.1, 9.0)
    f = comparar_vad.falsa_alarma(ruido, det)
    assert f["tasa"] == pytest.approx(1 / 3)
    assert f["por_tipo"]["blanco"] == {"clips": 2, "con_voz": 1} and f["por_tipo"]["rosa"] == {"clips": 1, "con_voz": 0}


class WhisperFalso:
    """Inventa '¡Suscríbete!' cuando oye algo parecido a ruido y silencio total no recibe; cuenta las llamadas."""

    dispositivo = "cpu"

    def __init__(self):
        self.llamadas = 0

    def transcribir(self, audio, prompt=None):
        self.llamadas += 1
        return "¡Suscríbete!" if np.abs(audio).max() < 0.1 else "vendí dos leches"


def test_alucinaciones_sin_vad_y_con_vad():
    ruido = [muestra(f"r{i}", "ruido", segmentos=[], audio=clip(amplitud=0.0, ruido_dbfs=-40, semilla=i), tipo="blanco")
             for i in range(6)]
    nada = comparar_vad.detectar_todo(DetectorFijo("filtra", []), ruido)
    ruidoso = comparar_vad.detectar_todo(DetectorFijo("falla", [(0.0, 1.0)]), ruido)
    motor = WhisperFalso()
    sin = comparar_vad.alucinaciones(ruido, None, motor)
    assert sin["clips"] == 6 and sin["con_texto"] == 6 and sin["tasa"] == 1.0 and motor.llamadas == 6
    assert len(sin["ejemplos"]) == 5 and sin["ejemplos"][0]["texto"] == "¡Suscríbete!"   # tope de 5 ejemplos
    motor = WhisperFalso()
    con_filtro = comparar_vad.alucinaciones(ruido, nada, motor)
    assert con_filtro["con_texto"] == 0 and con_filtro["tasa"] == 0.0 and motor.llamadas == 0 and con_filtro["ejemplos"] == []
    assert comparar_vad.alucinaciones(ruido, ruidoso, WhisperFalso())["tasa"] == 1.0


def test_alucinaciones_no_cuenta_signos_de_puntuacion_como_texto():
    class Puntos(WhisperFalso):
        def transcribir(self, audio, prompt=None):
            return " . "
    ruido = [muestra("r", "ruido", segmentos=[], tipo="blanco")]
    assert comparar_vad.alucinaciones(ruido, None, Puntos())["con_texto"] == 0


def test_wer_con_y_sin_recorte_compara_el_mismo_motor():
    class Fiel:
        dispositivo = "cpu"

        def transcribir(self, audio, prompt=None):
            return "vendi dos leches"

    muestras = [muestra("a", "limpio"), muestra("b", "snr0")]
    det = comparar_vad.detectar_todo(DetectorFijo("silero-vad", [(1.0, 2.0)]), muestras)
    r = comparar_vad.wer_con_y_sin_recorte(muestras, det, Fiel())
    assert r["sin_vad"]["global"]["wer"] == 0.0 and r["con_vad"]["global"]["wer"] == 0.0
    assert set(r["con_vad"]["por_condicion"]) == {"limpio", "snr0"} and r["con_vad"]["clips_sin_voz_detectada"] == 0


def test_wer_con_recorte_cuenta_como_error_el_clip_donde_el_vad_no_oyo_voz():
    class Fiel:
        dispositivo = "cpu"

        def transcribir(self, audio, prompt=None):
            return "vendi dos leches"

    muestras = [muestra("a")]
    det = comparar_vad.detectar_todo(DetectorFijo("silero-vad", []), muestras)
    r = comparar_vad.wer_con_y_sin_recorte(muestras, det, Fiel())
    assert r["con_vad"]["global"]["wer"] == 1.0 and r["con_vad"]["clips_sin_voz_detectada"] == 1
    assert r["sin_vad"]["global"]["wer"] == 0.0


def fabricas_falsas():
    def roto():
        raise errores.BibliotecaNoInstalada("Falta 'webrtcvad'. Instale con: pip install -r requirements-evaluacion.txt")

    return {"silero-vad": lambda: DetectorFijo("silero-vad", [(1.0, 2.0)]),
            "energia": lambda: DetectorFijo("energia", [(1.0, 2.5)]),
            "webrtc-3": roto}


def test_ejecutar_junta_los_experimentos_y_marca_el_detector_que_falta():
    sintetico = [muestra("s1", "limpio", sintetico=True), muestra("s2", "snr5", sintetico=True)]
    ruido = [muestra("r1", "ruido", segmentos=[], audio=clip(amplitud=0.0, ruido_dbfs=-40), tipo="blanco")]
    r = comparar_vad.ejecutar(sintetico, [], ruido, fabricas_falsas(), lambda cfg, disp: WhisperFalso(),
                              modelo="whisper:small", dispositivo="cpu")
    assert r["tipo"] == "vad" and r["modelo_whisper"] == "whisper:small"
    assert r["detectores"]["webrtc-3"]["estado"] == "no instalado" and "pip install" in r["detectores"]["webrtc-3"]["detalle"]
    assert r["detectores"]["silero-vad"]["estado"] == "ok"
    assert r["f1_sintetico"]["silero-vad"]["global"]["f1"] == pytest.approx(1.0)
    assert r["f1_sintetico"]["energia"]["global"]["f1"] < 1.0
    assert "webrtc-3" not in r["f1_sintetico"]
    assert r["deteccion_grabaciones"] == {} and r["conjuntos"] == {"sintetico": 2, "grabaciones": 0, "ruido": 1}
    assert set(r["alucinaciones"]) == {"sin_vad", "silero-vad", "energia"}
    assert r["wer_recorte"]["conjunto"] == "sintetico" and r["wer_recorte"]["sintetico"] is True
    json.dumps(r)                                            # serializable (sin NaN ni objetos de numpy)


def test_ejecutar_prefiere_las_grabaciones_para_el_wer_y_las_etiqueta_como_reales():
    grab = [muestra("g1", segmentos=None, sintetico=False)]
    r = comparar_vad.ejecutar([], grab, [], fabricas_falsas(), lambda cfg, disp: WhisperFalso(), dispositivo="cpu")
    assert r["wer_recorte"]["conjunto"] == "grabaciones" and r["wer_recorte"]["sintetico"] is False
    assert r["deteccion_grabaciones"]["silero-vad"]["tasa"] == 1.0
    assert r["f1_sintetico"] == {} and r["alucinaciones"] == {}


def test_ejecutar_sin_whisper_deja_el_motivo_y_conserva_el_resto():
    def sin_motor(cfg, disp):
        raise errores.ModeloNoDisponible("sin modelo")

    r = comparar_vad.ejecutar([muestra("s1", sintetico=True)], [], [], fabricas_falsas(), sin_motor, dispositivo="cpu")
    assert r["wer_recorte"]["estado"] == "no disponible" and r["f1_sintetico"]["silero-vad"]


def test_escribir_salida_crea_el_json(tmp_path):
    ruta = comparar_vad.escribir_salida({"tipo": "vad", "x": 1}, tmp_path / "evid")
    assert ruta.name == "vad.json" and json.loads(ruta.read_text(encoding="utf-8"))["x"] == 1


def test_tabla_resumen_menciona_los_detectores_y_el_caracter_sintetico():
    sintetico = [muestra("s1", "limpio", sintetico=True)]
    r = comparar_vad.ejecutar(sintetico, [], [], fabricas_falsas(), lambda cfg, disp: WhisperFalso(), dispositivo="cpu")
    texto = comparar_vad.tabla_resumen(r)
    assert "silero-vad" in texto and "SINTÉTICO" in texto and "no instalado" in texto


def test_parser_de_vad():
    a = cli.construir_parser().parse_args(["vad", "--conjunto", "sintetico", "--limite", "10", "--dispositivo", "cpu"])
    assert (a.orden, a.conjunto, a.limite, a.dispositivo, a.semilla, a.modelo) == ("vad", "sintetico", 10, "cpu", 42,
                                                                              "whisper:small")
