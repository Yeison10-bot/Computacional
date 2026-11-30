"""Frases de respuesta del TTS, motores de síntesis (Piper y Kokoro), comparación de voces y kit de MOS, con falsos."""

import csv
import json
import re
import wave
from io import BytesIO

import numpy as np
import pytest

from backend.app.voz import audio, errores
from backend.app.voz.evaluacion import __main__ as cli
from backend.app.voz.evaluacion import comparar_stt, comparar_tts, frases_tts, motores_tts

FS = 22050


# ---------------------------------------------------------------- frases de respuesta

def test_numeros_a_palabras_con_miles_y_genero():
    f = frases_tts.numeros_a_palabras
    assert f("Cuesta 3.500 pesos.") == "Cuesta tres mil quinientos pesos."
    assert f("hay 1 unidad") == "hay una unidad" and f("cuesta 1 peso") == "cuesta un peso"
    assert f("hace 1 día") == "hace un día" and f("hace 1 hora") == "hace una hora"
    assert f("Hay 12 unidades") == "Hay doce unidades" and f("0 unidades") == "cero unidades"


def test_las_frases_salen_de_las_plantillas_reales_y_del_catalogo_real():
    frases = frases_tts.construir_frases()
    assert 28 <= len(frases) <= 40 and len({f["texto"] for f in frases}) == len(frases)
    productos = [p["nombre"] for p in comparar_stt.cargar_catalogo()]
    citados = {p for p in productos for f in frases if p.lower() in f["texto"].lower()}
    assert citados == set(productos)                          # los cinco productos aparecen
    assert any(re.search(r"\d\.\d{3} pesos", f["texto"]) for f in frases)       # precios con separador de miles
    assert any("ñ" in f["texto"] or "á" in f["texto"] or "é" in f["texto"] for f in frases)   # con tildes
    for f in frases:
        assert not re.search(r"\d", f["referencia"]), f["referencia"]            # nada de dígitos al oírse
        assert set(f) == {"texto", "referencia"}


def test_el_csv_versionado_coincide_con_las_plantillas():
    """Si cambia respuestas.py o el catálogo hay que regenerarlo: python -m backend.app.voz.evaluacion.frases_tts."""
    assert frases_tts.cargar_frases() == frases_tts.construir_frases()


def test_cargar_frases_respeta_el_limite():
    assert len(frases_tts.cargar_frases(limite=5)) == 5


def test_escribir_csv_y_releer(tmp_path):
    ruta = tmp_path / "f.csv"
    frases_tts.escribir_csv(ruta)
    with open(ruta, encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    assert filas == frases_tts.construir_frases()


# ---------------------------------------------------------------- motores

class KokoroFalso:
    def __init__(self, modelo, voces):
        self.modelo, self.voces, self.llamadas = modelo, voces, []

    def create(self, texto, voice, speed=1.0, lang="en-us"):
        self.llamadas.append((texto, voice, lang))
        return (0.2 * np.sin(2 * np.pi * 300 * np.arange(24000) / 24000)).astype(np.float32), 24000


def kokoro(tmp_path, **opciones):
    creados = []

    def fabrica(modelo, voces):
        creados.append(KokoroFalso(modelo, voces))
        return creados[-1]

    def descargador(destino):
        destino.mkdir(parents=True, exist_ok=True)
        for n in motores_tts.Kokoro.ARCHIVOS:
            (destino / n).write_bytes(b"x")

    opciones.setdefault("descargador", descargador)
    return motores_tts.Kokoro("ef_dora", carpeta=tmp_path, fabrica=fabrica, **opciones), creados


def test_kokoro_descarga_si_faltan_los_archivos_y_sintetiza_en_espanol(tmp_path):
    motor, creados = kokoro(tmp_path)
    motor.descargar()
    assert all((tmp_path / "kokoro" / n).is_file() for n in motores_tts.Kokoro.ARCHIVOS)
    wav = motor.sintetizar("Hola")
    with wave.open(BytesIO(wav)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)
    assert creados[0].llamadas == [("Hola", "ef_dora", "es")]
    motor.sintetizar("Otra")
    assert len(creados) == 1                                  # el modelo se carga una sola vez


def test_kokoro_sin_descarga_automatica_explica_que_falta(tmp_path):
    motor, _ = kokoro(tmp_path, descarga_automatica=False)
    with pytest.raises(errores.ModeloNoDisponible, match="kokoro"):
        motor.descargar()


def test_kokoro_no_descarga_si_ya_estan(tmp_path):
    (tmp_path / "kokoro").mkdir()
    for n in motores_tts.Kokoro.ARCHIVOS:
        (tmp_path / "kokoro" / n).write_bytes(b"x")
    motor, _ = kokoro(tmp_path, descargador=lambda d: pytest.fail("no debía descargar"))
    motor.descargar()


def test_kokoro_rechaza_voces_desconocidas():
    with pytest.raises(errores.ModeloDesconocido):
        motores_tts.Kokoro("voz_inventada")


def test_kokoro_sin_la_biblioteca_indica_como_instalarla(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    (tmp_path / "kokoro").mkdir()
    for n in motores_tts.Kokoro.ARCHIVOS:
        (tmp_path / "kokoro" / n).write_bytes(b"x")
    with pytest.raises(errores.BibliotecaNoInstalada, match="requirements-evaluacion"):
        motores_tts.Kokoro("ef_dora", carpeta=tmp_path).sintetizar("hola")


def test_crear_sintetizador_interpreta_la_configuracion(tmp_path):
    s = motores_tts.crear_sintetizador("piper:es_MX-ald-medium", carpeta=tmp_path)
    assert (s.motor, s.voz) == ("piper", "es_MX-ald-medium")
    assert [p.name for p in s.archivos()] == ["es_MX-ald-medium.onnx", "es_MX-ald-medium.onnx.json"]
    k = motores_tts.crear_sintetizador("kokoro:em_alex", carpeta=tmp_path)
    assert (k.motor, k.voz) == ("kokoro", "em_alex")
    assert {p.name for p in k.archivos()} == set(motores_tts.Kokoro.ARCHIVOS)
    for malo in ("piper", "xtts:voz", "", "kokoro:"):
        with pytest.raises(errores.ModeloDesconocido):
            motores_tts.crear_sintetizador(malo)


def test_lista_de_voces_valida_cada_configuracion():
    assert motores_tts.lista_de_voces("piper:es_MX-ald-medium, kokoro:ef_dora") == ["piper:es_MX-ald-medium",
                                                                                      "kokoro:ef_dora"]
    with pytest.raises(errores.ModeloDesconocido):
        motores_tts.lista_de_voces("piper:es_MX-ald-medium,otra:cosa")


def test_la_voz_actual_de_la_aplicacion_esta_entre_las_configuraciones():
    assert "piper:es_MX-claude-high" in motores_tts.CONFIGS_TTS
    assert {"kokoro:ef_dora", "kokoro:em_alex"} <= set(motores_tts.CONFIGS_TTS)


# ---------------------------------------------------------------- comparación

class SintetizadorFalso:
    """Un tono de 1 s por frase (a la frecuencia pedida); cuenta cargas y descargas."""

    def __init__(self, config, frecuencia=FS, falla=None):
        self.motor, self.voz = config.split(":")
        self.frecuencia, self.falla = frecuencia, falla
        self.eventos, self.textos = [], []

    def descargar(self):
        self.eventos.append("descargar")
        if self.falla:
            raise self.falla

    def cargar(self):
        self.eventos.append("cargar")

    def sintetizar(self, texto):
        self.textos.append(texto)
        n = self.frecuencia
        return audio.a_wav((0.3 * np.sin(2 * np.pi * 220 * np.arange(n) / n)).astype(np.float32), self.frecuencia)

    def archivos(self):
        return []


class AsrFalso:
    """Devuelve la referencia que corresponde al audio (según el orden de llamada) o una versión con un error."""

    dispositivo = "cpu"

    def __init__(self, referencias, error_en=()):
        self.referencias, self.error_en, self.llamadas = referencias, set(error_en), 0

    def transcribir(self, x, prompt=None):
        i = self.llamadas
        self.llamadas += 1
        return "xyz" if i in self.error_en else self.referencias[i % len(self.referencias)]


FRASES = [{"texto": "Hay 12 unidades.", "referencia": "Hay doce unidades."},
          {"texto": "Cuesta 3.500 pesos.", "referencia": "Cuesta tres mil quinientos pesos."},
          {"texto": "Hola", "referencia": "Hola"}]


def ejecutar(configs, fabrica=None, asr=None, frases=FRASES, **opciones):
    fabrica = fabrica or (lambda c: SintetizadorFalso(c, frecuencia=24000 if c.startswith("kokoro") else FS))
    opciones.setdefault("carpeta_muestras", None)
    return comparar_tts.ejecutar(frases, configs, fabrica, lambda cfg, disp: asr or AsrFalso([f["referencia"] for f in frases]),
                                 asr="small", dispositivo="cpu", **opciones)


def test_ejecutar_mide_cada_voz_y_su_inteligibilidad():
    resultado, filas, audios = ejecutar(["piper:a", "kokoro:b"])
    a, b = resultado["voces"]["piper:a"], resultado["voces"]["kokoro:b"]
    assert a["estado"] == "ok" and a["frecuencia_hz"] == FS and b["frecuencia_hz"] == 24000
    assert a["wer"] == 0.0 and a["cer"] == 0.0 and a["n_frases"] == 3
    assert a["rtf"] > 0 and a["latencia_media_s"] > 0 and a["duracion_media_s"] == pytest.approx(1.0)
    assert a["carga_s"] >= 0 and "tamano_mb" in a
    assert resultado["asr"] == "whisper:small:sin_prompt" and resultado["tipo"] == "tts" and "maquina" in resultado
    assert len(filas) == 6 and set(audios) == {"piper:a", "kokoro:b"}
    json.dumps(resultado)


def test_ejecutar_calienta_antes_de_medir_y_envia_el_texto_original():
    creados = []

    def fabrica(c):
        creados.append(SintetizadorFalso(c))
        return creados[-1]

    ejecutar(["piper:a"], fabrica=fabrica)
    s = creados[0]
    assert s.eventos == ["descargar", "cargar"]
    assert s.textos == [FRASES[0]["texto"]] + [f["texto"] for f in FRASES]    # la primera vez es el calentamiento


def test_ejecutar_el_wer_usa_la_referencia_con_numeros_en_palabras():
    asr = AsrFalso(["Hay doce unidades.", "Cuesta tres mil quinientos pesos.", "Hola"], error_en=[1])
    resultado, filas, _ = ejecutar(["piper:a"], asr=asr)
    v = resultado["voces"]["piper:a"]
    assert v["wer"] > 0 and any(f["hipotesis"] == "xyz" and f["wer"] == 1.0 for f in filas)


def test_ejecutar_una_voz_que_falla_no_detiene_a_las_demas():
    def fabrica(c):
        if c == "kokoro:b":
            raise errores.BibliotecaNoInstalada("Falta 'kokoro-onnx'. Instale con: pip install -r requirements-evaluacion.txt")
        if c == "piper:c":
            return SintetizadorFalso(c, falla=errores.ModeloNoDisponible("sin red"))
        return SintetizadorFalso(c)

    resultado, filas, _ = ejecutar(["piper:a", "kokoro:b", "piper:c"], fabrica=fabrica)
    v = resultado["voces"]
    assert v["piper:a"]["estado"] == "ok"
    assert v["kokoro:b"]["estado"] == "no instalado" and "requirements-evaluacion" in v["kokoro:b"]["detalle"]
    assert v["piper:c"]["estado"] == "no disponible" and "sin red" in v["piper:c"]["detalle"]
    assert {f["voz"] for f in filas} == {"piper:a"}


def test_ejecutar_sin_asr_conserva_la_velocidad_y_deja_el_motivo():
    def sin_asr(cfg, disp):
        raise errores.ModeloNoDisponible("sin modelo")

    resultado, _, _ = comparar_tts.ejecutar(FRASES, ["piper:a"], SintetizadorFalso, sin_asr, asr="medium", dispositivo="cpu")
    v = resultado["voces"]["piper:a"]
    assert v["rtf"] > 0 and v["wer"] is None
    assert resultado["asr_estado"]["estado"] == "no disponible"


def test_la_tabla_resumen_lista_las_voces():
    resultado, _, _ = ejecutar(["piper:a", "kokoro:b"])
    texto = comparar_tts.tabla_resumen(resultado)
    assert "piper:a" in texto and "kokoro:b" in texto and "WER" in texto and "RTF" in texto


def test_escribir_salidas(tmp_path):
    resultado, filas, _ = ejecutar(["piper:a"])
    ruta_json, ruta_csv = comparar_tts.escribir_salidas(resultado, filas, tmp_path / "evid", tmp_path / "res")
    assert json.loads(ruta_json.read_text(encoding="utf-8"))["tipo"] == "tts"
    with open(ruta_csv, encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 3


# ---------------------------------------------------------------- kit de MOS

def audios(voces, n=12):
    return {v: {i: audio.a_wav(np.full(1600, 0.1 * (k + 1), dtype=np.float32), 16000) for i in range(n)}
            for k, v in enumerate(voces)}


FRASES_LARGAS = [{"texto": f"Frase {i}", "referencia": f"Frase {i}"} for i in range(12)]


def test_kit_mos_exporta_diez_frases_por_voz_con_nombres_anonimos(tmp_path):
    clave = comparar_tts.exportar_kit_mos(audios(["piper:a", "kokoro:b"]), FRASES_LARGAS, tmp_path, semilla=1)
    wavs = sorted(p.name for p in tmp_path.glob("*.wav"))
    assert len(wavs) == 20 and all(re.fullmatch(r"muestra_\d{3}\.wav", n) for n in wavs)
    with open(tmp_path / "clave_oculta.csv", encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    assert len(filas) == 20 and {f["voz"] for f in filas} == {"piper:a", "kokoro:b"}
    por_voz = [sorted(f["frase_indice"] for f in filas if f["voz"] == v) for v in ("piper:a", "kokoro:b")]
    assert por_voz[0] == por_voz[1] and len(por_voz[0]) == 10                  # las mismas 10 frases en cada voz
    assert [f["muestra"] for f in filas] == sorted(f["muestra"] for f in filas)
    assert len(clave) == 20


def test_kit_mos_mezcla_las_voces_y_es_determinista(tmp_path):
    comparar_tts.exportar_kit_mos(audios(["piper:a", "kokoro:b"]), FRASES_LARGAS, tmp_path / "1", semilla=1)
    comparar_tts.exportar_kit_mos(audios(["piper:a", "kokoro:b"]), FRASES_LARGAS, tmp_path / "2", semilla=1)
    comparar_tts.exportar_kit_mos(audios(["piper:a", "kokoro:b"]), FRASES_LARGAS, tmp_path / "3", semilla=2)
    leer = lambda c: (tmp_path / c / "clave_oculta.csv").read_text(encoding="utf-8")
    assert leer("1") == leer("2") and leer("1") != leer("3")
    voces = [r.split(",")[1] for r in leer("1").splitlines()[1:]]
    assert voces != sorted(voces)                                # no quedan agrupadas por voz


def test_kit_mos_plantilla_y_limpieza_de_un_kit_anterior(tmp_path):
    (tmp_path / "muestra_999.wav").write_bytes(b"viejo")
    comparar_tts.exportar_kit_mos(audios(["piper:a"]), FRASES_LARGAS, tmp_path, semilla=1)
    assert not (tmp_path / "muestra_999.wav").exists()
    with open(tmp_path / "mos_plantilla.csv", encoding="utf-8", newline="") as f:
        lector = csv.DictReader(f)
        filas = list(lector)
    assert lector.fieldnames == ["oyente", "muestra", "puntaje"] and len(filas) == 10
    assert all(f["oyente"] == "" and f["puntaje"] == "" for f in filas)
    assert (tmp_path / "LEEME.txt").is_file()


def test_kit_mos_con_pocas_frases_usa_las_que_hay(tmp_path):
    comparar_tts.exportar_kit_mos(audios(["piper:a"], n=4), FRASES_LARGAS[:4], tmp_path, semilla=1)
    assert len(list(tmp_path.glob("*.wav"))) == 4


def test_ejecutar_exporta_el_kit_si_se_pide_la_carpeta(tmp_path):
    ejecutar(["piper:a"], carpeta_muestras=tmp_path / "kit")
    assert len(list((tmp_path / "kit").glob("muestra_*.wav"))) == 3


# ---------------------------------------------------------------- CLI

def test_parser_de_tts():
    a = cli.construir_parser().parse_args(["tts", "--asr", "small", "--limite", "5", "--dispositivo", "cpu"])
    assert (a.orden, a.asr, a.limite, a.dispositivo, a.semilla) == ("tts", "small", 5, "cpu", 42)
    assert a.voces is None
    assert cli.construir_parser().parse_args(["tts"]).asr == "medium"
    a = cli.construir_parser().parse_args(["tts", "--voces", "piper:es_MX-ald-medium,kokoro:ef_dora"])
    assert a.voces == ["piper:es_MX-ald-medium", "kokoro:ef_dora"]
    a = cli.construir_parser().parse_args(["tts", "--sin-kit"])
    assert a.sin_kit is True
