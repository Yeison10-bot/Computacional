"""Motores Vosk y Parakeet del registro, configuraciones de la comparación y el flujo de comparar_stt (todo con falsos)."""

import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.voz import config, errores, servicios, stt
from backend.app.voz.evaluacion import __main__ as cli
from backend.app.voz.evaluacion import comparar_stt, conjuntos, motores_stt

FS = 16000


# ---------------------------------------------------------------- Vosk

class ReconocedorVoskFalso:
    def __init__(self, texto):
        self.texto, self.recibido = texto, b""

    def AcceptWaveform(self, datos):
        self.recibido += datos
        return True

    def FinalResult(self):
        return json.dumps({"text": self.texto})


def vosk_falso(tmp_path, texto="cuantas latas quedan", **opciones):
    cargas = []

    def fabrica(ruta):
        cargas.append(ruta)
        return SimpleNamespace(ruta=ruta)

    reconocedores = []

    def reconocedor(modelo, frecuencia):
        reconocedores.append((modelo, frecuencia))
        r = ReconocedorVoskFalso(texto)
        reconocedores.append(r)
        return r

    opciones.setdefault("descargador", lambda destino: destino.mkdir(parents=True, exist_ok=True))
    motor = stt.Vosk("small-es-0.42", carpeta=tmp_path, fabrica=fabrica, fabrica_reconocedor=reconocedor, **opciones)
    return motor, cargas, reconocedores


def test_vosk_y_parakeet_estan_registrados():
    assert stt.MOTORES_STT["vosk"] is stt.Vosk and stt.MOTORES_STT["parakeet"] is stt.Parakeet
    assert stt.MOTORES_STT["faster-whisper"] is stt.FasterWhisper


def test_la_aplicacion_usa_parakeet_por_defecto_y_cada_motor_su_modelo(monkeypatch):
    monkeypatch.delenv("VOZ_STT_MOTOR", raising=False)
    monkeypatch.delenv("VOZ_STT_MODELO", raising=False)
    assert (config.stt_motor(), config.stt_modelo()) == ("parakeet", "tdt-0.6b-v3")
    monkeypatch.setenv("VOZ_STT_MOTOR", "faster-whisper")
    assert config.stt_modelo() == "small"
    monkeypatch.setenv("VOZ_STT_MODELO", "base")
    assert config.stt_modelo() == "base"


def test_vosk_transcribe_audio_en_enteros_de_16_bits(tmp_path):
    motor, cargas, reconocedores = vosk_falso(tmp_path)
    audio = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    assert motor.transcribir(audio) == "cuantas latas quedan"
    assert reconocedores[0][1] == 16000
    esperado = np.array([0, 16383, -16383, 32767], dtype="<i2").tobytes()
    assert reconocedores[1].recibido == esperado
    assert cargas == [tmp_path / "vosk" / "vosk-model-small-es-0.42"]


def test_vosk_carga_el_modelo_una_sola_vez(tmp_path):
    motor, cargas, _ = vosk_falso(tmp_path)
    motor.transcribir(np.zeros(100, np.float32))
    motor.transcribir(np.zeros(100, np.float32))
    assert len(cargas) == 1 and motor.cargado


def test_vosk_descarga_si_falta_y_se_permite(tmp_path):
    motor, _, _ = vosk_falso(tmp_path)
    assert not motor.ruta_modelo.exists()
    motor.transcribir(np.zeros(100, np.float32))
    assert motor.ruta_modelo.exists()


def test_vosk_sin_descarga_automatica_pide_el_comando(tmp_path):
    motor, _, _ = vosk_falso(tmp_path, descarga_automatica=False)
    with pytest.raises(errores.ModeloNoDisponible):
        motor.transcribir(np.zeros(100, np.float32))


def test_vosk_modelo_desconocido(tmp_path):
    with pytest.raises(errores.ModeloDesconocido):
        stt.Vosk("grande")


def test_vosk_sin_biblioteca_instalada_da_la_pista_de_pip(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vosk", None)  # import vosk -> ImportError
    motor = stt.Vosk("small-es-0.42", carpeta=tmp_path, descargador=lambda d: d.mkdir(parents=True))
    with pytest.raises(errores.BibliotecaNoInstalada) as e:
        motor.transcribir(np.zeros(100, np.float32))
    assert "requirements-evaluacion.txt" in str(e.value)
    assert isinstance(e.value, errores.ModeloNoDisponible)


# ---------------------------------------------------------------- Parakeet

class ModeloParakeetFalso:
    def __init__(self):
        self.llamadas = []

    def recognize(self, audio, sample_rate=16000):
        self.llamadas.append((audio, sample_rate))
        return "  dame una botella  "


def parakeet_falso(tmp_path, **opciones):
    cargas = []

    def fabrica(ruta, cuantizacion):
        cargas.append((ruta, cuantizacion))
        return modelo

    modelo = ModeloParakeetFalso()
    opciones.setdefault("descargador", lambda destino: destino.mkdir(parents=True, exist_ok=True))
    return stt.Parakeet("tdt-0.6b-v3", carpeta=tmp_path, fabrica=fabrica, **opciones), cargas, modelo


def test_parakeet_transcribe_y_limpia_el_texto(tmp_path):
    motor, cargas, modelo = parakeet_falso(tmp_path)
    audio = np.zeros(1600, np.float32)
    assert motor.transcribir(audio) == "dame una botella"
    assert modelo.llamadas[0][1] == 16000
    assert cargas == [(tmp_path / "parakeet" / "tdt-0.6b-v3", "int8")]
    assert motor.dispositivo == "cpu"


def test_parakeet_sin_descarga_automatica(tmp_path):
    motor, _, _ = parakeet_falso(tmp_path, descarga_automatica=False)
    with pytest.raises(errores.ModeloNoDisponible):
        motor.transcribir(np.zeros(100, np.float32))


def test_parakeet_sin_biblioteca_instalada(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx_asr", None)
    motor = stt.Parakeet("tdt-0.6b-v3", carpeta=tmp_path, descargador=lambda d: d.mkdir(parents=True))
    with pytest.raises(errores.BibliotecaNoInstalada):
        motor.transcribir(np.zeros(100, np.float32))


def test_servicios_pasa_descarga_automatica_a_los_motores_nuevos(monkeypatch):
    monkeypatch.setattr(servicios, "_motores_stt", {})
    monkeypatch.setenv("VOZ_STT_MOTOR", "vosk")
    monkeypatch.setenv("VOZ_STT_MODELO", "small-es-0.42")
    monkeypatch.setenv("VOZ_DESCARGA_AUTOMATICA", "false")
    assert servicios.stt().descarga_automatica is False


# ---------------------------------------------------------------- configuraciones

def test_crear_motor_interpreta_las_configuraciones(tmp_path):
    m = motores_stt.crear_motor("whisper:small", dispositivo="cpu", carpeta=tmp_path)
    assert isinstance(m, stt.FasterWhisper) and m.modelo == "small" and m.usar_prompt and m.dispositivo == "cpu"
    assert motores_stt.crear_motor("whisper:small:sin_prompt", dispositivo="cpu").usar_prompt is False
    assert motores_stt.crear_motor("whisper:turbo", dispositivo="cpu").modelo == "turbo"
    assert isinstance(motores_stt.crear_motor("vosk"), stt.Vosk)
    assert isinstance(motores_stt.crear_motor("parakeet"), stt.Parakeet)


@pytest.mark.parametrize("config_", ["whisper", "whisper:gigante", "whisper:small:raro", "otro", ""])
def test_crear_motor_rechaza_configuraciones_invalidas(config_):
    with pytest.raises(errores.ModeloDesconocido):
        motores_stt.crear_motor(config_)


def test_configuraciones_conocidas_incluyen_todas_las_del_spec():
    assert set(motores_stt.CONFIGS) >= {"whisper:tiny", "whisper:base", "whisper:small", "whisper:small:sin_prompt",
                                         "whisper:medium", "whisper:turbo", "parakeet", "vosk"}


def test_whisper_turbo_tiene_descarga_en_el_mapa_de_faster_whisper():
    from faster_whisper import utils
    assert "turbo" in utils._MODELS and "medium" in utils._MODELS


def test_tamano_del_modelo_en_disco(tmp_path):
    motor = stt.Vosk("small-es-0.42", carpeta=tmp_path)
    motor.ruta_modelo.mkdir(parents=True)
    (motor.ruta_modelo / "a.bin").write_bytes(b"x" * 1_048_576)
    (motor.ruta_modelo / "sub").mkdir()
    (motor.ruta_modelo / "sub" / "b.bin").write_bytes(b"x" * 1_048_576)
    assert motores_stt.tamano_mb(motor) == pytest.approx(2.0)


def test_whisper_descargar_usa_el_descargador(tmp_path):
    llamadas = []
    motor = stt.FasterWhisper("tiny", carpeta=tmp_path, descargador=lambda m, d: llamadas.append((m, d)))
    motor.descargar()
    assert llamadas == [("tiny", tmp_path / "whisper" / "tiny")]


# ---------------------------------------------------------------- comparar_stt

TEXTOS = {1: "cuántas latas quedan hoy", 2: "dame una botella de agua", 3: "cuánto cuesta el café", 4: "cuántas latas quedan hoy"}
INTENCIONES = {1: "existencias", 2: "ventas", 3: "precio", 4: "existencias"}


def muestra(i, condicion="limpio"):
    return conjuntos.Muestra(id=f"m{i}_{condicion}", hablante="ana", texto=TEXTOS[i], intencion=INTENCIONES[i],
                             audio=np.full(FS, i / 100, dtype=np.float32), condicion=condicion, segmentos_voz=None)


class DetectorTodo:
    nombre = "falso"

    def detectar(self, muestras):
        return [(0, len(muestras))] if len(muestras) else []


class DetectorNada:
    nombre = "nada"

    def detectar(self, muestras):
        return []


def clasificar_falso(texto):
    t = texto.lower()
    if "latas" in t:
        return {"intencion": "existencias"}
    if "cuesta" in t or "cuánto" in t:
        return {"intencion": "precio"}
    if "dame" in t:
        return {"intencion": "ventas"}
    return {"intencion": "desconocida"}


class MotorFalso:
    """Reconoce por el valor de la primera muestra; `texto` fuerza una respuesta fija."""

    dispositivo = "cpu"
    modelo = "falso"
    motor = "falso"
    cargado = True

    def __init__(self, texto=None, falla=False):
        self.texto, self.falla, self.llamadas = texto, falla, 0

    def transcribir(self, audio):
        self.llamadas += 1
        if self.falla:
            raise RuntimeError("fallo del motor")
        return TEXTOS[round(float(audio[0]) * 100)] if self.texto is None else self.texto

    def descargar(self):
        pass

    def _cargar(self):
        pass


PRODUCTOS = [{"id": 1, "categoria": "lata", "nombre": "Gaseosa en lata"},
             {"id": 2, "categoria": "botella", "nombre": "Agua / jugo embotellado"},
             {"id": 3, "categoria": "vaso", "nombre": "Café para llevar"}]


def ejecutar(motores, muestras=None, detector=None):
    muestras = muestras or [muestra(1), muestra(2), muestra(3, "snr10"), muestra(4, "snr10")]

    def fabrica(config_, dispositivo="auto"):
        m = motores[config_]
        if isinstance(m, Exception):
            raise m
        return m

    return comparar_stt.ejecutar(muestras, list(motores), detector or DetectorTodo(), clasificar=clasificar_falso,
                                 productos=PRODUCTOS, fabrica_motor=fabrica, tamano=lambda motor: 12.5,
                                 conjunto="sintetico", semilla=42, dispositivo="cpu")


def test_motor_perfecto_da_wer_cero_y_misma_intencion_que_la_referencia():
    r, filas = ejecutar({"whisper:small": MotorFalso()})
    c = r["configs"]["whisper:small"]
    assert c["estado"] == "ok"
    g = c["global"]
    assert g["wer"] == 0.0 and g["cer"] == 0.0 and g["n_clips"] == 4
    assert g["intencion_exactitud"] == g["intencion_exactitud_referencia"] == 1.0
    assert g["producto_exactitud"] == 1.0 and g["producto_n"] == 4
    assert c["tamano_mb"] == 12.5 and c["carga_s"] >= 0
    assert set(c["por_condicion"]) == {"limpio", "snr10"}
    assert c["por_condicion"]["snr10"]["n_clips"] == 2
    assert "por_conjunto" not in c                    # el sintético no trae conjunto de frases


def test_grabaciones_reales_se_resumen_por_conjunto_de_frases():
    muestras = [muestra(1), muestra(2), muestra(3)]
    for m, nombre in zip(muestras, ("prueba", "entrenamiento", "entrenamiento")):
        m.metadatos["conjunto"] = nombre
    r, filas = ejecutar({"whisper:small": MotorFalso()}, muestras=muestras)
    por = r["configs"]["whisper:small"]["por_conjunto"]
    assert por["prueba"]["n_clips"] == 1 and por["entrenamiento"]["n_clips"] == 2
    assert [f["conjunto"] for f in filas] == ["prueba", "entrenamiento", "entrenamiento"]


def test_motor_que_no_oye_nada_da_wer_uno_y_no_acierta_intenciones():
    r, _ = ejecutar({"vosk": MotorFalso(texto="")})
    g = r["configs"]["vosk"]["global"]
    assert g["wer"] == pytest.approx(1.0)
    assert g["intencion_exactitud"] == 0.0 and g["intencion_exactitud_referencia"] == 1.0
    assert g["recall_dominio"] == 0.0


def test_calentamiento_no_cuenta_en_los_tiempos():
    motor = MotorFalso()
    r, filas = ejecutar({"whisper:small": motor})
    assert motor.llamadas == 4 + 1                      # una de calentamiento
    assert len(filas) == 4


def test_sin_voz_detectada_no_se_llama_al_reconocedor_y_la_hipotesis_es_vacia():
    motor = MotorFalso()
    r, filas = ejecutar({"whisper:small": motor}, detector=DetectorNada())
    assert filas[0]["hipotesis"] == "" and r["configs"]["whisper:small"]["global"]["clips_sin_voz"] == 4


def test_un_motor_no_instalado_se_marca_y_los_demas_siguen():
    r, filas = ejecutar({"vosk": errores.BibliotecaNoInstalada("Falta vosk. pip install -r requirements-evaluacion.txt"),
                         "whisper:small": MotorFalso()})
    assert r["configs"]["vosk"]["estado"] == "no instalado"
    assert "pip install" in r["configs"]["vosk"]["detalle"]
    assert r["configs"]["whisper:small"]["estado"] == "ok"
    assert {f["config"] for f in filas} == {"whisper:small"}


def test_un_motor_que_falla_al_transcribir_se_marca_con_error():
    r, _ = ejecutar({"parakeet": MotorFalso(falla=True), "whisper:small": MotorFalso()})
    assert r["configs"]["parakeet"]["estado"] == "error"
    assert "fallo del motor" in r["configs"]["parakeet"]["detalle"]
    assert r["configs"]["whisper:small"]["estado"] == "ok"


def test_las_filas_del_detalle_tienen_las_columnas_del_spec():
    _, filas = ejecutar({"whisper:small": MotorFalso()})
    esperadas = {"config", "id", "condicion", "referencia", "hipotesis", "wer", "tiempo_s", "duracion_s",
                 "intencion_esperada", "intencion_predicha", "producto_ref", "producto_hip"}
    assert esperadas <= set(filas[0])
    assert filas[0]["intencion_predicha"] == "existencias" and filas[0]["producto_ref"] == "Gaseosa en lata"


def test_el_resultado_describe_la_maquina_y_el_conjunto():
    r, _ = ejecutar({"whisper:small": MotorFalso()})
    assert r["conjunto"] == "sintetico" and r["sintetico"] is True and r["semilla"] == 42
    assert {"procesador", "nucleos", "so", "dispositivo", "paquetes"} <= set(r["maquina"])
    assert r["n_muestras"] == 4
    json.dumps(r)                                          # serializable sin pasos extra


def test_las_grabaciones_no_se_marcan_como_sinteticas():
    r, _ = comparar_stt.ejecutar([muestra(1)], ["whisper:small"], DetectorTodo(), clasificar=clasificar_falso,
                                 productos=PRODUCTOS, fabrica_motor=lambda c, d="auto": MotorFalso(),
                                 tamano=lambda m: 1.0, conjunto="grabaciones", semilla=1, dispositivo="cpu")
    assert r["sintetico"] is False


def test_escribir_salidas_crea_json_y_csv(tmp_path):
    r, filas = ejecutar({"whisper:small": MotorFalso()})
    json_ruta, csv_ruta = comparar_stt.escribir_salidas(r, filas, "sintetico", tmp_path / "ev", tmp_path / "res")
    assert json.loads(json_ruta.read_text(encoding="utf-8"))["configs"]["whisper:small"]["estado"] == "ok"
    with open(csv_ruta, encoding="utf-8", newline="") as f:
        leidas = list(csv.DictReader(f))
    assert len(leidas) == 4 and leidas[0]["config"] == "whisper:small"
    assert json_ruta.name == "stt_sintetico.json" and csv_ruta.name == "stt_sintetico_detalle.csv"


def test_el_json_no_lleva_detalle_por_clip():
    r, _ = ejecutar({"whisper:small": MotorFalso()})
    assert "m1_limpio" not in json.dumps(r)


def test_tabla_resumen_lista_cada_config_con_su_estado():
    r, _ = ejecutar({"vosk": errores.BibliotecaNoInstalada("falta"), "whisper:small": MotorFalso()})
    texto = comparar_stt.tabla_resumen(r)
    assert "whisper:small" in texto and "vosk" in texto and "no instalado" in texto and "WER" in texto


def test_catalogo_de_productos_sale_de_crear_bd():
    productos = comparar_stt.cargar_catalogo()
    assert len(productos) == 5
    assert {"id", "categoria", "nombre"} <= set(productos[0])
    assert any(p["nombre"] == "Leche entera" for p in productos)


# ---------------------------------------------------------------- CLI

def test_parser_de_stt():
    a = cli.construir_parser().parse_args(["stt", "--conjunto", "sintetico", "--limite", "10",
                                           "--modelos", "whisper:tiny,vosk", "--dispositivo", "cpu"])
    assert (a.orden, a.conjunto, a.limite, a.dispositivo, a.semilla) == ("stt", "sintetico", 10, "cpu", 42)
    assert a.modelos == ["whisper:tiny", "vosk"]


def test_parser_modelos_por_defecto_son_todos():
    a = cli.construir_parser().parse_args(["stt"])
    assert a.modelos is None and a.conjunto == "grabaciones"


def test_conjunto_grabaciones_vacio_termina_sin_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VOZ_GRABACIONES_DIR", str(tmp_path / "voz"))
    assert cli.main(["stt", "--conjunto", "grabaciones"]) == 0
    assert "/grabaciones" in capsys.readouterr().out
