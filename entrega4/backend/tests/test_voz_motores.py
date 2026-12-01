"""Registros de motores STT/TTS y carga perezosa; los modelos reales se sustituyen por fábricas falsas."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.voz import errores, servicios, stt, tts

AUDIO = np.zeros(16000, dtype=np.float32)


class ModeloWhisperFalso:
    def __init__(self, texto=" hola mundo ", falla_con=None):
        self.texto, self.falla_con, self.llamadas = texto, falla_con, []

    def transcribe(self, audio, **opciones):
        self.llamadas.append(opciones)
        if self.falla_con:
            raise self.falla_con
        return iter([SimpleNamespace(text=self.texto)]), SimpleNamespace(language="es")


def motor_con(modelo_falso=None, **opciones):
    cargas = []

    def fabrica(ruta, dispositivo, tipo):
        cargas.append((ruta, dispositivo, tipo))
        time.sleep(0.05)
        return modelo_falso or ModeloWhisperFalso()

    opciones.setdefault("descargador", lambda tam, destino: None)
    motor = stt.FasterWhisper("small", fabrica=fabrica, **opciones)
    return motor, cargas


def test_registro_stt_contiene_faster_whisper():
    assert "faster-whisper" in stt.MOTORES_STT
    assert stt.MOTORES_STT["faster-whisper"] is stt.FasterWhisper


def test_registro_permite_agregar_motores():
    @stt.registrar_stt("de-prueba")
    class Otro(stt.MotorSTT):
        MODELOS = ("m1",)

        def _cargar(self): ...
        def transcribir(self, audio): return "x"

    try:
        assert stt.crear_stt("de-prueba", "m1").modelo == "m1"
    finally:
        stt.MOTORES_STT.pop("de-prueba")


def test_motor_desconocido_y_modelo_desconocido():
    with pytest.raises(errores.ModeloDesconocido):
        stt.crear_stt("no-existe", "small")
    with pytest.raises(errores.ModeloDesconocido):
        stt.crear_stt("faster-whisper", "../../etc")


def test_carga_perezosa_y_una_sola_vez_con_hilos():
    motor, cargas = motor_con()
    assert motor.cargado is False and cargas == []
    hilos = [threading.Thread(target=motor.transcribir, args=(AUDIO,)) for _ in range(5)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert len(cargas) == 1 and motor.cargado is True


def test_transcribir_une_segmentos_y_pide_espanol():
    modelo = ModeloWhisperFalso()
    motor, _ = motor_con(modelo)
    assert motor.transcribir(AUDIO) == "hola mundo"
    opciones = modelo.llamadas[0]
    assert opciones["language"] == "es" and opciones["vad_filter"] is False


def test_prompt_inicial_configurable():
    con, sin = ModeloWhisperFalso(), ModeloWhisperFalso()
    motor_con(con, usar_prompt=True)[0].transcribir(AUDIO)
    motor_con(sin, usar_prompt=False)[0].transcribir(AUDIO)
    assert con.llamadas[0]["initial_prompt"] == stt.PROMPT_VOCABULARIO
    assert sin.llamadas[0]["initial_prompt"] is None


def test_prompt_estatico_habla_del_catalogo_real():
    for palabra in ("avena", "Crakeña", "Ducales", "leche", "Cuca"):
        assert palabra in stt.PROMPT_VOCABULARIO
    for vieja in ("botella", "gaseosa", "café", "snack", "fruta"):
        assert vieja not in stt.PROMPT_VOCABULARIO


def test_prompt_con_los_nombres_dados():
    prompt = stt.prompt_vocabulario(["Avena original", "Leche entera", "Galleta Cuca"])
    assert "Avena original, Leche entera y Galleta Cuca" in prompt
    assert "Existencias" in prompt
    assert "Leche entera" in stt.prompt_vocabulario(["Leche entera"])


def test_prompt_sin_nombres_es_el_estatico():
    assert stt.prompt_vocabulario([]) == stt.PROMPT_VOCABULARIO
    assert stt.prompt_vocabulario(["", "  "]) == stt.PROMPT_VOCABULARIO


def test_prompt_por_llamada_reemplaza_al_estatico():
    modelo = ModeloWhisperFalso()
    motor_con(modelo)[0].transcribir(AUDIO, prompt="Inventario: yogur.")
    assert modelo.llamadas[0]["initial_prompt"] == "Inventario: yogur."


def test_prompt_por_llamada_se_ignora_si_el_motor_no_usa_prompt():
    modelo = ModeloWhisperFalso()
    motor_con(modelo, usar_prompt=False)[0].transcribir(AUDIO, prompt="Inventario: yogur.")
    assert modelo.llamadas[0]["initial_prompt"] is None


def test_dispositivo_y_tipo_de_calculo():
    motor, cargas = motor_con(dispositivo="cpu")
    motor.transcribir(AUDIO)
    assert cargas[0][1:] == ("cpu", "int8") and motor.dispositivo == "cpu"
    motor, cargas = motor_con(dispositivo="cuda")
    motor.transcribir(AUDIO)
    assert cargas[0][1:] == ("cuda", "float16")


def test_auto_elige_cuda_solo_si_hay(monkeypatch):
    monkeypatch.setattr(stt, "hay_cuda", lambda: True)
    assert stt.FasterWhisper("small", dispositivo="auto").dispositivo == "cuda"
    monkeypatch.setattr(stt, "hay_cuda", lambda: False)
    assert stt.FasterWhisper("small", dispositivo="auto").dispositivo == "cpu"


def test_auto_con_cuda_defectuosa_vuelve_a_cpu(monkeypatch):
    monkeypatch.setattr(stt, "hay_cuda", lambda: True)
    cargas = []

    def fabrica(ruta, dispositivo, tipo):
        cargas.append(dispositivo)
        return ModeloWhisperFalso(falla_con=RuntimeError("cublas64_12.dll not found")) if dispositivo == "cuda" \
            else ModeloWhisperFalso()

    motor = stt.FasterWhisper("small", dispositivo="auto", fabrica=fabrica, descargador=lambda t, d: None)
    assert motor.transcribir(AUDIO) == "hola mundo"
    assert cargas == ["cuda", "cpu"] and motor.dispositivo == "cpu"


def test_cuda_explicita_no_oculta_el_error(monkeypatch):
    motor = stt.FasterWhisper("small", dispositivo="cuda", descargador=lambda t, d: None,
                              fabrica=lambda *a: ModeloWhisperFalso(falla_con=RuntimeError("sin cuda")))
    with pytest.raises(RuntimeError):
        motor.transcribir(AUDIO)


def test_sin_modelo_local_y_sin_descarga_automatica(tmp_path):
    motor = stt.FasterWhisper("small", carpeta=tmp_path, descarga_automatica=False, fabrica=lambda *a: None)
    with pytest.raises(errores.ModeloNoDisponible):
        motor.transcribir(AUDIO)


def test_descarga_automatica_si_falta(tmp_path):
    descargas = []
    motor = stt.FasterWhisper("small", carpeta=tmp_path, descarga_automatica=True,
                              descargador=lambda tam, destino: descargas.append((tam, destino)),
                              fabrica=lambda *a: ModeloWhisperFalso())
    motor.transcribir(AUDIO)
    assert descargas == [("small", tmp_path / "whisper" / "small")]


def test_modelo_local_presente_no_descarga(tmp_path):
    (tmp_path / "whisper" / "small").mkdir(parents=True)
    (tmp_path / "whisper" / "small" / "model.bin").write_bytes(b"x")
    descargas = []
    motor = stt.FasterWhisper("small", carpeta=tmp_path, descargador=lambda *a: descargas.append(a),
                              fabrica=lambda *a: ModeloWhisperFalso())
    motor.transcribir(AUDIO)
    assert descargas == []


# ---- TTS ----

def test_registro_tts_contiene_piper():
    assert tts.MOTORES_TTS["piper"] is tts.Piper


def test_piper_voz_desconocida_y_sin_archivos(tmp_path):
    with pytest.raises(errores.ModeloDesconocido):
        tts.crear_tts("piper", "../mala")
    motor = tts.Piper("es_MX-claude-high", carpeta=tmp_path, descarga_automatica=False)
    with pytest.raises(errores.ModeloNoDisponible):
        motor.sintetizar("hola")


def test_piper_sintetiza_wav_con_voz_falsa(tmp_path):
    class VozFalsa:
        def synthesize_wav(self, texto, archivo_wav):
            archivo_wav.setnchannels(1)
            archivo_wav.setsampwidth(2)
            archivo_wav.setframerate(22050)
            archivo_wav.writeframes(b"\x00\x01" * 2205)

    motor = tts.Piper("es_MX-claude-high", carpeta=tmp_path, descarga_automatica=False,
                      fabrica=lambda onnx, json: VozFalsa(), existe=lambda ruta: True)
    assert motor.cargado is False
    datos = motor.sintetizar("hola")
    assert datos[:4] == b"RIFF" and motor.cargado is True


# ---- servicios (singletons y estado sin cargar) ----

def test_info_no_carga_modelos():
    info = servicios.info()
    assert set(info) == {"stt", "tts", "vad"}
    assert info["stt"]["dispositivo"] in ("cpu", "cuda")
    assert set(info["stt"]) == {"motor", "modelo", "dispositivo", "cargado"}
    assert set(info["tts"]) == {"motor", "voz", "cargado"}
    assert set(info["vad"]) == {"motor", "cargado"}


def test_servicio_reutiliza_la_misma_instancia(monkeypatch):
    monkeypatch.setenv("VOZ_STT_MOTOR", "faster-whisper")   # tiny y base son tamaños de Whisper
    assert servicios.stt("tiny") is servicios.stt("tiny")
    assert servicios.stt("tiny") is not servicios.stt("base")
    assert servicios.tts() is servicios.tts()
    assert servicios.vad() is servicios.vad()


def test_servicio_modelo_desconocido():
    with pytest.raises(errores.ModeloDesconocido):
        servicios.stt("gigante-inexistente")
