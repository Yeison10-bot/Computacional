"""Instancias compartidas de los motores de voz (una por motor y modelo), creadas bajo demanda.

Crear un motor es barato; sus modelos se cargan en la primera transcripción o síntesis. El router usa estas
funciones a través del módulo (servicios.stt(...)) para que las pruebas puedan sustituirlas por motores falsos.
"""

import threading

from . import config, stt as modulo_stt, tts as modulo_tts
from .vad import DetectorSilero

_cerrojo = threading.Lock()
_motores_stt: dict = {}
_motores_tts: dict = {}
_detector = None


def stt(modelo=None):
    motor = config.stt_motor()
    modelo = modelo or config.stt_modelo()
    with _cerrojo:
        if (motor, modelo) not in _motores_stt:
            opciones = {}
            if motor == "faster-whisper":
                opciones = dict(dispositivo=config.stt_dispositivo(), usar_prompt=config.stt_usar_prompt(),
                                descarga_automatica=config.descarga_automatica())
            else:
                opciones = dict(descarga_automatica=config.descarga_automatica())
            _motores_stt[(motor, modelo)] = modulo_stt.crear_stt(motor, modelo, **opciones)
        return _motores_stt[(motor, modelo)]


def tts():
    motor, voz = config.tts_motor(), config.tts_voz()
    with _cerrojo:
        if (motor, voz) not in _motores_tts:
            opciones = dict(descarga_automatica=config.descarga_automatica()) if motor == "piper" else {}
            _motores_tts[(motor, voz)] = modulo_tts.crear_tts(motor, voz, **opciones)
        return _motores_tts[(motor, voz)]


def vad():
    global _detector
    with _cerrojo:
        if _detector is None:
            _detector = DetectorSilero()
        return _detector


def info() -> dict:
    """Estado de los motores activos según el .env, sin cargar ningún modelo."""
    reconocedor, sintetizador, detector = stt(), tts(), vad()
    return {
        "stt": {"motor": reconocedor.motor, "modelo": reconocedor.modelo,
                "dispositivo": reconocedor.dispositivo, "cargado": reconocedor.cargado},
        "tts": {"motor": sintetizador.motor, "voz": sintetizador.voz, "cargado": sintetizador.cargado},
        "vad": {"motor": detector.nombre, "cargado": detector.cargado},
    }
