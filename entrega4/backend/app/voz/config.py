"""Configuración de los servicios de voz, leída del .env de la raíz (ver .env.example).

Se lee en cada llamada (no al importar) para poder cambiarla en las pruebas sin recargar módulos.
"""

import os
from pathlib import Path

from ..config import DATOS, RAIZ  # importar config.py también carga el archivo .env


def _texto(clave, defecto):
    return (os.getenv(clave) or "").strip() or defecto


def _booleano(clave, defecto):
    valor = (os.getenv(clave) or "").strip().lower()
    return defecto if not valor else valor in ("1", "true", "si", "sí", "yes")


def carpeta_modelos() -> Path:
    return Path(_texto("VOZ_MODELOS_DIR", str(RAIZ / "modelos_voz")))


def carpeta_grabaciones() -> Path:
    return Path(_texto("VOZ_GRABACIONES_DIR", str(DATOS / "voz")))


def stt_motor() -> str:
    return _texto("VOZ_STT_MOTOR", "faster-whisper")


def stt_modelo() -> str:
    # "small" (~460 MB) con int8 en CPU es el punto medio entre exactitud en español y tiempo de respuesta.
    return _texto("VOZ_STT_MODELO", "small")


def stt_dispositivo() -> str:
    return _texto("VOZ_STT_DISPOSITIVO", "auto").lower()  # auto | cpu | cuda


def stt_usar_prompt() -> bool:
    return _booleano("VOZ_STT_PROMPT", True)


def tts_motor() -> str:
    return _texto("VOZ_TTS_MOTOR", "piper")


def tts_voz() -> str:
    return _texto("VOZ_TTS_VOZ", "es_MX-claude-high")


def descarga_automatica() -> bool:
    """Si es verdadero, un modelo que falta se descarga la primera vez que se usa."""
    return _booleano("VOZ_DESCARGA_AUTOMATICA", True)


def duracion_maxima_s() -> float:
    return float(_texto("VOZ_AUDIO_MAX_S", "30"))


def subida_maxima_bytes() -> int:
    return int(float(_texto("VOZ_SUBIDA_MAX_MB", "10")) * 1024 * 1024)
