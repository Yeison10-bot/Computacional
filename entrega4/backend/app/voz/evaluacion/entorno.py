"""Datos de la máquina y de las bibliotecas que se guardan en cada JSON de resultados.

Los tiempos (RTF, latencia) solo se pueden comparar entre ejecuciones si se sabe en qué equipo se midieron.
"""

import os
import platform
import subprocess
from importlib import metadata

PAQUETES = ("faster-whisper", "ctranslate2", "onnxruntime", "onnx-asr", "vosk", "piper-tts", "kokoro-onnx",
            "jiwer", "numpy")


def _version(paquete: str):
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return None


def _nombre_gpu():
    """Nombre de la tarjeta NVIDIA según nvidia-smi, o None si no hay."""
    try:
        salida = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=5)
        return salida.stdout.strip().splitlines()[0] if salida.returncode == 0 and salida.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def info_maquina(dispositivo: str) -> dict:
    return {
        "procesador": platform.processor(),
        "nucleos": os.cpu_count(),
        "so": platform.platform(),
        "python": platform.python_version(),
        "gpu": _nombre_gpu(),
        "dispositivo": dispositivo,
        "paquetes": {p: _version(p) for p in PAQUETES},
    }
