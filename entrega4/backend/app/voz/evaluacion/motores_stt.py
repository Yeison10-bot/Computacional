"""Configuraciones de reconocimiento de voz que se comparan, y cómo crear el motor de cada una.

Una configuración es un texto corto: "whisper:small", "whisper:small:sin_prompt" (Whisper sin el vocabulario
del dominio como guía), "parakeet" o "vosk". Otros subcomandos (tts, vad) reutilizan crear_motor() cuando
necesitan un reconocedor fijo.
"""

from pathlib import Path

from .. import errores, stt

CONFIGS = ("whisper:tiny", "whisper:base", "whisper:small", "whisper:small:sin_prompt", "whisper:medium",
           "whisper:turbo", "parakeet", "vosk")
SIN_PROMPT = "sin_prompt"


def crear_motor(configuracion: str, dispositivo: str = "auto", carpeta=None):
    """Motor STT de una configuración; ModeloDesconocido si el texto no corresponde a ninguna."""
    partes = (configuracion or "").split(":")
    nombre = partes[0]
    if nombre == "whisper" and len(partes) in (2, 3):
        if len(partes) == 3 and partes[2] != SIN_PROMPT:
            raise errores.ModeloDesconocido(f"Opción desconocida en {configuracion!r}: use '{SIN_PROMPT}'.")
        return stt.FasterWhisper(partes[1], dispositivo=dispositivo, usar_prompt=len(partes) == 2, carpeta=carpeta)
    if configuracion == "vosk":
        return stt.Vosk(stt.Vosk.MODELOS[0], carpeta=carpeta)
    if configuracion == "parakeet":
        return stt.Parakeet(stt.Parakeet.MODELOS[0], carpeta=carpeta)
    raise errores.ModeloDesconocido(f"Configuración desconocida: {configuracion!r}. Disponibles: {list(CONFIGS)}")


def tamano_mb(motor) -> float | None:
    """Tamaño en disco de los archivos del modelo (MiB), o None si todavía no están descargados."""
    ruta = Path(motor.ruta_modelo)
    if not ruta.exists():
        return None
    return sum(f.stat().st_size for f in ruta.rglob("*") if f.is_file()) / (1024 * 1024)


def lista_de_modelos(texto: str) -> list:
    """Convierte "whisper:tiny,vosk" en una lista, validando cada configuración."""
    configs = [c.strip() for c in texto.split(",") if c.strip()]
    for c in configs:
        crear_motor(c)  # solo valida el nombre: crear un motor no carga ningún modelo
    return configs
