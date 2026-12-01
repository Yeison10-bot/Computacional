"""Descarga previa de los modelos de voz, para usar la aplicación sin conexión (o empaquetarla).

Uso, desde la raíz del proyecto:
    .venv\\Scripts\\python.exe -m backend.app.voz.descargar_modelos
    .venv\\Scripts\\python.exe -m backend.app.voz.descargar_modelos --whisper small base --voz es_MX-claude-high

Sin argumentos descarga el reconocedor (Parakeet o Whisper, según VOZ_STT_MOTOR) y la voz Piper configurados en
el .env. Los archivos quedan en modelos_voz/ (o VOZ_MODELOS_DIR); lo que ya está descargado no se vuelve a bajar.
El detector de voz (Silero VAD) viaja dentro del paquete faster-whisper y no necesita descarga.
"""

import argparse
import sys

from . import config, errores
from .stt import MOTORES_STT, Parakeet, _descargar_parakeet, _descargar_whisper
from .tts import NOMBRE_VOZ_PIPER, _descargar_voz_piper


def descargar(modelos_whisper, voces_piper, carpeta=None, descargar_whisper=_descargar_whisper,
              descargar_voz=_descargar_voz_piper, parakeet=False, descargar_parakeet=_descargar_parakeet) -> dict:
    """Descarga los modelos que falten; devuelve {"whisper/small": "descargado" | "ya estaba", ...}."""
    carpeta = carpeta or config.carpeta_modelos()
    permitidos = MOTORES_STT["faster-whisper"].MODELOS
    for m in modelos_whisper:  # se valida todo antes de bajar nada
        if m not in permitidos:
            raise errores.ModeloDesconocido(f"Modelo Whisper desconocido: {m!r}. Disponibles: {list(permitidos)}")
    for v in voces_piper:
        if not NOMBRE_VOZ_PIPER.match(v):
            raise errores.ModeloDesconocido(f"Nombre de voz de Piper no válido: {v!r} (ejemplo: es_MX-claude-high)")

    resumen = {}
    if parakeet:
        motor = Parakeet(Parakeet.MODELOS[0], carpeta=carpeta)
        clave = f"parakeet/{motor.modelo}"
        if motor.descargado():
            resumen[clave] = "ya estaba"
        else:
            descargar_parakeet(motor.ruta_modelo)
            resumen[clave] = "descargado"
    for m in modelos_whisper:
        destino = carpeta / "whisper" / m
        if (destino / "model.bin").exists():
            resumen[f"whisper/{m}"] = "ya estaba"
        else:
            descargar_whisper(m, destino)
            resumen[f"whisper/{m}"] = "descargado"
    for v in voces_piper:
        destino = carpeta / "piper"
        if (destino / f"{v}.onnx").exists() and (destino / f"{v}.onnx.json").exists():
            resumen[f"piper/{v}"] = "ya estaba"
        else:
            descargar_voz(v, destino)
            resumen[f"piper/{v}"] = "descargado"
    return resumen


def main(argumentos=None) -> int:
    motor = config.stt_motor()
    analizador = argparse.ArgumentParser(description="Descarga los modelos de voz a modelos_voz/.")
    analizador.add_argument("--parakeet", action=argparse.BooleanOptionalAction, default=motor == "parakeet",
                            help="descargar Parakeet-TDT-0.6B-v3 (por defecto, si es el motor configurado)")
    analizador.add_argument("--whisper", nargs="*", default=[config.stt_modelo()] if motor == "faster-whisper" else [],
                            help="tamaños de Whisper (tiny, base, small, medium, large-v3, turbo)")
    analizador.add_argument("--voz", nargs="*", default=[config.tts_voz()], help="voces de Piper, p. ej. es_MX-claude-high")
    datos = analizador.parse_args(argumentos)
    try:
        resumen = descargar(datos.whisper, datos.voz, parakeet=datos.parakeet)
    except errores.ModeloDesconocido as e:
        print(f"Error: {e}")
        return 2
    except Exception as e:  # sin conexión, disco lleno, falta onnx-asr, etc.
        print(f"No se pudo descargar: {e}")
        return 1
    for nombre, estado in resumen.items():
        print(f"  {nombre}: {estado}")
    print(f"Modelos en {config.carpeta_modelos()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
