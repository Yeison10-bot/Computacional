"""Síntesis de voz (TTS): registro de motores y el primer motor, Piper.

Para añadir otro motor se hereda de MotorTTS, se implementa sintetizar(texto) -> bytes WAV y se registra con
@registrar_tts("nombre"); el motor y la voz activos se eligen en el .env.

Voz por defecto: es_MX-claude-high (español de México, calidad "high", ~63 MB). Se eligió porque el público
es latinoamericano (Colombia), es la única voz mexicana de calidad alta de Piper y su acento neutro se
entiende bien; en una CPU genera varios segundos de audio por segundo de cómputo. Alternativas
cercanas: es_MX-ald-medium (más ligera) y es_AR-daniela-high (rioplatense).
"""

import io
import re
import threading
import wave
from pathlib import Path

from . import config, errores

MOTORES_TTS: dict = {}
NOMBRE_VOZ_PIPER = re.compile(r"^[a-z]{2}_[A-Z]{2}-[a-zA-Z0-9_]+-[a-z_]+$")  # p. ej. es_MX-claude-high


def registrar_tts(nombre: str):
    def decorador(clase):
        clase.MOTOR = nombre
        MOTORES_TTS[nombre] = clase
        return clase
    return decorador


def crear_tts(motor: str, voz: str, **opciones):
    if motor not in MOTORES_TTS:
        raise errores.ModeloDesconocido(f"Motor de síntesis desconocido: {motor!r}. Disponibles: {sorted(MOTORES_TTS)}")
    return MOTORES_TTS[motor](voz, **opciones)


class MotorTTS:
    MOTOR = ""

    def __init__(self, voz: str, **_opciones):
        self.voz = voz
        self._cargado = False

    @property
    def motor(self) -> str:
        return self.MOTOR

    @property
    def cargado(self) -> bool:
        return self._cargado

    def sintetizar(self, texto: str) -> bytes:
        raise NotImplementedError


def _descargar_voz_piper(voz: str, destino: Path):
    from piper.download_voices import download_voice
    destino.mkdir(parents=True, exist_ok=True)
    download_voice(voz, destino)


def _fabrica_piper(ruta_onnx, ruta_json):
    from piper import PiperVoice
    return PiperVoice.load(ruta_onnx, config_path=ruta_json, use_cuda=False)


@registrar_tts("piper")
class Piper(MotorTTS):
    def __init__(self, voz, carpeta=None, descarga_automatica=True, fabrica=None, existe=None, descargador=None):
        if not NOMBRE_VOZ_PIPER.match(voz):
            raise errores.ModeloDesconocido(f"Nombre de voz de Piper no válido: {voz!r} (ejemplo: es_MX-claude-high)")
        super().__init__(voz)
        self.carpeta = Path(carpeta) if carpeta else config.carpeta_modelos()
        self.descarga_automatica = descarga_automatica
        self._fabrica = fabrica or _fabrica_piper
        self._existe = existe or (lambda ruta: Path(ruta).exists())
        self._descargador = descargador or _descargar_voz_piper
        self._voz = None
        self._cerrojo = threading.Lock()

    def _rutas(self):
        base = self.carpeta / "piper"
        return base / f"{self.voz}.onnx", base / f"{self.voz}.onnx.json"

    def _cargar(self):
        if self._voz is not None:
            return
        onnx, json = self._rutas()
        if not (self._existe(onnx) and self._existe(json)):
            if not self.descarga_automatica:
                raise errores.ModeloNoDisponible(
                    f"Falta la voz de Piper '{self.voz}' en {onnx.parent}. "
                    "Ejecute: python -m backend.app.voz.descargar_modelos")
            try:
                self._descargador(self.voz, onnx.parent)
            except Exception as e:
                raise errores.ModeloNoDisponible(f"No se pudo descargar la voz de Piper '{self.voz}': {e}") from e
        self._voz = self._fabrica(onnx, json)
        self._cargado = True

    def sintetizar(self, texto: str) -> bytes:
        with self._cerrojo:  # carga única y una síntesis a la vez (ONNX Runtime comparte estado por sesión)
            self._cargar()
            salida = io.BytesIO()
            with wave.open(salida, "wb") as w:
                self._voz.synthesize_wav(texto, w)
            return salida.getvalue()
