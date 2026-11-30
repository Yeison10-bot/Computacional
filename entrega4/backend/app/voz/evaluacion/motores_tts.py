"""Voces de síntesis que se comparan y cómo crear el sintetizador de cada una.

Una configuración es un texto corto "motor:voz": "piper:es_MX-claude-high" (la voz actual de la aplicación),
"piper:es_MX-ald-medium", "kokoro:ef_dora"... Piper reutiliza el motor de la aplicación (backend/app/voz/tts.py).
Kokoro-82M es opcional (kokoro-onnx, ver requirements-evaluacion.txt): su modelo ONNX y sus voces se bajan a
modelos_voz/kokoro/ la primera vez.
"""

import threading
import urllib.request
from pathlib import Path

import numpy as np

from .. import audio, config, errores, stt, tts

CONFIGS_TTS = ("piper:es_MX-claude-high", "piper:es_MX-ald-medium", "piper:es_ES-davefx-medium",
               "piper:es_AR-daniela-high", "kokoro:ef_dora", "kokoro:em_alex")

URL_KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/{archivo}"
IDIOMA_KOKORO = "es"


class Kokoro(tts.MotorTTS):
    """Kokoro-82M con ONNX Runtime (kokoro-onnx). Usa el modelo cuantizado a int8 (~92 MB): rinde mejor en CPU.

    Genera audio a 24 kHz. Las voces en español son ef_dora (mujer) y em_alex (hombre).
    """

    MOTOR = "kokoro"
    ARCHIVOS = ("kokoro-v1.0.int8.onnx", "voices-v1.0.bin")
    VOCES = ("ef_dora", "em_alex", "em_santa")

    def __init__(self, voz, carpeta=None, descarga_automatica=True, fabrica=None, descargador=None, **_opciones):
        if voz not in self.VOCES:
            raise errores.ModeloDesconocido(f"Voz de Kokoro desconocida: {voz!r}. Disponibles en español: {list(self.VOCES)}")
        super().__init__(voz)
        self.carpeta = Path(carpeta) if carpeta else config.carpeta_modelos()
        self.descarga_automatica = descarga_automatica
        self._fabrica = fabrica or self._fabrica_real
        self._descargador = descargador or self._descargar_real
        self._modelo = None
        self._cerrojo = threading.Lock()

    @property
    def ruta_modelo(self) -> Path:
        return self.carpeta / "kokoro"

    def archivos(self) -> list:
        return [self.ruta_modelo / n for n in self.ARCHIVOS]

    @staticmethod
    def _descargar_real(destino: Path):
        destino.mkdir(parents=True, exist_ok=True)
        for nombre in Kokoro.ARCHIVOS:
            temporal = destino / f"{nombre}.tmp"
            try:
                urllib.request.urlretrieve(URL_KOKORO.format(archivo=nombre), temporal)
                temporal.replace(destino / nombre)
            finally:
                temporal.unlink(missing_ok=True)

    @staticmethod
    def _fabrica_real(ruta_modelo, ruta_voces):
        try:
            from kokoro_onnx import Kokoro as Modelo
        except ImportError as e:
            raise errores.BibliotecaNoInstalada(f"Falta la biblioteca 'kokoro-onnx'. {stt.PISTA_INSTALACION}") from e
        return Modelo(str(ruta_modelo), str(ruta_voces))

    def descargar(self):
        if all(a.is_file() for a in self.archivos()):
            return
        if not self.descarga_automatica:
            raise errores.ModeloNoDisponible(f"Faltan los archivos de Kokoro en {self.ruta_modelo}: {list(self.ARCHIVOS)}.")
        try:
            self._descargador(self.ruta_modelo)
        except Exception as e:
            raise errores.ModeloNoDisponible(f"No se pudo descargar Kokoro: {e}") from e

    def _cargar(self):
        if self._modelo is not None:
            return
        self.descargar()
        modelo, voces = self.archivos()
        self._modelo = self._fabrica(modelo, voces)
        self._cargado = True

    def sintetizar(self, texto: str) -> bytes:
        with self._cerrojo:
            self._cargar()
            muestras, frecuencia = self._modelo.create(texto, voice=self.voz, speed=1.0, lang=IDIOMA_KOKORO)
            return audio.a_wav(np.asarray(muestras, dtype=np.float32), frecuencia)


class Sintetizador:
    """Interfaz uniforme para medir cualquier motor: descargar, cargar (se mide aparte), sintetizar, archivos."""

    def __init__(self, motor):
        self._motor = motor
        self.motor, self.voz = motor.MOTOR, motor.voz

    def descargar(self):
        if isinstance(self._motor, tts.Piper):
            onnx, json = self._motor._rutas()
            if not (onnx.exists() and json.exists()):
                self._motor._descargador(self.voz, onnx.parent)
        else:
            self._motor.descargar()

    def cargar(self):
        self._motor._cargar()

    def sintetizar(self, texto: str) -> bytes:
        return self._motor.sintetizar(texto)

    def archivos(self) -> list:
        return list(self._motor._rutas()) if isinstance(self._motor, tts.Piper) else self._motor.archivos()


def crear_sintetizador(configuracion: str, carpeta=None) -> Sintetizador:
    """Sintetizador de una configuración "motor:voz"; ModeloDesconocido si no corresponde a ninguna."""
    motor, _, voz = (configuracion or "").partition(":")
    if not voz or motor not in ("piper", "kokoro"):
        raise errores.ModeloDesconocido(
            f"Configuración de voz desconocida: {configuracion!r}. Use 'motor:voz', por ejemplo {list(CONFIGS_TTS)}")
    if motor == "piper":
        return Sintetizador(tts.crear_tts("piper", voz, carpeta=carpeta, descarga_automatica=True))
    return Sintetizador(Kokoro(voz, carpeta=carpeta))


def tamano_mb(sintetizador) -> float | None:
    """Tamaño en disco de los archivos de la voz (MiB), o None si todavía no están descargados."""
    archivos = sintetizador.archivos()
    if not archivos or not all(Path(a).is_file() for a in archivos):
        return None
    return sum(Path(a).stat().st_size for a in archivos) / (1024 * 1024)


def lista_de_voces(texto: str) -> list:
    """Convierte "piper:es_MX-ald-medium,kokoro:ef_dora" en una lista, validando cada configuración."""
    configs = [c.strip() for c in texto.split(",") if c.strip()]
    for c in configs:
        crear_sintetizador(c)   # solo valida el nombre: no descarga ni carga nada
    return configs
