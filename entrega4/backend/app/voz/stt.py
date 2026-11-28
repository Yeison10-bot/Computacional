"""Reconocimiento de voz (STT): registro de motores y el primer motor, faster-whisper.

Para añadir otro motor (Vosk, wav2vec2, Parakeet...) basta una clase que herede de MotorSTT, defina
MODELOS, implemente _cargar() y transcribir(audio), y se registre con @registrar_stt("nombre"). La API y el
resto de la aplicación no cambian: el motor activo y el modelo se eligen en el .env.

Todos los motores reciben audio float32 a 16 kHz mono y devuelven el texto reconocido.
"""

import threading
from pathlib import Path

from . import config, errores

MOTORES_STT: dict = {}

# Vocabulario del dominio: sesga a Whisper hacia las palabras de la cafetería (se puede desactivar en el .env).
PROMPT_VOCABULARIO = ("Inventario de la cafetería: botellas de agua, latas de gaseosa, vasos de café, "
                      "paquetes de snacks y frutas. Existencias, ventas y stock mínimo.")


def registrar_stt(nombre: str):
    def decorador(clase):
        clase.MOTOR = nombre
        MOTORES_STT[nombre] = clase
        return clase
    return decorador


def crear_stt(motor: str, modelo: str, **opciones):
    if motor not in MOTORES_STT:
        raise errores.ModeloDesconocido(f"Motor de reconocimiento desconocido: {motor!r}. Disponibles: {sorted(MOTORES_STT)}")
    return MOTORES_STT[motor](modelo, **opciones)


def hay_cuda() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # sin ctranslate2 o sin controlador de NVIDIA: se trabaja en CPU
        return False


class MotorSTT:
    MOTOR = ""
    MODELOS: tuple = ()
    dispositivo = "cpu"

    def __init__(self, modelo: str, **_opciones):
        if modelo not in self.MODELOS:
            raise errores.ModeloDesconocido(f"Modelo desconocido para {self.MOTOR}: {modelo!r}. Disponibles: {list(self.MODELOS)}")
        self.modelo = modelo
        self._cargado = False
        self._cerrojo_carga = threading.Lock()
        self._cerrojo_uso = threading.Lock()

    @property
    def motor(self) -> str:
        return self.MOTOR

    @property
    def cargado(self) -> bool:
        return self._cargado

    def _cargar(self):
        raise NotImplementedError

    def transcribir(self, audio) -> str:
        raise NotImplementedError


def _descargar_whisper(tamano: str, destino: Path):
    from faster_whisper.utils import download_model
    download_model(tamano, output_dir=str(destino))


def _fabrica_whisper(ruta, dispositivo, tipo_calculo):
    from faster_whisper import WhisperModel
    return WhisperModel(str(ruta), device=dispositivo, compute_type=tipo_calculo)


@registrar_stt("faster-whisper")
class FasterWhisper(MotorSTT):
    """Whisper de OpenAI convertido a CTranslate2. int8 en CPU, float16 en GPU NVIDIA (CUDA)."""

    MODELOS = ("tiny", "base", "small", "medium", "large-v3", "turbo")

    def __init__(self, modelo, dispositivo="auto", usar_prompt=True, carpeta=None, descarga_automatica=True,
                 fabrica=None, descargador=None):
        super().__init__(modelo)
        self._auto = dispositivo == "auto"
        self.dispositivo = ("cuda" if hay_cuda() else "cpu") if self._auto else dispositivo
        self.usar_prompt = usar_prompt
        self.carpeta = Path(carpeta) if carpeta else config.carpeta_modelos()
        self.descarga_automatica = descarga_automatica
        self._fabrica = fabrica or _fabrica_whisper
        self._descargador = descargador or _descargar_whisper
        self._modelo = None

    @property
    def ruta_modelo(self) -> Path:
        return self.carpeta / "whisper" / self.modelo

    def _cargar(self):
        with self._cerrojo_carga:
            if self._modelo is not None:
                return
            ruta = self.ruta_modelo
            if not (ruta / "model.bin").exists():
                if not self.descarga_automatica:
                    raise errores.ModeloNoDisponible(
                        f"Falta el modelo Whisper '{self.modelo}' en {ruta}. "
                        "Ejecute: python -m backend.app.voz.descargar_modelos")
                try:
                    self._descargador(self.modelo, ruta)
                except Exception as e:
                    raise errores.ModeloNoDisponible(f"No se pudo descargar el modelo Whisper '{self.modelo}': {e}") from e
            tipo = "float16" if self.dispositivo == "cuda" else "int8"
            self._modelo = self._fabrica(ruta, self.dispositivo, tipo)
            self._cargado = True

    def _transcribir(self, audio) -> str:
        self._cargar()
        with self._cerrojo_uso:
            segmentos, _ = self._modelo.transcribe(
                audio,
                language="es",
                beam_size=5,
                vad_filter=False,                    # el VAD ya se aplicó antes (voz/vad.py)
                condition_on_previous_text=False,    # evita que un error se arrastre a lo siguiente
                initial_prompt=PROMPT_VOCABULARIO if self.usar_prompt else None,
            )
            return "".join(s.text for s in segmentos).strip()

    def transcribir(self, audio) -> str:
        try:
            return self._transcribir(audio)
        except errores.ModeloNoDisponible:
            raise
        except RuntimeError:
            # Con "auto", una GPU que se anuncia pero falla (p. ej. faltan las DLL de cuBLAS) no debe dejar
            # sin voz a la aplicación: se reintenta en CPU. Con "cuda" explícito el error se muestra.
            if not (self._auto and self.dispositivo == "cuda"):
                raise
            self.dispositivo, self._modelo, self._cargado = "cpu", None, False
            return self._transcribir(audio)
