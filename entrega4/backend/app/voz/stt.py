"""Reconocimiento de voz (STT): registro de motores y el primer motor, faster-whisper.

Para añadir otro motor (Vosk, wav2vec2, Parakeet...) basta una clase que herede de MotorSTT, defina
MODELOS, implemente _cargar() y transcribir(audio), y se registre con @registrar_stt("nombre"). La API y el
resto de la aplicación no cambian: el motor activo y el modelo se eligen en el .env.

Todos los motores reciben audio float32 a 16 kHz mono y devuelven el texto reconocido.

Parakeet es el motor por defecto (el elegido en la evaluación con grabaciones reales); faster-whisper y Vosk se
eligen con VOZ_STT_MOTOR. Parakeet y Vosk importan su biblioteca solo al cargar el modelo (onnx-asr viene en
requirements.txt; vosk, en requirements-evaluacion.txt).
"""

import json
import threading
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from . import config, errores

MOTORES_STT: dict = {}

# Vocabulario del dominio: sesga a Whisper hacia las palabras de la cafetería (se puede desactivar en el .env).
# PROMPT_VOCABULARIO es el texto fijo, con el catálogo inicial; la API lo reemplaza por los nombres de los
# productos activos (prompt_vocabulario), de modo que si el usuario renombra un producto el sesgo lo sigue.
PROMPT_ENCABEZADO = "Inventario de la cafetería:"
PROMPT_COLA = "Existencias, ventas y stock mínimo."
PROMPT_VOCABULARIO = (f"{PROMPT_ENCABEZADO} avena original, galleta Crakeña, galletas Ducales, leche entera "
                      f"y galleta Cuca. {PROMPT_COLA}")
MAXIMO_NOMBRES_EN_PROMPT = 30


def prompt_vocabulario(nombres) -> str:
    """Prompt de Whisper con los nombres dados; sin ninguno, el texto fijo PROMPT_VOCABULARIO."""
    nombres = [n.strip() for n in nombres if n and n.strip()][:MAXIMO_NOMBRES_EN_PROMPT]
    if not nombres:
        return PROMPT_VOCABULARIO
    lista = nombres[0] if len(nombres) == 1 else ", ".join(nombres[:-1]) + " y " + nombres[-1]
    return f"{PROMPT_ENCABEZADO} {lista}. {PROMPT_COLA}"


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

    def descargar(self):
        """Baja los archivos del modelo si faltan (separado de la carga para poder medir cada paso)."""

    def transcribir(self, audio, prompt=None) -> str:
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

    def descargar(self):
        ruta = self.ruta_modelo
        if (ruta / "model.bin").exists():
            return
        if not self.descarga_automatica:
            raise errores.ModeloNoDisponible(
                f"Falta el modelo Whisper '{self.modelo}' en {ruta}. "
                "Ejecute: python -m backend.app.voz.descargar_modelos")
        try:
            self._descargador(self.modelo, ruta)
        except Exception as e:
            raise errores.ModeloNoDisponible(f"No se pudo descargar el modelo Whisper '{self.modelo}': {e}") from e

    def _cargar(self):
        with self._cerrojo_carga:
            if self._modelo is not None:
                return
            ruta = self.ruta_modelo
            self.descargar()
            tipo = "float16" if self.dispositivo == "cuda" else "int8"
            self._modelo = self._fabrica(ruta, self.dispositivo, tipo)
            self._cargado = True

    def _transcribir(self, audio, prompt=None) -> str:
        self._cargar()
        with self._cerrojo_uso:
            segmentos, _ = self._modelo.transcribe(
                audio,
                language="es",
                beam_size=5,
                vad_filter=False,                    # el VAD ya se aplicó antes (voz/vad.py)
                condition_on_previous_text=False,    # evita que un error se arrastre a lo siguiente
                initial_prompt=(prompt or PROMPT_VOCABULARIO) if self.usar_prompt else None,
            )
            return "".join(s.text for s in segmentos).strip()

    def transcribir(self, audio, prompt=None) -> str:
        """`prompt` (opcional) reemplaza al vocabulario fijo; se ignora si el motor se creó sin prompt."""
        try:
            return self._transcribir(audio, prompt)
        except errores.ModeloNoDisponible:
            raise
        except RuntimeError:
            # Con "auto", una GPU que se anuncia pero falla (p. ej. faltan las DLL de cuBLAS) no debe dejar
            # sin voz a la aplicación: se reintenta en CPU. Con "cuda" explícito el error se muestra.
            if not (self._auto and self.dispositivo == "cuda"):
                raise
            self.dispositivo, self._modelo, self._cargado = "cpu", None, False
            return self._transcribir(audio, prompt)


# ---------------------------------------------------------------- Vosk y Parakeet

PISTA_INSTALACION = ("Instale las bibliotecas con: pip install -r requirements.txt (Parakeet) o "
                     "pip install -r requirements-evaluacion.txt (Vosk)")
URL_VOSK = "https://alphacephei.com/vosk/models/vosk-model-{modelo}.zip"
REPOSITORIO_PARAKEET = "istupakov/parakeet-tdt-0.6b-v3-onnx"


def _descargar_vosk(destino: Path):
    """Baja el ZIP del modelo y lo extrae en la carpeta de Vosk (el ZIP trae su propia carpeta raíz)."""
    modelo = destino.name.removeprefix("vosk-model-")
    base = destino.parent
    base.mkdir(parents=True, exist_ok=True)
    temporal = base / f"{destino.name}.zip.tmp"
    try:
        urllib.request.urlretrieve(URL_VOSK.format(modelo=modelo), temporal)
        with zipfile.ZipFile(temporal) as z:
            z.extractall(base)
    finally:
        temporal.unlink(missing_ok=True)


def _fabrica_vosk(ruta):
    try:
        from vosk import Model, SetLogLevel
    except ImportError as e:
        raise errores.BibliotecaNoInstalada(f"Falta la biblioteca 'vosk'. {PISTA_INSTALACION}") from e
    SetLogLevel(-1)
    return Model(str(ruta))


def _reconocedor_vosk(modelo, frecuencia):
    from vosk import KaldiRecognizer
    return KaldiRecognizer(modelo, frecuencia)


@registrar_stt("vosk")
class Vosk(MotorSTT):
    """Vosk (Kaldi, DNN-HMM): modelo pequeño de ~39 MB, muy ligero; línea base de otra arquitectura que Whisper."""

    MODELOS = ("small-es-0.42",)

    def __init__(self, modelo, carpeta=None, descarga_automatica=True, fabrica=None, fabrica_reconocedor=None,
                 descargador=None, **_opciones):
        super().__init__(modelo)
        self.carpeta = Path(carpeta) if carpeta else config.carpeta_modelos()
        self.descarga_automatica = descarga_automatica
        self._fabrica = fabrica or _fabrica_vosk
        self._fabrica_reconocedor = fabrica_reconocedor or _reconocedor_vosk
        self._descargador = descargador or _descargar_vosk
        self._modelo = None

    @property
    def ruta_modelo(self) -> Path:
        return self.carpeta / "vosk" / f"vosk-model-{self.modelo}"

    def descargar(self):
        if self.ruta_modelo.is_dir():
            return
        if not self.descarga_automatica:
            raise errores.ModeloNoDisponible(f"Falta el modelo Vosk '{self.modelo}' en {self.ruta_modelo}.")
        try:
            self._descargador(self.ruta_modelo)
        except Exception as e:
            raise errores.ModeloNoDisponible(f"No se pudo descargar el modelo Vosk '{self.modelo}': {e}") from e

    def _cargar(self):
        with self._cerrojo_carga:
            if self._modelo is not None:
                return
            self.descargar()
            self._modelo = self._fabrica(self.ruta_modelo)
            self._cargado = True

    def transcribir(self, audio, prompt=None) -> str:
        self._cargar()
        datos = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2").tobytes()
        with self._cerrojo_uso:
            reconocedor = self._fabrica_reconocedor(self._modelo, 16000)
            reconocedor.AcceptWaveform(datos)
            return json.loads(reconocedor.FinalResult()).get("text", "").strip()


def _descargar_parakeet(destino: Path):
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise errores.BibliotecaNoInstalada(f"Falta la biblioteca 'huggingface_hub'. {PISTA_INSTALACION}") from e
    destino.mkdir(parents=True, exist_ok=True)
    # solo la variante int8 (~670 MB) y los archivos pequeños; la fp32 pesa más de 2,4 GB
    snapshot_download(REPOSITORIO_PARAKEET, local_dir=str(destino),
                      allow_patterns=["config.json", "vocab.txt", "*.int8.onnx"])


def _fabrica_parakeet(ruta, cuantizacion):
    try:
        import onnx_asr
    except ImportError as e:
        raise errores.BibliotecaNoInstalada(f"Falta la biblioteca 'onnx-asr'. {PISTA_INSTALACION}") from e
    return onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", ruta, quantization=cuantizacion,
                               providers=["CPUExecutionProvider"])


@registrar_stt("parakeet")
class Parakeet(MotorSTT):
    """NVIDIA Parakeet-TDT-0.6B-v3 (multilingüe, incluye español) ejecutado con ONNX Runtime vía onnx-asr, en CPU.

    Usa la variante int8: es la que cabe y corre bien en CPU sin PyTorch ni NeMo.
    """

    MODELOS = ("tdt-0.6b-v3",)
    CUANTIZACION = "int8"
    dispositivo = "cpu"

    def __init__(self, modelo, carpeta=None, descarga_automatica=True, fabrica=None, descargador=None, **_opciones):
        super().__init__(modelo)
        self.carpeta = Path(carpeta) if carpeta else config.carpeta_modelos()
        self.descarga_automatica = descarga_automatica
        self._fabrica = fabrica or _fabrica_parakeet
        self._descargador = descargador or _descargar_parakeet
        self._modelo = None

    @property
    def ruta_modelo(self) -> Path:
        return self.carpeta / "parakeet" / self.modelo

    def descargado(self) -> bool:
        ruta = self.ruta_modelo
        return (ruta / "vocab.txt").exists() and any(ruta.glob("encoder-model*.onnx"))

    def descargar(self):
        ruta = self.ruta_modelo
        if self.descargado():
            return
        if not self.descarga_automatica:
            raise errores.ModeloNoDisponible(f"Falta el modelo Parakeet '{self.modelo}' en {ruta}.")
        try:
            self._descargador(ruta)
        except errores.BibliotecaNoInstalada:
            raise
        except Exception as e:
            raise errores.ModeloNoDisponible(f"No se pudo descargar el modelo Parakeet '{self.modelo}': {e}") from e

    def _cargar(self):
        with self._cerrojo_carga:
            if self._modelo is not None:
                return
            self.descargar()
            self._modelo = self._fabrica(self.ruta_modelo, self.CUANTIZACION)
            self._cargado = True

    def transcribir(self, audio, prompt=None) -> str:
        self._cargar()
        with self._cerrojo_uso:
            return str(self._modelo.recognize(np.asarray(audio, dtype=np.float32), sample_rate=16000)).strip()
