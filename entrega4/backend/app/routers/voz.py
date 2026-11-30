"""API de voz local: transcribir (STT), sintetizar (TTS), modelos activos y grabaciones de evaluación.

Todo corre en el servidor con modelos locales (ver backend/app/voz/). Como el resto de /api/*, exige sesión
mediante el middleware de auth.py. Los endpoints son síncronos a propósito: FastAPI los ejecuta en un hilo
aparte y el cálculo (CPU/GPU) no bloquea el servidor.
"""

import time
from contextlib import contextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, StringConstraints
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..db import obtener_bd
from ..lenguaje import consultas
from ..voz import audio, config, errores, grabaciones, servicios, stt, vad

router = APIRouter(prefix="/api/voz", tags=["Voz"])

Conjunto = Literal["prueba", "entrenamiento"]


@contextmanager
def _traducir_errores():
    """Convierte los errores de los servicios de voz en respuestas HTTP."""
    try:
        yield
    except audio.AudioDemasiadoLargo as e:
        raise HTTPException(413, str(e))
    except audio.AudioInvalido as e:
        raise HTTPException(400, str(e))
    except errores.ModeloDesconocido as e:
        raise HTTPException(422, str(e))
    except errores.ModeloNoDisponible as e:
        raise HTTPException(503, str(e))
    except grabaciones.HablanteInvalido as e:
        raise HTTPException(422, str(e))
    except grabaciones.FraseDesconocida as e:
        raise HTTPException(404, str(e))


def _decodificar_subida(subida: UploadFile):
    limite = config.subida_maxima_bytes()
    datos = subida.file.read(limite + 1)
    if len(datos) > limite:
        raise HTTPException(413, f"El archivo supera el máximo de {limite // (1024 * 1024)} MB.")
    return audio.decodificar(datos, maximo_s=config.duracion_maxima_s())


# ---- reconocimiento de voz ----

def _prompt_del_catalogo(bd: Session) -> str | None:
    """Prompt de Whisper con los nombres de los productos activos; None (prompt fijo del motor) si no se puede leer."""
    try:
        productos = consultas.productos_activos(bd)
    except SQLAlchemyError:
        return None
    return stt.prompt_vocabulario([p["nombre"] for p in productos]) if productos else None


@router.post("/transcribir")
def transcribir(audio_subido: Annotated[UploadFile, File(alias="audio")], modelo: Annotated[str | None, Form()] = None,
                bd: Session = Depends(obtener_bd)):
    """Audio (webm/ogg/wav) -> texto. Si el VAD no encuentra voz, no se llama al reconocedor.

    El reconocedor recibe como vocabulario los nombres de los productos activos (así acierta marcas como Crakeña
    o Ducales aunque el usuario renombre un producto); si la base no responde, usa su vocabulario fijo.
    """
    inicio = time.perf_counter()
    with _traducir_errores():
        muestras = _decodificar_subida(audio_subido)
        motor = servicios.stt(modelo or None)
        resultado = vad.analizar(muestras, servicios.vad())
        texto = motor.transcribir(resultado.audio, prompt=_prompt_del_catalogo(bd)) if resultado.hay_voz else ""
    return {
        "texto": texto,
        "hay_voz": resultado.hay_voz,
        "modelo": f"{motor.motor}/{motor.modelo}",
        "duracion_audio_s": round(resultado.duracion_audio_s, 3),
        "duracion_voz_s": round(resultado.duracion_voz_s, 3),
        "tiempo_s": round(time.perf_counter() - inicio, 3),
    }


# ---- síntesis de voz ----

class PeticionSintesis(BaseModel):
    texto: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


@router.post("/sintetizar", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def sintetizar(datos: PeticionSintesis):
    inicio = time.perf_counter()
    with _traducir_errores():
        motor = servicios.tts()
        wav = motor.sintetizar(datos.texto)
    return Response(content=wav, media_type="audio/wav", headers={
        "X-Modelo": f"{motor.motor}/{motor.voz}",
        "X-Tiempo-S": f"{time.perf_counter() - inicio:.3f}",
    })


@router.get("/modelos")
def modelos():
    """Motores y modelos activos y si ya están cargados en memoria (no los carga)."""
    with _traducir_errores():
        return servicios.info()


# ---- grabaciones del conjunto de evaluación ----

HablanteConsulta = Annotated[str, Query(pattern=grabaciones.PATRON_HABLANTE.pattern)]


@router.get("/grabaciones/frases")
def frases(hablante: HablanteConsulta, conjunto: Conjunto = "prueba"):
    with _traducir_errores():
        return grabaciones.frases_con_estado(hablante, conjunto)


@router.post("/grabaciones", status_code=201)
def grabar(audio_subido: Annotated[UploadFile, File(alias="audio")], hablante: Annotated[str, Form()],
           frase_id: Annotated[str, Form()], conjunto: Annotated[Conjunto, Form()]):
    with _traducir_errores():
        grabaciones.validar_hablante(hablante)
        grabaciones.buscar_frase(frase_id)
        muestras = _decodificar_subida(audio_subido)
        return grabaciones.guardar(hablante, frase_id, conjunto, muestras)


@router.get("/grabaciones/audio/{hablante}/{frase_id}")
def escuchar(hablante: str, frase_id: str):
    with _traducir_errores():
        ruta = grabaciones.ruta_audio(hablante, frase_id)
    if ruta is None:
        raise HTTPException(404, "Esa frase todavía no tiene grabación.")
    return Response(content=ruta.read_bytes(), media_type="audio/wav")


@router.delete("/grabaciones/{hablante}/{frase_id}", status_code=204)
def borrar(hablante: str, frase_id: str):
    with _traducir_errores():
        existia = grabaciones.borrar(hablante, frase_id)
    if not existia:
        raise HTTPException(404, "Esa frase no tiene grabación.")
    return Response(status_code=204)
