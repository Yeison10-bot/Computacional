"""Asistente de voz: entiende una pregunta en español (texto) y la responde con datos reales.

El navegador convierte la voz en texto y el texto de la respuesta en voz; aquí solo se
clasifica la intención, se extraen las entidades, se consulta la base y se redacta la respuesta.
Como el resto de /api/*, exige sesión mediante el middleware de auth.py.
"""

import json
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel, StringConstraints
from sqlalchemy.orm import Session

from ..db import obtener_bd
from ..lenguaje import clasificador, consultas
from ..lenguaje.entidades import extraer_periodo, extraer_producto, periodo
from ..lenguaje.intenciones import INTENCIONES
from ..lenguaje.respuestas import construir_respuesta

router = APIRouter(prefix="/api/asistente", tags=["Asistente de voz"])

CON_PERIODO = ("ventas", "mas_vendido")  # si no se nombra un periodo, se usa "hoy"


class Pregunta(BaseModel):
    texto: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


@router.post("/preguntar")
def preguntar(datos: Pregunta, bd: Session = Depends(obtener_bd)):
    resultado = clasificador.clasificar(datos.texto)
    intencion = resultado["intencion"]

    productos = consultas.productos_activos(bd)
    entidades = {"producto": extraer_producto(datos.texto, productos),
                 "periodo": extraer_periodo(datos.texto)}
    if intencion in CON_PERIODO and entidades["periodo"] is None:
        entidades["periodo"] = periodo("hoy")

    # Solo se consulta lo que la intención necesita.
    info = {"productos": productos}
    if intencion in CON_PERIODO:
        info["ventas"] = consultas.ventas_del_periodo(bd, entidades["periodo"])
    elif intencion == "ultimo_movimiento":
        elegido = entidades["producto"]
        info["ultimo"] = consultas.ultimo_movimiento(bd, elegido["id"] if elegido else None)

    return {
        "texto": datos.texto,
        "intencion": intencion,
        "confianza": resultado["confianza"],
        "alternativas": resultado["alternativas"],
        "entidades": entidades,
        "respuesta": construir_respuesta(intencion, entidades, info),
    }


def _metricas(modelo: clasificador.Clasificador):
    """Métricas guardadas al entrenar; None si no existen o si el modelo en uso no es el guardado."""
    if modelo.origen != "archivo" or not clasificador.RUTA_METRICAS.exists():
        return None
    try:
        guardadas = json.loads(clasificador.RUTA_METRICAS.read_text(encoding="utf-8"))
        return {"comparacion": [{k: c[k] for k in ("modelo", "exactitud_cv", "f1_macro_cv")}
                                for c in guardadas["comparacion"]],
                "prueba": guardadas["prueba"]}
    except (OSError, ValueError, KeyError):
        return None


@router.get("/modelo")
def modelo():
    """Intenciones que entiende el asistente, datos del clasificador y sus métricas de prueba."""
    m = clasificador.obtener_clasificador()
    return {
        "intenciones": [{k: i[k] for k in ("clave", "descripcion", "ejemplos")} for i in INTENCIONES],
        "modelo": {"nombre": m.nombre, "frases_entrenamiento": m.frases_entrenamiento,
                   "umbral_confianza": m.umbral, "entrenado_en": m.entrenado_en},
        "metricas": _metricas(m),
    }
