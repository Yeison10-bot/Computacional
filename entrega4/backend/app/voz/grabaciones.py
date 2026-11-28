"""Grabaciones del conjunto de evaluación de voz: cada persona lee las frases y se guarda su audio.

Sirve para medir después el error de palabras (WER) de cada modelo con voces reales. Estructura:

    datos/voz/<hablante>/<frase_id>.wav     WAV de 16 kHz, mono, 16 bits
    datos/voz/metadatos.csv                 una fila por grabación (hablante, frase, texto, duración, fecha)

Las frases salen de lenguaje/datos/frases_prueba.csv ("p001"...) y frases_entrenamiento.csv ("e001"...); el
id es la posición de la fila en el archivo, así que no cambia mientras no se reordenen las filas. No usa la
base de datos. El hablante y el id se validan antes de formar cualquier ruta (evita salir de la carpeta).
"""

import csv
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import audio, config

DATOS_FRASES = Path(__file__).resolve().parents[1] / "lenguaje" / "datos"
ARCHIVOS = {"prueba": ("p", "frases_prueba.csv"), "entrenamiento": ("e", "frases_entrenamiento.csv")}
PATRON_HABLANTE = re.compile(r"^[a-z0-9_-]{1,30}$")
PATRON_FRASE = re.compile(r"^([pe])(\d{3,})$")
COLUMNAS = ["hablante", "frase_id", "conjunto", "intencion", "texto", "duracion_s", "archivo", "fecha"]

_cerrojo = threading.Lock()


class HablanteInvalido(ValueError):
    pass


class FraseDesconocida(LookupError):
    pass


@dataclass(frozen=True)
class Frase:
    id: str
    texto: str
    intencion: str


def validar_hablante(hablante: str) -> str:
    if not isinstance(hablante, str) or not PATRON_HABLANTE.fullmatch(hablante):
        raise HablanteInvalido("El hablante debe cumplir ^[a-z0-9_-]{1,30}$ (minúsculas, dígitos, guion y guion bajo).")
    return hablante


@lru_cache(maxsize=None)
def _cargar(conjunto: str) -> tuple:
    if conjunto not in ARCHIVOS:
        raise ValueError(f"Conjunto desconocido: {conjunto!r} (use 'prueba' o 'entrenamiento').")
    prefijo, nombre = ARCHIVOS[conjunto]
    with open(DATOS_FRASES / nombre, encoding="utf-8", newline="") as f:
        filas = [(f_["intencion"].strip(), f_["frase"].strip()) for f_ in csv.DictReader(f)]
    return tuple(Frase(f"{prefijo}{i:03d}", texto, intencion) for i, (intencion, texto) in enumerate(filas, start=1))


def cargar_frases(conjunto: str) -> list:
    return list(_cargar(conjunto))


def conjunto_de(frase_id: str) -> str:
    coincidencia = PATRON_FRASE.fullmatch(frase_id) if isinstance(frase_id, str) else None
    if not coincidencia:
        raise FraseDesconocida(f"Frase desconocida: {frase_id!r}")
    return "prueba" if coincidencia.group(1) == "p" else "entrenamiento"


def buscar_frase(frase_id: str) -> Frase:
    conjunto = conjunto_de(frase_id)
    for frase in _cargar(conjunto):
        if frase.id == frase_id:
            return frase
    raise FraseDesconocida(f"Frase desconocida: {frase_id!r}")


def _ruta(hablante: str, frase_id: str) -> Path:
    return config.carpeta_grabaciones() / hablante / f"{frase_id}.wav"


def ruta_audio(hablante: str, frase_id: str):
    """Ruta del WAV grabado, o None si todavía no existe."""
    validar_hablante(hablante)
    buscar_frase(frase_id)
    ruta = _ruta(hablante, frase_id)
    return ruta if ruta.is_file() else None


def _leer_metadatos(ruta: Path) -> list:
    if not ruta.exists():
        return []
    with open(ruta, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _escribir_metadatos(ruta: Path, filas: list):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".csv.tmp")
    with open(temporal, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)
    os.replace(temporal, ruta)


def guardar(hablante: str, frase_id: str, conjunto: str, muestras: np.ndarray) -> dict:
    """Guarda (o reemplaza) la grabación de una frase; muestras en float32 a 16 kHz mono."""
    validar_hablante(hablante)
    frase = buscar_frase(frase_id)
    if conjunto_de(frase_id) != conjunto:
        raise FraseDesconocida(f"La frase {frase_id} no pertenece al conjunto {conjunto!r}.")
    carpeta = config.carpeta_grabaciones()
    destino = _ruta(hablante, frase_id)
    duracion = round(audio.duracion_s(muestras), 3)
    with _cerrojo:
        destino.parent.mkdir(parents=True, exist_ok=True)
        temporal = destino.with_suffix(".wav.tmp")
        temporal.write_bytes(audio.a_wav(muestras))
        os.replace(temporal, destino)  # reemplazo atómico: nunca queda un WAV a medias
        archivo_meta = carpeta / "metadatos.csv"
        filas = [f for f in _leer_metadatos(archivo_meta) if (f["hablante"], f["frase_id"]) != (hablante, frase_id)]
        filas.append({"hablante": hablante, "frase_id": frase_id, "conjunto": conjunto, "intencion": frase.intencion,
                      "texto": frase.texto, "duracion_s": duracion, "archivo": f"{hablante}/{frase_id}.wav",
                      "fecha": datetime.now().isoformat(timespec="seconds")})
        _escribir_metadatos(archivo_meta, filas)
    return {"hablante": hablante, "frase_id": frase_id, "duracion_s": duracion,
            "url": f"/api/voz/grabaciones/audio/{hablante}/{frase_id}"}


def borrar(hablante: str, frase_id: str) -> bool:
    """Elimina la grabación y su fila de metadatos; False si no existía."""
    validar_hablante(hablante)
    buscar_frase(frase_id)
    destino = _ruta(hablante, frase_id)
    with _cerrojo:
        existia = destino.is_file()
        if existia:
            destino.unlink()
        archivo_meta = config.carpeta_grabaciones() / "metadatos.csv"
        filas = _leer_metadatos(archivo_meta)
        restantes = [f for f in filas if (f["hablante"], f["frase_id"]) != (hablante, frase_id)]
        if len(restantes) != len(filas):
            _escribir_metadatos(archivo_meta, restantes)
    return existia


def frases_con_estado(hablante: str, conjunto: str) -> dict:
    validar_hablante(hablante)
    frases = _cargar(conjunto)
    carpeta = config.carpeta_grabaciones() / hablante
    grabadas = {p.stem for p in carpeta.glob("*.wav")} if carpeta.is_dir() else set()
    lista = [{"id": f.id, "texto": f.texto, "intencion": f.intencion, "grabada": f.id in grabadas} for f in frases]
    return {"frases": lista, "total": len(lista), "grabadas": sum(f["grabada"] for f in lista)}
