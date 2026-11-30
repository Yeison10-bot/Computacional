"""Normalización del texto: lo que escribe o dicta el usuario se deja en una forma única.

Los reconocedores de voz entregan el texto con o sin tildes y con puntuación variable;
normalizarlo evita que el clasificador y la búsqueda de productos dependan de esos detalles.
"""

import re
import unicodedata

# Solo números mayores que uno: "un" y "una" son artículos casi siempre ("dame una leche").
NUMEROS = {
    "dos": "2", "tres": "3", "cuatro": "4", "cinco": "5", "seis": "6", "siete": "7",
    "ocho": "8", "nueve": "9", "diez": "10", "quince": "15", "veinte": "20", "treinta": "30",
}


def quitar_tildes(texto: str) -> str:
    descompuesto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in descompuesto if not unicodedata.combining(c))


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni signos de puntuación, con números escritos como dígitos."""
    texto = quitar_tildes(texto.lower())
    texto = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", texto)   # 3.500 -> 3500
    texto = re.sub(r"[^a-z0-9]+", " ", texto)
    palabras = [NUMEROS.get(p, p) for p in texto.split()]
    return " ".join(palabras)
