"""Extracción de entidades de la pregunta: el producto y el periodo de tiempo.

Son funciones puras: reciben el texto y los datos del catálogo ya leídos, no tocan la base.
"""

import re
from difflib import get_close_matches

from .texto import normalizar

# Palabras con las que la gente nombra cada categoría YOLO (sin tildes, en minúsculas).
SINONIMOS = {
    "botella": ["agua", "jugo", "botella"],
    "lata": ["lata", "gaseosa", "coca", "cola", "refresco", "soda"],
    "vaso": ["cafe", "tinto", "vaso", "capuchino"],
    "paquete": ["paquete", "snack", "papa", "papas", "galleta", "galletas", "pasabocas"],
    "fruta": ["fruta", "manzana", "banano", "naranja", "platano"],
}

# Palabras de los nombres del catálogo que no identifican a un producto.
RELLENO = {"para", "llevar", "con", "sin", "del", "las", "los", "una", "uno", "unos", "unas", "por"}

# Parecido mínimo (difflib) para aceptar una palabra mal escrita o mal reconocida por la voz.
CORTE_PARECIDO = 0.8
LARGO_MINIMO_APROXIMADO = 5

# Palabras corrientes que se parecen a un producto pero significan otra cosa
# ("plata" es dinero, no "lata"): nunca se comparan de forma aproximada.
NO_APROXIMAR = {"plata", "platas"}


def _formas(palabra: str) -> list[str]:
    """La palabra y su posible singular ("latas" -> "lata", "cafes" -> "cafe")."""
    formas = [palabra]
    if palabra.endswith("es") and len(palabra) > 4:
        formas.append(palabra[:-2])
    if palabra.endswith("s") and len(palabra) > 3:
        formas.append(palabra[:-1])
    return formas


def _vocabulario(productos: list[dict]) -> dict[str, dict]:
    """Palabra -> producto. Primero las palabras del nombre (el usuario puede editarlo), luego los sinónimos."""
    vocabulario: dict[str, dict] = {}
    for p in productos:
        for palabra in normalizar(p["nombre"]).split():
            if len(palabra) >= 4 and palabra not in RELLENO:
                vocabulario.setdefault(palabra, p)
    for p in productos:
        for palabra in SINONIMOS.get(p["categoria"], []):
            vocabulario.setdefault(palabra, p)
    return vocabulario


def _buscar(palabra: str, vocabulario: dict[str, dict]) -> dict | None:
    formas = _formas(palabra)
    for forma in formas:
        if forma in vocabulario:
            return vocabulario[forma]
    if len(palabra) >= LARGO_MINIMO_APROXIMADO and palabra not in NO_APROXIMAR:
        for forma in formas:
            cercana = get_close_matches(forma, vocabulario, n=1, cutoff=CORTE_PARECIDO)
            if cercana:
                return vocabulario[cercana[0]]
    return None


def extraer_producto(texto: str, productos: list[dict]) -> dict | None:
    """Producto al que se refiere la pregunta, o None si no hay ninguno o hay más de uno distinto.

    `productos` son dicts con `id`, `nombre` y `categoria` (solo los activos).
    """
    vocabulario = _vocabulario(productos)
    encontrados = {}
    for palabra in normalizar(texto).split():
        p = _buscar(palabra, vocabulario)
        if p is not None:
            encontrados[p["id"]] = p
    if len(encontrados) != 1:
        return None
    p = next(iter(encontrados.values()))
    return {"id": p["id"], "nombre": p["nombre"], "categoria": p["categoria"]}


# ---------------------------------------------------------------- Periodo

# clave -> (etiqueta, días, expresión sobre el texto normalizado)
PERIODOS = {
    "hoy": ("Hoy", 1, r"\b(hoy|del dia)\b"),
    "ayer": ("Ayer", 1, r"\bayer\b"),
    "semana": ("Últimos 7 días", 7, r"\b(semana|semanal|semanales|7 dias)\b"),
    "mes": ("Últimos 30 días", 30, r"\b(mes|mensual|mensuales|30 dias)\b"),
}
TOTAL = ("Total", None,
         r"\b(total|totales|historico|historicos|historica|historicas|acumulado|acumulados|siempre"
         r"|desde el inicio|todo el tiempo|desde que empezo)\b")


def periodo(clave: str) -> dict:
    etiqueta, dias, _ = TOTAL if clave == "total" else PERIODOS[clave]
    return {"clave": clave, "etiqueta": etiqueta, "dias": dias}


def extraer_periodo(texto: str) -> dict | None:
    """Periodo que menciona la pregunta (el primero que aparece); "total" solo si no hay otro."""
    normal = normalizar(texto)
    mejor = None
    for clave, (_, _, patron) in PERIODOS.items():
        m = re.search(patron, normal)
        if m and (mejor is None or m.start() < mejor[0]):
            mejor = (m.start(), clave)
    if mejor:
        return periodo(mejor[1])
    if re.search(TOTAL[2], normal):
        return periodo("total")
    return None
