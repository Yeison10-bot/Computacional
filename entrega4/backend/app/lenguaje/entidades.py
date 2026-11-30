"""Extracción de entidades de la pregunta: el producto y el periodo de tiempo.

Son funciones puras: reciben el texto y los datos del catálogo ya leídos, no tocan la base.
"""

import re
from difflib import get_close_matches

from .texto import normalizar

# Palabras con las que la gente nombra cada categoría YOLO (sin tildes, en minúsculas, en singular).
# "galleta" y sus diminutivos están en las tres categorías de galletas: una palabra que comparten varios
# productos activos no identifica a ninguno por sí sola, hace falta la marca ("galletas cuca").
GALLETA = ["galleta", "galletita", "galletica"]
SINONIMOS = {
    "avena_original": ["avena", "avenita"],
    "galleta_crakena": ["crakena", "craquena", "crakenita", "cracker", "craker", *GALLETA],
    "galleta_ducales": ["ducales", "ducal", "ducalita", *GALLETA],
    "leche_entera": ["leche", "lechita", "lechecita"],
    "galleta_cuca": ["cuca", "cuquita", *GALLETA],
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
    """La palabra y su posible singular ("cucas" -> "cuca", "ducales" -> "ducal")."""
    formas = [palabra]
    if palabra.endswith("es") and len(palabra) > 4:
        formas.append(palabra[:-2])
    if palabra.endswith("s") and len(palabra) > 3:
        formas.append(palabra[:-1])
    return formas


def _vocabulario(productos: list[dict]) -> dict[str, dict[int, dict]]:
    """Forma de una palabra -> los productos que nombra (id -> producto).

    Se usan las palabras del nombre (el usuario puede editarlo) y los sinónimos de la categoría. Si una forma
    nombra a 2 o más productos activos (p. ej. "galleta"), no identifica a ninguno por sí sola.
    """
    vocabulario: dict[str, dict[int, dict]] = {}
    for p in productos:
        palabras = [w for w in normalizar(p["nombre"]).split() if len(w) >= 4 and w not in RELLENO]
        palabras += SINONIMOS.get(p["categoria"], [])
        for palabra in palabras:
            for forma in _formas(palabra):
                vocabulario.setdefault(forma, {})[p["id"]] = p
    return vocabulario


def _buscar(palabra: str, vocabulario: dict[str, dict[int, dict]]) -> dict | None:
    """El producto que nombra la palabra, o None si no nombra ninguno o nombra a varios."""
    nombrados: dict[int, dict] = {}
    for forma in _formas(palabra):
        nombrados.update(vocabulario.get(forma, {}))
    if not nombrados and len(palabra) >= LARGO_MINIMO_APROXIMADO and palabra not in NO_APROXIMAR:
        # Misma inicial: los errores de la voz casi nunca cambian la primera letra, y así "venta" no pasa por "avena".
        candidatas = [k for k in vocabulario if k[0] == palabra[0]]
        for forma in _formas(palabra):
            cercana = get_close_matches(forma, candidatas, n=1, cutoff=CORTE_PARECIDO)
            if cercana:
                nombrados = vocabulario[cercana[0]]
                break
    return next(iter(nombrados.values())) if len(nombrados) == 1 else None


def extraer_producto(texto: str, productos: list[dict]) -> dict | None:
    """Producto al que se refiere la pregunta, o None si no hay ninguno o hay más de uno distinto.

    `productos` son dicts con `id`, `nombre` y `categoria` (solo los activos). Una palabra compartida por varios
    productos ("galletas") no cuenta; con la marca sí: "galletas cuca" -> Cuca.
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
