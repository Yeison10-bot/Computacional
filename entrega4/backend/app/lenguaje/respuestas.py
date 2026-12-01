"""Respuestas en español listas para ser habladas por el navegador (síntesis de voz).

Son funciones puras sobre datos simples (listas y diccionarios): se pueden probar sin base
de datos. Se evitan símbolos ("3.500 pesos", no "$3.500") porque el sintetizador los lee mal.

`datos` que recibe `construir_respuesta` (solo lo que cada intención necesita):
  productos: [{id, nombre, categoria, precio, cantidad, stock_minimo}]   (activos)
  ventas:    [{producto_id, nombre, categoria, unidades, ingresos}]      (del periodo pedido)
  ultimo:    {tipo, cantidad, nombre, hace_segundos} o None
"""

import re

PERIODO_FRASE = {
    "hoy": "hoy", "ayer": "ayer", "semana": "en los últimos 7 días",
    "mes": "en los últimos 30 días", "total": "en total",
}

EJEMPLOS_DE_PREGUNTAS = ("cuántas leches hay, cuánto se vendió hoy, cuál es el producto más vendido, "
                         "qué productos tienen stock bajo o cuánto cuesta la avena")


# ---------------------------------------------------------------- Formato hablado

def pesos(valor) -> str:
    n = round(float(valor))
    return f"{n:,}".replace(",", ".") + (" peso" if n == 1 else " pesos")


def unidades(cantidad) -> str:
    n = int(cantidad)
    return f"{n} unidad" if n == 1 else f"{n} unidades"


def nombre_hablado(nombre: str) -> str:
    """El nombre del catálogo sin símbolos: "Galletas / avena (sin sal)" -> "Galletas o avena, sin sal".

    El guion bajo de los nombres que vienen de las clases del detector ("leche_entera") se lee como espacio; si no,
    limpiar_voz lo borra y queda "lecheentera".
    """
    texto = nombre.replace("_", " ").replace("/", " o ").replace("(", ", ").replace(")", " ")
    texto = re.sub(r"\s+", " ", texto).strip()
    return re.sub(r"\s+,", ",", texto).strip(", ")


def hace_cuanto(segundos) -> str:
    s = max(0, int(segundos))
    if s < 60:
        return "hace un momento"
    for tamano, singular, plural in ((86400, "día", "días"), (3600, "hora", "horas"), (60, "minuto", "minutos")):
        if s >= tamano:
            n = s // tamano
            return f"hace {n} {singular if n == 1 else plural}"
    return "hace un momento"  # inalcanzable, por claridad


def limpiar_voz(texto: str) -> str:
    texto = re.sub(r"[$%*#_=<>\[\]{}¿¡]", "", texto).replace("/", " ")
    return re.sub(r"\s+", " ", texto).strip()


def _mayuscula(texto: str) -> str:
    return texto[:1].upper() + texto[1:]


# ---------------------------------------------------------------- Intenciones

def _existencias(entidades, datos) -> str:
    productos = datos.get("productos", [])
    if not productos:
        return "No hay productos activos en el catálogo."
    elegido = entidades.get("producto")
    if elegido:
        p = next((x for x in productos if x["id"] == elegido["id"]), None)
        if p is None:
            return "No encontré ese producto en el catálogo."
        nombre = nombre_hablado(p["nombre"])
        if p["cantidad"] == 0:
            return f"De {nombre} no quedan unidades: está agotado."
        return f"De {nombre} hay {unidades(p['cantidad'])} en la vitrina."
    total = sum(p["cantidad"] for p in productos)
    detalle = "; ".join(f"{nombre_hablado(p['nombre'])}, {unidades(p['cantidad'])}" for p in productos)
    return f"Hay {unidades(total)} en total. {detalle}."


def _filas_de_ventas(entidades, datos):
    filas = datos.get("ventas", [])
    elegido = entidades.get("producto")
    if elegido:
        filas = [f for f in filas if f["producto_id"] == elegido["id"]]
    return filas


def _ventas(entidades, datos) -> str:
    clave = (entidades.get("periodo") or {}).get("clave", "hoy")
    cuando = _mayuscula(PERIODO_FRASE[clave])
    filas = _filas_de_ventas(entidades, datos)
    total = sum(f["unidades"] for f in filas)
    ingresos = sum(f["ingresos"] for f in filas)
    elegido = entidades.get("producto")
    if total == 0:
        if elegido:
            return f"{cuando} no se ha vendido ninguna unidad de {nombre_hablado(elegido['nombre'])}."
        return f"{cuando} no se ha registrado ninguna venta."
    verbo = ("se han vendido" if total != 1 else "se ha vendido") if clave == "total" else (
        "se vendieron" if total != 1 else "se vendió")
    de = f" de {nombre_hablado(elegido['nombre'])}" if elegido else ""
    return f"{cuando} {verbo} {unidades(total)}{de}, por {pesos(ingresos)}."


def _mas_vendido(entidades, datos) -> str:
    clave = (entidades.get("periodo") or {}).get("clave", "hoy")
    cuando = PERIODO_FRASE[clave]
    filas = [f for f in datos.get("ventas", []) if f["unidades"] > 0]
    if not filas:
        return f"{_mayuscula(cuando)} no hay ventas registradas todavía."
    mejor = max(filas, key=lambda f: f["unidades"])
    return f"El producto más vendido {cuando} es {nombre_hablado(mejor['nombre'])}, con {unidades(mejor['unidades'])}."


def _stock_bajo(entidades, datos) -> str:
    productos = datos.get("productos", [])
    elegido = entidades.get("producto")
    if elegido:
        p = next((x for x in productos if x["id"] == elegido["id"]), None)
        if p is None:
            return "No encontré ese producto en el catálogo."
        nombre = nombre_hablado(p["nombre"])
        if p["cantidad"] <= p["stock_minimo"]:
            return (f"{nombre} tiene {unidades(p['cantidad'])} y el mínimo es {unidades(p['stock_minimo'])}: "
                    "conviene reponer.")
        return (f"{nombre} tiene {unidades(p['cantidad'])}, por encima del mínimo de "
                f"{unidades(p['stock_minimo'])}: las existencias son suficientes.")
    bajos = [p for p in productos if p["cantidad"] <= p["stock_minimo"]]
    if not bajos:
        return "Todos los productos tienen existencias suficientes."
    detalle = "; ".join(f"{nombre_hablado(p['nombre'])}, con {unidades(p['cantidad'])}" for p in bajos)
    palabra = "producto" if len(bajos) == 1 else "productos"
    return f"Hay {len(bajos)} {palabra} con stock bajo: {detalle}."


def _precio(entidades, datos) -> str:
    productos = datos.get("productos", [])
    if not productos:
        return "No hay productos activos en el catálogo."
    elegido = entidades.get("producto")
    if elegido:
        p = next((x for x in productos if x["id"] == elegido["id"]), None)
        if p is None:
            return "No encontré ese producto en el catálogo."
        return f"{nombre_hablado(p['nombre'])} cuesta {pesos(p['precio'])}."
    detalle = "; ".join(f"{nombre_hablado(p['nombre'])}, {pesos(p['precio'])}" for p in productos)
    return f"Los precios son: {detalle}."


def _ultimo_movimiento(entidades, datos) -> str:
    u = datos.get("ultimo")
    if not u:
        elegido = entidades.get("producto")
        de = f" de {nombre_hablado(elegido['nombre'])}" if elegido else ""
        return f"Todavía no hay movimientos registrados{de}."
    nombres = {"venta": "una venta", "reposicion": "una reposición", "ajuste": "un ajuste"}
    tipo = nombres.get(u["tipo"], "un movimiento")
    return (f"El último movimiento fue {tipo} de {unidades(abs(u['cantidad']))} de "
            f"{nombre_hablado(u['nombre'])}, {hace_cuanto(u['hace_segundos'])}.")


FIJAS = {
    "saludo": ("Hola. Soy el asistente de la vitrina. Puedes preguntarme por las existencias, las ventas, "
               "el producto más vendido, el stock bajo o los precios."),
    "ayuda": ("Puedo informarte sobre la vitrina. Pregúntame por las existencias, por ejemplo cuántas leches hay; "
              "por las ventas, como cuánto se vendió hoy; por el producto más vendido; por el stock bajo, "
              "es decir qué hay que reponer; por los precios, como cuánto cuesta la avena; "
              "o por el último movimiento."),
    "agradecimiento": "Con gusto. Si necesitas algo más, solo pregunta.",
    "desconocida": f"No logré entender la pregunta. Puedes preguntarme, por ejemplo: {EJEMPLOS_DE_PREGUNTAS}.",
}

CONSTRUCTORES = {
    "existencias": _existencias, "ventas": _ventas, "mas_vendido": _mas_vendido,
    "stock_bajo": _stock_bajo, "precio": _precio, "ultimo_movimiento": _ultimo_movimiento,
}


def construir_respuesta(intencion: str, entidades: dict, datos: dict) -> str:
    """Texto de la respuesta hablada para una intención, con los datos ya consultados."""
    if intencion in CONSTRUCTORES:
        return limpiar_voz(CONSTRUCTORES[intencion](entidades, datos))
    return limpiar_voz(FIJAS.get(intencion, FIJAS["desconocida"]))
