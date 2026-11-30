"""Frases que el asistente dice, para medir la inteligibilidad de las voces de síntesis.

Cada frase sale de las plantillas reales de backend/app/lenguaje/respuestas.py con el catálogo real de
database/crear_bd.py, de modo que lleva lo que de verdad se le pide leer al TTS: precios con separador de miles
("3.500 pesos"), cantidades, nombres de productos y tildes. Se guardan en frases_tts.csv con dos columnas:

  texto       lo que se envía al sintetizador (con dígitos, tal cual lo produce la aplicación)
  referencia  cómo debería oírse (los números escritos con palabras), contra lo que se compara el ASR

Si cambian las plantillas o el catálogo hay que regenerarlo:  python -m backend.app.voz.evaluacion.frases_tts
(una prueba comprueba que el CSV versionado coincide con lo que se construye aquí).
"""

import csv
import re
import sys
from pathlib import Path

from ...lenguaje import respuestas
from .comparar_stt import cargar_catalogo

RUTA_CSV = Path(__file__).with_name("frases_tts.csv")
COLUMNAS = ["texto", "referencia"]

CANTIDADES = (8, 2, 14, 0, 1)      # existencias de ejemplo, en el orden del catálogo (incluye agotado y una unidad)
STOCK_MINIMO = 3
UNIDADES_VENDIDAS = (6, 3, 9, 4, 11)

NUMERO = re.compile(r"\d{1,3}(?:\.\d{3})+|\d+")
GENERO = {"un": ("peso", "pesos", "día", "días", "minuto", "minutos", "producto", "productos"),
          "una": ("unidad", "unidades", "hora", "horas", "venta", "reposición")}


def numeros_a_palabras(texto: str) -> str:
    """Escribe con palabras los números ("3.500" -> "tres mil quinientos"); 1 concuerda con el sustantivo que sigue."""
    from num2words import num2words

    def sustituir(m):
        palabras = num2words(int(m.group().replace(".", "")), lang="es")
        siguiente = re.match(r"\s+(\w+)", texto[m.end():])
        if siguiente and palabras.endswith("uno"):
            for forma, sustantivos in GENERO.items():
                if siguiente.group(1) in sustantivos:
                    return palabras[:-3] + forma
        return palabras

    return NUMERO.sub(sustituir, texto)


def _datos(catalogo) -> dict:
    productos = [{"id": p["id"], "nombre": p["nombre"], "categoria": p["categoria"], "precio": p["precio"],
                  "cantidad": c, "stock_minimo": STOCK_MINIMO} for p, c in zip(catalogo, CANTIDADES)]
    ventas = [{"producto_id": p["id"], "nombre": p["nombre"], "categoria": p["categoria"], "unidades": u,
               "ingresos": u * p["precio"]} for p, u in zip(catalogo, UNIDADES_VENDIDAS)]
    return {"productos": productos, "ventas": ventas}


def construir_frases() -> list:
    """Unas 30 respuestas del asistente, en un orden fijo, sin repetidas."""
    catalogo = cargar_catalogo()
    datos = _datos(catalogo)
    prod = {p["nombre"]: {"id": p["id"], "nombre": p["nombre"]} for p in catalogo}
    nombre = [p["nombre"] for p in catalogo]          # Avena, Crakeña, Ducales, Leche, Cuca
    periodo = lambda clave: {"clave": clave}

    pedidos = [("existencias", {"producto": prod[n]}) for n in nombre] + [("existencias", {})]
    pedidos += [("precio", {"producto": prod[n]}) for n in nombre] + [("precio", {})]
    pedidos += [("stock_bajo", {"producto": prod[nombre[1]]}), ("stock_bajo", {"producto": prod[nombre[0]]}),
                ("stock_bajo", {})]
    pedidos += [("ventas", {"producto": prod[nombre[3]], "periodo": periodo("hoy")}),
                ("ventas", {"producto": prod[nombre[0]], "periodo": periodo("ayer")}),
                ("ventas", {"periodo": periodo("semana")}),
                ("ventas", {"producto": prod[nombre[2]], "periodo": periodo("mes")}),
                ("ventas", {"producto": prod[nombre[4]], "periodo": periodo("total")}),
                ("ventas", {"periodo": periodo("hoy")})]
    pedidos += [("mas_vendido", {"periodo": periodo(c)}) for c in ("hoy", "semana", "mes")]
    movimientos = [{"tipo": "venta", "cantidad": -2, "nombre": nombre[4], "hace_segundos": 90},
                   {"tipo": "reposicion", "cantidad": 12, "nombre": nombre[3], "hace_segundos": 3 * 3600},
                   {"tipo": "ajuste", "cantidad": -1, "nombre": nombre[0], "hace_segundos": 2 * 86400}]
    frases = [respuestas.construir_respuesta(i, e, datos) for i, e in pedidos]
    frases += [respuestas.construir_respuesta("ultimo_movimiento", {}, {**datos, "ultimo": u}) for u in movimientos]
    frases += [respuestas.construir_respuesta(i, {}, datos) for i in ("saludo", "agradecimiento")]
    return [{"texto": t, "referencia": numeros_a_palabras(t)} for t in dict.fromkeys(frases)]


def escribir_csv(ruta=RUTA_CSV) -> Path:
    ruta = Path(ruta)
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(construir_frases())
    return ruta


def cargar_frases(limite: int | None = None, ruta=RUTA_CSV) -> list:
    with open(ruta, encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    return filas if limite is None else filas[:limite]


if __name__ == "__main__":
    print(f"Escrito: {escribir_csv()}")
    sys.exit(0)
