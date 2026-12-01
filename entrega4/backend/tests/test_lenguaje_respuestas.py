"""Respuestas habladas: funciones puras sobre datos simples, sin base de datos."""

import re

import pytest

from backend.app.lenguaje.respuestas import (construir_respuesta, hace_cuanto, nombre_hablado,
                                             pesos, unidades)

PRODUCTOS = [
    {"id": 1, "categoria": "botella", "nombre": "Agua / jugo embotellado", "precio": 3500, "cantidad": 5, "stock_minimo": 3},
    {"id": 2, "categoria": "lata", "nombre": "Gaseosa en lata", "precio": 3000, "cantidad": 1, "stock_minimo": 3},
    {"id": 3, "categoria": "vaso", "nombre": "Café para llevar", "precio": 4000, "cantidad": 0, "stock_minimo": 2},
    {"id": 4, "categoria": "paquete", "nombre": "Snack (papas, galletas)", "precio": 2500, "cantidad": 8, "stock_minimo": 3},
]
LATA = {"id": 2, "nombre": "Gaseosa en lata", "categoria": "lata"}
HOY = {"clave": "hoy", "etiqueta": "Hoy", "dias": 1}
SEMANA = {"clave": "semana", "etiqueta": "Últimos 7 días", "dias": 7}
TOTAL = {"clave": "total", "etiqueta": "Total", "dias": None}
VENTAS = [
    {"producto_id": 1, "nombre": "Agua / jugo embotellado", "categoria": "botella", "unidades": 3, "ingresos": 10500},
    {"producto_id": 2, "nombre": "Gaseosa en lata", "categoria": "lata", "unidades": 1, "ingresos": 3000},
    {"producto_id": 3, "nombre": "Café para llevar", "categoria": "vaso", "unidades": 0, "ingresos": 0},
]
SIN_VENTAS = [{**v, "unidades": 0, "ingresos": 0} for v in VENTAS]


def entidades(producto=None, periodo=None):
    return {"producto": producto, "periodo": periodo}


def test_pesos():
    assert pesos(3500) == "3.500 pesos"
    assert pesos(1) == "1 peso"
    assert pesos(0) == "0 pesos"
    assert pesos(1250000) == "1.250.000 pesos"
    assert pesos(3500.0) == "3.500 pesos"


def test_unidades():
    assert unidades(1) == "1 unidad"
    assert unidades(3) == "3 unidades"
    assert unidades(0) == "0 unidades"


def test_nombre_hablado_sin_simbolos():
    assert nombre_hablado("Agua / jugo embotellado") == "Agua o jugo embotellado"
    assert nombre_hablado("Snack (papas, galletas)") == "Snack, papas, galletas"
    assert nombre_hablado("Gaseosa en lata") == "Gaseosa en lata"
    assert nombre_hablado("leche_entera") == "leche entera"   # nombres tomados de las clases del detector


def test_hace_cuanto():
    assert hace_cuanto(10) == "hace un momento"
    assert hace_cuanto(60) == "hace 1 minuto"
    assert hace_cuanto(5 * 60 + 20) == "hace 5 minutos"
    assert hace_cuanto(3600) == "hace 1 hora"
    assert hace_cuanto(3 * 3600 + 100) == "hace 3 horas"
    assert hace_cuanto(86400) == "hace 1 día"
    assert hace_cuanto(3 * 86400) == "hace 3 días"


def test_existencias_de_un_producto():
    r = construir_respuesta("existencias", entidades(LATA), {"productos": PRODUCTOS})
    assert r == "De Gaseosa en lata hay 1 unidad en la vitrina."


def test_existencias_de_un_producto_agotado():
    cafe = {"id": 3, "nombre": "Café para llevar", "categoria": "vaso"}
    r = construir_respuesta("existencias", entidades(cafe), {"productos": PRODUCTOS})
    assert "agotado" in r.lower() or "0 unidades" in r


def test_existencias_de_todos():
    r = construir_respuesta("existencias", entidades(), {"productos": PRODUCTOS})
    assert "14 unidades" in r
    assert "Agua o jugo embotellado, 5 unidades" in r
    assert "Snack, papas, galletas, 8 unidades" in r


def test_existencias_sin_productos():
    r = construir_respuesta("existencias", entidades(), {"productos": []})
    assert "no hay productos" in r.lower()


def test_ventas_de_un_producto():
    r = construir_respuesta("ventas", entidades(LATA, HOY), {"ventas": VENTAS})
    assert r == "Hoy se vendió 1 unidad de Gaseosa en lata, por 3.000 pesos."


def test_ventas_totales_del_periodo():
    r = construir_respuesta("ventas", entidades(None, SEMANA), {"ventas": VENTAS})
    assert "En los últimos 7 días se vendieron 4 unidades" in r
    assert "13.500 pesos" in r


def test_ventas_ayer_y_total():
    r = construir_respuesta("ventas", entidades(None, {"clave": "ayer", "etiqueta": "Ayer", "dias": 1}), {"ventas": VENTAS})
    assert r.startswith("Ayer se vendieron 4 unidades")
    r = construir_respuesta("ventas", entidades(None, TOTAL), {"ventas": VENTAS})
    assert r.startswith("En total se han vendido 4 unidades")


def test_ventas_en_cero():
    r = construir_respuesta("ventas", entidades(None, HOY), {"ventas": SIN_VENTAS})
    assert r == "Hoy no se ha registrado ninguna venta."
    r = construir_respuesta("ventas", entidades(LATA, HOY), {"ventas": SIN_VENTAS})
    assert r == "Hoy no se ha vendido ninguna unidad de Gaseosa en lata."


def test_mas_vendido():
    r = construir_respuesta("mas_vendido", entidades(None, HOY), {"ventas": VENTAS})
    assert r == "El producto más vendido hoy es Agua o jugo embotellado, con 3 unidades."


def test_mas_vendido_sin_ventas():
    r = construir_respuesta("mas_vendido", entidades(None, HOY), {"ventas": SIN_VENTAS})
    assert "no hay ventas" in r.lower()


def test_stock_bajo():
    r = construir_respuesta("stock_bajo", entidades(), {"productos": PRODUCTOS})
    assert "2 productos" in r
    assert "Gaseosa en lata, con 1 unidad" in r
    assert "Café para llevar, con 0 unidades" in r
    assert "Snack" not in r


def test_stock_bajo_ninguno():
    ok = [{**p, "cantidad": 10} for p in PRODUCTOS]
    r = construir_respuesta("stock_bajo", entidades(), {"productos": ok})
    assert "suficientes" in r


def test_stock_bajo_de_un_producto():
    r = construir_respuesta("stock_bajo", entidades(LATA), {"productos": PRODUCTOS})
    assert "Gaseosa en lata" in r and "1 unidad" in r and "3 unidades" in r and "reponer" in r
    snack = {"id": 4, "nombre": "Snack (papas, galletas)", "categoria": "paquete"}
    r = construir_respuesta("stock_bajo", entidades(snack), {"productos": PRODUCTOS})
    assert "suficientes" in r or "no necesita" in r.lower()


def test_precio_de_un_producto():
    r = construir_respuesta("precio", entidades(LATA), {"productos": PRODUCTOS})
    assert r == "Gaseosa en lata cuesta 3.000 pesos."


def test_precio_de_todos():
    r = construir_respuesta("precio", entidades(), {"productos": PRODUCTOS})
    assert "Agua o jugo embotellado, 3.500 pesos" in r
    assert "Café para llevar, 4.000 pesos" in r


def test_ultimo_movimiento():
    ultimo = {"tipo": "venta", "cantidad": 1, "nombre": "Gaseosa en lata", "hace_segundos": 300}
    r = construir_respuesta("ultimo_movimiento", entidades(), {"ultimo": ultimo})
    assert r == "El último movimiento fue una venta de 1 unidad de Gaseosa en lata, hace 5 minutos."
    ultimo = {"tipo": "reposicion", "cantidad": 4, "nombre": "Café para llevar", "hace_segundos": 7200}
    r = construir_respuesta("ultimo_movimiento", entidades(), {"ultimo": ultimo})
    assert "una reposición de 4 unidades de Café para llevar, hace 2 horas" in r


def test_ultimo_movimiento_ajuste_con_signo():
    ultimo = {"tipo": "ajuste", "cantidad": -2, "nombre": "Gaseosa en lata", "hace_segundos": 10}
    r = construir_respuesta("ultimo_movimiento", entidades(), {"ultimo": ultimo})
    assert "ajuste" in r and "2 unidades" in r and "-" not in r


def test_ultimo_movimiento_inexistente():
    r = construir_respuesta("ultimo_movimiento", entidades(), {"ultimo": None})
    assert "todavía no" in r.lower()


def test_saludo_ayuda_agradecimiento_y_desconocida():
    assert construir_respuesta("saludo", entidades(), {}).startswith("Hola")
    assert "existencias" in construir_respuesta("ayuda", entidades(), {})
    assert "gusto" in construir_respuesta("agradecimiento", entidades(), {})
    r = construir_respuesta("desconocida", entidades(), {})
    assert "no" in r.lower() and "cuántas" in r.lower()


@pytest.mark.parametrize("intencion", ["existencias", "ventas", "mas_vendido", "stock_bajo", "precio",
                                       "ultimo_movimiento", "saludo", "ayuda", "agradecimiento", "desconocida"])
def test_las_respuestas_no_tienen_simbolos(intencion):
    datos = {"productos": PRODUCTOS, "ventas": VENTAS,
             "ultimo": {"tipo": "venta", "cantidad": 1, "nombre": "Snack (papas, galletas)", "hace_segundos": 5}}
    for ent in (entidades(), entidades(LATA, HOY)):
        r = construir_respuesta(intencion, ent, datos)
        assert not re.search(r"[$%/()*#_=<>\[\]{}¿¡]", r), r
