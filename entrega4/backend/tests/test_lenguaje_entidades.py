"""Extracción de entidades: producto del catálogo y periodo de tiempo."""

import pytest

from backend.app.lenguaje.entidades import extraer_periodo, extraer_producto

PRODUCTOS = [
    {"id": 1, "clase_id": 0, "categoria": "botella", "nombre": "Agua / jugo embotellado"},
    {"id": 2, "clase_id": 1, "categoria": "lata", "nombre": "Gaseosa en lata"},
    {"id": 3, "clase_id": 2, "categoria": "vaso", "nombre": "Café para llevar"},
    {"id": 4, "clase_id": 3, "categoria": "paquete", "nombre": "Snack (papas, galletas)"},
    {"id": 5, "clase_id": 4, "categoria": "fruta", "nombre": "Fruta (manzana, banano, naranja)"},
]


def categoria(texto, productos=PRODUCTOS):
    p = extraer_producto(texto, productos)
    return p["categoria"] if p else None


@pytest.mark.parametrize("texto,esperada", [
    ("cuántas latas hay", "lata"),
    ("cuántas gaseosas quedan", "lata"),
    ("una coca cola", "lata"),
    ("cuánto cuesta el tinto", "vaso"),
    ("cuántos cafés hay", "vaso"),
    ("hay agua", "botella"),
    ("cuántos jugos quedan", "botella"),
    ("cuántas galletas hay", "paquete"),
    ("cuántas papas quedan", "paquete"),
    ("precio de la manzana", "fruta"),
    ("cuántos bananos hay", "fruta"),
])
def test_producto_por_sinonimo(texto, esperada):
    assert categoria(texto) == esperada


def test_producto_con_error_de_escritura():
    assert categoria("cuantas gasosas hay") == "lata"
    assert categoria("cuanto cuesta el cafee") == "vaso"
    assert categoria("cuantas botelas quedan") == "botella"


def test_producto_devuelve_id_nombre_y_categoria():
    assert extraer_producto("cuántas latas hay", PRODUCTOS) == {
        "id": 2, "nombre": "Gaseosa en lata", "categoria": "lata"}


def test_sin_producto():
    assert extraer_producto("cuántos productos hay", PRODUCTOS) is None
    assert extraer_producto("hola buenos días", PRODUCTOS) is None


def test_dos_productos_distintos_es_ambiguo():
    assert extraer_producto("el precio del agua y de la gaseosa", PRODUCTOS) is None


def test_el_mismo_producto_dos_veces_no_es_ambiguo():
    assert categoria("cuántas latas de gaseosa hay") == "lata"


def test_palabras_del_nombre_editado_en_el_catalogo():
    productos = [{"id": 4, "clase_id": 3, "categoria": "paquete", "nombre": "Empanada de pipián"}]
    assert extraer_producto("cuántas empanadas hay", productos)["id"] == 4
    assert extraer_producto("precio del pipián", productos)["id"] == 4


def test_palabras_de_relleno_del_nombre_no_cuentan():
    # "para" y "llevar" están en "Café para llevar" pero no identifican el producto.
    assert extraer_producto("para llevar", PRODUCTOS) is None


def test_no_confunde_palabras_corrientes_con_productos():
    assert extraer_producto("muéstrame las ventas de hoy", PRODUCTOS) is None
    assert extraer_producto("qué productos tienen stock bajo", PRODUCTOS) is None


def test_plata_es_dinero_y_no_la_lata():
    # "plata" se parece a "lata" en más de un 80 %, pero en Colombia significa dinero.
    assert extraer_producto("cuánta plata entró esta semana", PRODUCTOS) is None
    assert extraer_producto("cuánta plata dejaron las latas", PRODUCTOS)["categoria"] == "lata"


@pytest.mark.parametrize("texto,clave,dias", [
    ("cuánto se vendió hoy", "hoy", 1),
    ("las ventas de ayer", "ayer", 1),
    ("ventas de esta semana", "semana", 7),
    ("ventas de la semana pasada", "semana", 7),
    ("ventas de los últimos siete días", "semana", 7),
    ("ventas en 7 días", "semana", 7),
    ("cuánto se vendió este mes", "mes", 30),
    ("ventas de los últimos treinta días", "mes", 30),
    ("cuánto se ha vendido en total", "total", None),
    ("ventas históricas", "total", None),
    ("lo vendido desde siempre", "total", None),
    ("ventas totales", "total", None),
])
def test_periodo(texto, clave, dias):
    p = extraer_periodo(texto)
    assert p["clave"] == clave
    assert p["dias"] == dias
    assert p["etiqueta"]


def test_periodo_explicito_gana_sobre_total():
    assert extraer_periodo("el total de ventas de hoy")["clave"] == "hoy"


def test_sin_periodo():
    assert extraer_periodo("cuántas latas hay") is None
