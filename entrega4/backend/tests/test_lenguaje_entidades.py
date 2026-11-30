"""Extracción de entidades: producto del catálogo y periodo de tiempo."""

import pytest

from backend.app.lenguaje.entidades import extraer_periodo, extraer_producto

PRODUCTOS = [
    {"id": 1, "clase_id": 0, "categoria": "avena_original", "nombre": "Avena original"},
    {"id": 2, "clase_id": 1, "categoria": "galleta_crakena", "nombre": "Galleta Crakeña"},
    {"id": 3, "clase_id": 2, "categoria": "galleta_ducales", "nombre": "Galletas Ducales"},
    {"id": 4, "clase_id": 3, "categoria": "leche_entera", "nombre": "Leche entera"},
    {"id": 5, "clase_id": 4, "categoria": "galleta_cuca", "nombre": "Galleta Cuca"},
]


def categoria(texto, productos=PRODUCTOS):
    p = extraer_producto(texto, productos)
    return p["categoria"] if p else None


@pytest.mark.parametrize("texto,esperada", [
    ("cuántas avenas quedan", "avena_original"),
    ("cuánto cuesta la avenita", "avena_original"),
    ("hay avena original", "avena_original"),
    ("cuánta leche hay", "leche_entera"),
    ("precio de la lechita", "leche_entera"),
    ("cuántas leches quedan", "leche_entera"),
    ("cuánto vale la leche entera", "leche_entera"),
    ("cuántas cucas hay", "galleta_cuca"),
    ("cuánto cuesta la cuca", "galleta_cuca"),
    ("galletas cuca", "galleta_cuca"),
    ("cuántas galletas cuca quedan", "galleta_cuca"),
    ("cuántas crakeñas hay", "galleta_crakena"),
    ("precio de la galleta crakeña", "galleta_crakena"),
    ("cuántas galletas crakeñas tengo", "galleta_crakena"),
    ("cuántas ducales quedan", "galleta_ducales"),
    ("cuánto cuesta la ducal", "galleta_ducales"),
    ("galletas ducales", "galleta_ducales"),
])
def test_producto_por_sinonimo(texto, esperada):
    assert categoria(texto) == esperada


@pytest.mark.parametrize("texto", [
    "cuántas galletas hay", "cuántas galleta quedan", "precio de las galletas", "hay galletitas",
    "cuántas galleticas tenemos", "galletas",
])
def test_galleta_sola_no_identifica_un_producto(texto):
    # "galleta" está en tres productos: por sí sola solo da una respuesta general.
    assert extraer_producto(texto, PRODUCTOS) is None


def test_palabra_compartida_se_resuelve_con_la_marca():
    assert categoria("cuántas galletas hay de las cuca") == "galleta_cuca"
    assert categoria("la galleta ducales") == "galleta_ducales"


def test_palabra_compartida_identifica_si_solo_queda_un_producto_activo():
    # Si las otras galletas están desactivadas (no vienen del catálogo), "galletas" ya no es ambigua.
    solo_cuca = [p for p in PRODUCTOS if p["categoria"] in ("galleta_cuca", "leche_entera")]
    assert categoria("cuántas galletas hay", solo_cuca) == "galleta_cuca"


def test_producto_con_error_de_escritura():
    # Escrituras plausibles de la voz o del teclado para las marcas.
    assert categoria("cuantas craquenas hay") == "galleta_crakena"
    assert categoria("cuantas craqueñas hay") == "galleta_crakena"
    assert categoria("cuanto cuesta la lecha") == "leche_entera"
    assert categoria("cuantas avenitas quedan") == "avena_original"
    assert categoria("cuantas ducale hay") == "galleta_ducales"


def test_producto_devuelve_id_nombre_y_categoria():
    assert extraer_producto("cuántas leches hay", PRODUCTOS) == {
        "id": 4, "nombre": "Leche entera", "categoria": "leche_entera"}


def test_sin_producto():
    assert extraer_producto("cuántos productos hay", PRODUCTOS) is None
    assert extraer_producto("hola buenos días", PRODUCTOS) is None


def test_dos_productos_distintos_es_ambiguo():
    assert extraer_producto("el precio de la leche y de la avena", PRODUCTOS) is None
    assert extraer_producto("las cucas y las ducales", PRODUCTOS) is None


def test_el_mismo_producto_dos_veces_no_es_ambiguo():
    assert categoria("cuántas cucas de galleta cuca hay") == "galleta_cuca"
    assert categoria("la leche entera, o sea la leche") == "leche_entera"


def test_palabras_del_nombre_editado_en_el_catalogo():
    productos = [{"id": 4, "clase_id": 3, "categoria": "paquete", "nombre": "Empanada de pipián"}]
    assert extraer_producto("cuántas empanadas hay", productos)["id"] == 4
    assert extraer_producto("precio del pipián", productos)["id"] == 4


def test_palabras_de_relleno_del_nombre_no_cuentan():
    # "para" y "llevar" están en "Café para llevar" pero no identifican el producto.
    productos = [{"id": 3, "clase_id": 2, "categoria": "vaso", "nombre": "Café para llevar"}]
    assert extraer_producto("para llevar", productos) is None


def test_no_confunde_palabras_corrientes_con_productos():
    assert extraer_producto("muéstrame las ventas de hoy", PRODUCTOS) is None
    assert extraer_producto("qué productos tienen stock bajo", PRODUCTOS) is None
    assert extraer_producto("cuánto se vendió en las últimas ventas", PRODUCTOS) is None
    assert extraer_producto("cuál es la última salida registrada", PRODUCTOS) is None
    assert extraer_producto("cuántas unidades quedan en total", PRODUCTOS) is None


def test_plata_es_dinero_y_no_un_producto():
    assert extraer_producto("cuánta plata entró esta semana", PRODUCTOS) is None
    assert extraer_producto("cuánta plata dejaron las cucas", PRODUCTOS)["categoria"] == "galleta_cuca"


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
    assert extraer_periodo("cuántas cucas hay") is None
