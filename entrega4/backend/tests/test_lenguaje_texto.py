"""Normalización del texto que llega del reconocimiento de voz."""

from backend.app.lenguaje.texto import normalizar


def test_minusculas_sin_tildes_ni_puntuacion():
    assert normalizar("¿Cuántas LATAS quedan?") == "cuantas latas quedan"


def test_coma_y_signos_de_exclamacion():
    assert normalizar("Café, ¡hola!") == "cafe hola"


def test_enie_se_convierte_en_n():
    assert normalizar("¿Cuánto se vendió este año?") == "cuanto se vendio este ano"


def test_espacios_repetidos():
    assert normalizar("  cuántas    latas \n hay  ") == "cuantas latas hay"


def test_palabras_de_numero_a_digitos():
    assert normalizar("ventas de los últimos siete días") == "ventas de los ultimos 7 dias"
    assert normalizar("Treinta días") == "30 dias"
    assert normalizar("dos botellas") == "2 botellas"


def test_articulos_no_se_convierten():
    # "una" y "un" son artículos casi siempre: no deben volverse el número 1.
    assert normalizar("dame una lata") == "dame una lata"


def test_separador_de_miles_en_numeros():
    assert normalizar("$3.500") == "3500"
    assert normalizar("cuesta 12.000 pesos") == "cuesta 12000 pesos"


def test_texto_vacio_o_solo_simbolos():
    assert normalizar("") == ""
    assert normalizar("¿?!...") == ""
