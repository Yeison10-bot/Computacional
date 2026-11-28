"""Clasificador de intenciones: datos, exactitud en el conjunto de prueba y comportamiento en ejecución."""

import json

import pytest

from backend.app.lenguaje import clasificador as clf
from backend.app.lenguaje.intenciones import DESCONOCIDA, INTENCIONES
from backend.app.lenguaje.texto import normalizar

CLAVES = [i["clave"] for i in INTENCIONES]


@pytest.fixture(scope="module")
def modelo():
    return clf.entrenar_en_memoria()


def test_las_intenciones_son_las_acordadas():
    assert CLAVES == ["existencias", "ventas", "mas_vendido", "stock_bajo", "precio",
                      "ultimo_movimiento", "saludo", "ayuda", "agradecimiento"]
    for i in INTENCIONES:
        assert len(i["ejemplos"]) == 3 and i["descripcion"]


def test_el_dataset_esta_balanceado_y_la_prueba_no_repite_frases():
    frases, etiquetas = clf.cargar_frases(clf.CSV_ENTRENAMIENTO)
    prueba, etiquetas_prueba = clf.cargar_frases(clf.CSV_PRUEBA)
    for clave in CLAVES + [DESCONOCIDA]:  # `desconocida` son frases fuera de tema, como clase de rechazo
        assert 25 <= etiquetas.count(clave) <= 40, clave
        assert 8 <= etiquetas_prueba.count(clave) <= 12, clave
    assert set(etiquetas) == set(CLAVES) | {DESCONOCIDA}
    assert not ({normalizar(f) for f in frases} & {normalizar(f) for f in prueba})


def test_exactitud_en_el_conjunto_de_prueba(modelo):
    prueba, esperadas = clf.cargar_frases(clf.CSV_PRUEBA)
    obtenidas = [modelo.clasificar(f)["intencion"] for f in prueba]
    aciertos = sum(o == e for o, e in zip(obtenidas, esperadas))
    assert aciertos / len(prueba) >= 0.85


@pytest.mark.parametrize("texto,esperada", [
    ("hola", "saludo"),
    ("cuánto cuesta el café", "precio"),
    ("cuántas latas hay", "existencias"),
    ("cuál es el producto más vendido hoy", "mas_vendido"),
    ("qué productos hay que reponer", "stock_bajo"),
    ("gracias", "agradecimiento"),
])
def test_frases_tipicas(modelo, texto, esperada):
    assert modelo.clasificar(texto)["intencion"] == esperada


def test_texto_ajeno_al_dominio_es_desconocida(modelo):
    assert modelo.clasificar("cuál es la capital de Francia")["intencion"] == "desconocida"
    assert modelo.clasificar("qué tiempo hará el domingo")["intencion"] == "desconocida"


def test_confianza_baja_es_desconocida(modelo):
    # Con un umbral imposible de alcanzar, ninguna pregunta supera la confianza mínima.
    r = modelo.clasificar("cuántas latas hay", umbral=1.01)
    assert r["intencion"] == "desconocida"
    assert r["alternativas"][0]["intencion"] == "existencias"


def test_texto_vacio_es_desconocida(modelo):
    r = modelo.clasificar("¿?")
    assert r["intencion"] == "desconocida" and r["confianza"] == 0.0


def test_forma_del_resultado(modelo):
    r = modelo.clasificar("cuántas latas hay")
    assert 0.0 < r["confianza"] <= 1.0
    alt = r["alternativas"]
    assert len(alt) == 3
    assert [a["confianza"] for a in alt] == sorted((a["confianza"] for a in alt), reverse=True)
    assert alt[0]["intencion"] == r["intencion"]
    assert all(a["intencion"] in CLAVES + [DESCONOCIDA] for a in alt)


def test_el_modelo_guardado_existe_y_se_carga():
    assert clf.RUTA_MODELO.exists()
    cargado = clf.cargar_modelo()
    assert cargado is not None and cargado.origen == "archivo"
    assert cargado.clasificar("cuántas latas hay")["intencion"] == "existencias"


def test_si_el_archivo_falla_se_entrena_en_memoria(tmp_path, monkeypatch):
    corrupto = tmp_path / "intenciones.joblib"
    corrupto.write_bytes(b"no es un modelo")
    monkeypatch.setattr(clf, "RUTA_MODELO", corrupto)
    monkeypatch.setattr(clf, "_modelo", None)
    m = clf.obtener_clasificador()
    assert m.origen == "memoria"
    assert m.clasificar("hola")["intencion"] == "saludo"


def test_las_metricas_guardadas_tienen_la_forma_esperada():
    metricas = json.loads(clf.RUTA_METRICAS.read_text(encoding="utf-8"))
    assert {"comparacion", "prueba", "modelo"} <= set(metricas)
    assert len(metricas["comparacion"]) >= 3
    assert {"modelo", "exactitud_cv", "f1_macro_cv"} <= set(metricas["comparacion"][0])
    prueba = metricas["prueba"]
    assert 0 <= prueba["exactitud"] <= 1 and prueba["frases"] > 0
    etiquetas = prueba["matriz_confusion"]["etiquetas"]
    assert len(prueba["matriz_confusion"]["valores"]) == len(etiquetas)
    assert {c["intencion"] for c in prueba["por_clase"]} == set(etiquetas)
