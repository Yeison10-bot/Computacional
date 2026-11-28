"""El umbral de confianza se elige solo con datos de entrenamiento y es el que usa la aplicación."""

import json

import pytest

from backend.app.lenguaje import clasificador as clf
from backend.app.lenguaje import entrenar
from backend.app.lenguaje.intenciones import DESCONOCIDA


@pytest.fixture(scope="module")
def eleccion():
    frases, etiquetas = clf.cargar_frases(clf.CSV_ENTRENAMIENTO)
    return entrenar.elegir_umbral(frases, etiquetas, clf.MODELO_POR_DEFECTO)


def test_el_umbral_elegido_sale_de_la_rejilla(eleccion):
    umbral, barrido = eleccion
    assert umbral in entrenar.GRILLA_UMBRAL
    assert [b["umbral"] for b in barrido] == list(entrenar.GRILLA_UMBRAL)
    assert {"umbral", "exactitud", "f1_macro"} <= set(barrido[0])


def test_el_umbral_es_el_de_mayor_f1_y_en_empate_el_menor(eleccion):
    umbral, barrido = eleccion
    mejor = max(b["f1_macro"] for b in barrido)
    assert umbral == min(b["umbral"] for b in barrido if b["f1_macro"] == mejor)


def test_la_seleccion_solo_recibe_datos_de_entrenamiento():
    # La firma no admite el conjunto de prueba: solo frases y etiquetas de entrenamiento.
    import inspect
    assert list(inspect.signature(entrenar.elegir_umbral).parameters) == ["frases", "etiquetas", "nombre"]


def test_el_umbral_por_defecto_es_el_del_modelo():
    m = clf.entrenar_en_memoria()
    assert m.umbral == clf.UMBRAL_CONFIANZA  # sin barrido, el modelo usa la constante de respaldo
    m.umbral = 1.01
    assert m.clasificar("cuántas latas hay")["intencion"] == DESCONOCIDA
    m.umbral = 0.0
    assert m.clasificar("cuántas latas hay")["intencion"] == "existencias"
    # Un umbral explícito sigue mandando sobre el del modelo.
    assert m.clasificar("cuántas latas hay", umbral=1.01)["intencion"] == DESCONOCIDA


def test_el_umbral_se_guarda_con_el_modelo_y_se_carga(tmp_path, monkeypatch):
    m = clf.entrenar_en_memoria()
    m.umbral = 0.35
    ruta = tmp_path / "intenciones.joblib"
    clf.guardar_modelo(m, ruta)
    monkeypatch.setattr(clf, "RUTA_MODELO", ruta)
    assert clf.cargar_modelo().umbral == 0.35


def test_el_modelo_y_las_metricas_guardadas_coinciden_en_el_umbral():
    metricas = json.loads(clf.RUTA_METRICAS.read_text(encoding="utf-8"))
    cargado = clf.cargar_modelo()
    assert cargado.umbral == metricas["modelo"]["umbral_confianza"]
    assert cargado.umbral in entrenar.GRILLA_UMBRAL
    assert "barrido_umbral_cv" in metricas and "barrido_umbral" not in metricas
    assert [b["umbral"] for b in metricas["barrido_umbral_cv"]] == list(entrenar.GRILLA_UMBRAL)
