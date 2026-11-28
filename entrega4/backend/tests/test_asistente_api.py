"""Router del asistente probado con una base SQLite temporal (nunca PostgreSQL)."""

import os
import tempfile
from datetime import datetime, timedelta
from decimal import Decimal

import pytest

# La URL debe fijarse antes de importar la aplicación: db.py crea el motor al importarse.
os.environ["DB_URL"] = f"sqlite:///{tempfile.mkdtemp()}/prueba_asistente.db"

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.app.db import Base, SesionBD, engine  # noqa: E402
from backend.app.models import Inventario, Movimiento, Producto  # noqa: E402
from backend.app.routers import asistente  # noqa: E402

if engine.dialect.name != "sqlite":  # protección: estas pruebas jamás deben tocar otra base
    pytest.skip("las pruebas del asistente solo usan SQLite", allow_module_level=True)

CLAVES_RESPUESTA = {"texto", "intencion", "confianza", "alternativas", "entidades", "respuesta"}


@pytest.fixture(scope="module")
def cliente():
    Base.metadata.create_all(engine, tables=[Producto.__table__, Inventario.__table__, Movimiento.__table__])
    ahora = datetime.now()
    with SesionBD() as bd:
        catalogo = [(0, "botella", "Agua / jugo embotellado", 3500, 5, 3), (1, "lata", "Gaseosa en lata", 3000, 1, 3),
                    (2, "vaso", "Café para llevar", 4000, 0, 2), (3, "paquete", "Snack (papas, galletas)", 2500, 8, 3),
                    (4, "fruta", "Fruta (manzana, banano, naranja)", 1500, 6, 3)]
        for i, (clase, cat, nombre, precio, cantidad, minimo) in enumerate(catalogo, start=1):
            bd.add(Producto(id=i, clase_id=clase, categoria_yolo=cat, nombre=nombre, precio=Decimal(precio)))
            bd.add(Inventario(producto_id=i, cantidad=cantidad, stock_minimo=minimo))
        bd.add_all([
            Movimiento(producto_id=2, tipo="venta", cantidad=2, precio_unitario=Decimal(3000),
                       fecha_hora=ahora - timedelta(minutes=5), origen="vision"),
            Movimiento(producto_id=1, tipo="venta", cantidad=3, precio_unitario=Decimal(3500),
                       fecha_hora=ahora - timedelta(days=1), origen="vision"),
            Movimiento(producto_id=1, tipo="venta", cantidad=1, precio_unitario=Decimal(3500),
                       fecha_hora=ahora - timedelta(days=3), origen="vision"),
        ])
        bd.commit()
    app = FastAPI()
    app.include_router(asistente.router)
    return TestClient(app)


def preguntar(cliente, texto):
    r = cliente.post("/api/asistente/preguntar", json={"texto": texto})
    assert r.status_code == 200, r.text
    return r.json()


def test_contrato_de_la_respuesta(cliente):
    r = preguntar(cliente, "cuántas latas hay")
    assert set(r) == CLAVES_RESPUESTA
    assert r["texto"] == "cuántas latas hay"
    assert r["intencion"] == "existencias"
    assert 0 < r["confianza"] <= 1
    assert len(r["alternativas"]) == 3 and set(r["alternativas"][0]) == {"intencion", "confianza"}
    assert set(r["entidades"]) == {"producto", "periodo"}
    assert r["entidades"]["producto"] == {"id": 2, "nombre": "Gaseosa en lata", "categoria": "lata"}
    assert r["respuesta"] == "De Gaseosa en lata hay 1 unidad en la vitrina."


def test_ventas_de_hoy_usa_los_movimientos(cliente):
    r = preguntar(cliente, "cuánto se vendió hoy")
    assert r["intencion"] == "ventas"
    assert r["entidades"]["periodo"] == {"clave": "hoy", "etiqueta": "Hoy", "dias": 1}
    assert r["respuesta"] == "Hoy se vendieron 2 unidades, por 6.000 pesos."


def test_ventas_de_la_semana_por_producto(cliente):
    r = preguntar(cliente, "cuántas botellas se vendieron esta semana")
    assert r["entidades"]["periodo"]["clave"] == "semana"
    assert "4 unidades de Agua o jugo embotellado" in r["respuesta"]


def test_mas_vendido_por_defecto_es_hoy(cliente):
    r = preguntar(cliente, "cuál es el producto más vendido")
    assert r["intencion"] == "mas_vendido"
    assert r["entidades"]["periodo"]["clave"] == "hoy"
    assert "Gaseosa en lata" in r["respuesta"]


def test_mas_vendido_de_ayer(cliente):
    r = preguntar(cliente, "cuál fue el producto más vendido ayer")
    assert r["entidades"]["periodo"]["clave"] == "ayer"
    assert "Agua o jugo embotellado, con 3 unidades" in r["respuesta"]


def test_stock_bajo(cliente):
    r = preguntar(cliente, "qué productos hay que reponer")
    assert r["intencion"] == "stock_bajo"
    assert "Gaseosa en lata" in r["respuesta"] and "Café para llevar" in r["respuesta"]


def test_precio_del_cafe(cliente):
    r = preguntar(cliente, "cuánto cuesta el café")
    assert r["intencion"] == "precio"
    assert r["respuesta"] == "Café para llevar cuesta 4.000 pesos."


def test_ultimo_movimiento(cliente):
    r = preguntar(cliente, "cuál fue el último movimiento")
    assert r["intencion"] == "ultimo_movimiento"
    assert "venta de 2 unidades de Gaseosa en lata, hace 5 minutos" in r["respuesta"]


def test_saludo_y_pregunta_desconocida(cliente):
    assert preguntar(cliente, "hola buenas")["intencion"] == "saludo"
    r = preguntar(cliente, "cuál es la capital de Francia")
    assert r["intencion"] == "desconocida"
    assert "cuántas" in r["respuesta"].lower()


def test_validacion_del_texto(cliente):
    for texto in ("", "   ", "a" * 301):
        assert cliente.post("/api/asistente/preguntar", json={"texto": texto}).status_code == 422
    assert cliente.post("/api/asistente/preguntar", json={}).status_code == 422


def test_modelo(cliente):
    r = cliente.get("/api/asistente/modelo")
    assert r.status_code == 200
    m = r.json()
    assert [i["clave"] for i in m["intenciones"]][:2] == ["existencias", "ventas"]
    assert all(len(i["ejemplos"]) == 3 for i in m["intenciones"])
    assert set(m["modelo"]) == {"nombre", "frases_entrenamiento", "umbral_confianza", "entrenado_en"}
    assert m["modelo"]["frases_entrenamiento"] > 200
    from backend.app.lenguaje import clasificador as clf
    assert m["modelo"]["umbral_confianza"] == clf.obtener_clasificador().umbral
    assert m["metricas"] is None or set(m["metricas"]) == {"comparacion", "prueba"}
    if m["metricas"]:
        assert set(m["metricas"]["prueba"]) == {"exactitud", "f1_macro", "frases", "por_clase", "matriz_confusion"}
