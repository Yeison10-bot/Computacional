"""Endpoints /api/voz con motores falsos (sin modelos ni descargas) y carpeta de grabaciones temporal."""

import os
import tempfile
from decimal import Decimal

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# La URL debe fijarse antes de importar la aplicación: db.py crea el motor al importarse (nunca PostgreSQL).
os.environ.setdefault("DB_URL", f"sqlite:///{tempfile.mkdtemp()}/prueba_voz.db")

from backend.app.db import Base, obtener_bd  # noqa: E402
from backend.app.models import Inventario, Producto  # noqa: E402
from backend.app.routers import voz as router_voz  # noqa: E402
from backend.app.voz import audio, errores, servicios  # noqa: E402
from backend.tests.audio_prueba import codificar, tono  # noqa: E402


class STTFalso:
    motor, modelo, dispositivo, cargado = "falso", "tiny", "cpu", True

    def __init__(self):
        self.recibido = None
        self.prompt = "sin llamar"

    def transcribir(self, muestras, prompt=None):
        self.recibido = muestras
        self.prompt = prompt
        return "cuántas galletas hay"


class TTSFalso:
    motor, voz, cargado = "falso", "voz-x", True

    def sintetizar(self, texto):
        self.texto = texto
        return audio.a_wav(tono(0.5))


class VADFalso:
    nombre, cargado = "falso", True

    def __init__(self, segmentos):
        self.segmentos = segmentos

    def detectar(self, muestras):
        return self.segmentos


CATALOGO = [(0, "avena_original", "Avena original", True), (1, "galleta_crakena", "Galleta Crakeña", True),
            (2, "galleta_ducales", "Galletas Ducales", True), (3, "leche_entera", "Leche entera", True),
            (4, "galleta_cuca", "Galleta Cuca", False)]


class BDRota:
    """Sesión cuya consulta falla, como una base caída."""

    def scalars(self, *_args, **_kwargs):
        raise OperationalError("select", {}, Exception("sin conexión"))


def sesiones_de_catalogo(catalogo=CATALOGO):
    """Fábrica de sesiones sobre una SQLite en memoria con el catálogo dado (nunca PostgreSQL)."""
    motor = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(motor, tables=[Producto.__table__, Inventario.__table__])
    fabrica = sessionmaker(bind=motor, expire_on_commit=False)
    with fabrica() as bd:
        for i, (clase, categoria, nombre, activo) in enumerate(catalogo, start=1):
            bd.add(Producto(id=i, clase_id=clase, categoria_yolo=categoria, nombre=nombre, precio=Decimal(1000),
                            activo=activo))
        bd.commit()
    return fabrica


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("VOZ_GRABACIONES_DIR", str(tmp_path / "voz"))
    estado = {"stt": STTFalso(), "tts": TTSFalso(), "vad": VADFalso([(4000, 20000)]), "modelos": []}

    def stt(modelo=None):
        estado["modelos"].append(modelo)
        if modelo == "no-existe":
            raise errores.ModeloDesconocido("no-existe")
        if modelo == "ausente":
            raise errores.ModeloNoDisponible("falta")
        return estado["stt"]

    monkeypatch.setattr(servicios, "stt", stt)
    monkeypatch.setattr(servicios, "tts", lambda: estado["tts"])
    monkeypatch.setattr(servicios, "vad", lambda: estado["vad"])
    app = FastAPI()
    app.include_router(router_voz.router)
    estado["sesiones"] = sesiones_de_catalogo()

    def bd():
        if estado.get("bd") is not None:
            yield estado["bd"]
            return
        with estado["sesiones"]() as sesion:
            yield sesion

    app.dependency_overrides[obtener_bd] = bd
    estado["cliente"] = TestClient(app)
    return estado


def archivo(datos, nombre="a.webm", tipo="audio/webm"):
    return {"audio": (nombre, datos, tipo)}


# ---- transcribir ----

def test_transcribir_webm(ctx):
    datos = codificar(tono(2.0, tasa=48000), "webm", "libopus")
    r = ctx["cliente"].post("/api/voz/transcribir", files=archivo(datos))
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"texto", "hay_voz", "modelo", "duracion_audio_s", "duracion_voz_s", "tiempo_s"}
    assert j["texto"] == "cuántas galletas hay" and j["hay_voz"] is True
    assert j["modelo"] == "falso/tiny"
    assert j["duracion_audio_s"] == pytest.approx(2.0, abs=0.1)
    assert j["duracion_voz_s"] == pytest.approx(1.0, abs=0.01)
    assert j["tiempo_s"] >= 0
    assert 0 < len(ctx["stt"].recibido) < 2.0 * 16000  # llegó recortado por el VAD


def test_transcribir_arma_el_prompt_con_los_productos_activos(ctx):
    r = ctx["cliente"].post("/api/voz/transcribir", files=archivo(audio.a_wav(tono(1.0))))
    assert r.status_code == 200
    prompt = ctx["stt"].prompt
    for nombre in ("Avena original", "Galleta Crakeña", "Galletas Ducales", "Leche entera"):
        assert nombre in prompt
    assert "Galleta Cuca" not in prompt  # el producto inactivo no sesga al reconocedor


def test_transcribir_sin_base_usa_el_prompt_del_motor(ctx):
    ctx["bd"] = BDRota()
    r = ctx["cliente"].post("/api/voz/transcribir", files=archivo(audio.a_wav(tono(1.0))))
    assert r.status_code == 200 and r.json()["texto"] == "cuántas galletas hay"
    assert ctx["stt"].prompt is None


def test_transcribir_sin_productos_usa_el_prompt_del_motor(ctx):
    ctx["sesiones"] = sesiones_de_catalogo([])
    ctx["cliente"].post("/api/voz/transcribir", files=archivo(audio.a_wav(tono(1.0))))
    assert ctx["stt"].prompt is None


def test_transcribir_sin_voz_no_llama_al_asr(ctx):
    ctx["vad"] = VADFalso([])
    r = ctx["cliente"].post("/api/voz/transcribir", files=archivo(audio.a_wav(tono(1.0)), "a.wav", "audio/wav"))
    assert r.status_code == 200
    assert r.json()["hay_voz"] is False and r.json()["texto"] == "" and r.json()["duracion_voz_s"] == 0
    assert ctx["stt"].recibido is None


def test_transcribir_modelo_opcional(ctx):
    datos = audio.a_wav(tono(1.0))
    ctx["cliente"].post("/api/voz/transcribir", files=archivo(datos), data={"modelo": "base"})
    ctx["cliente"].post("/api/voz/transcribir", files=archivo(datos))
    assert ctx["modelos"] == ["base", None]


def test_transcribir_modelo_desconocido_o_ausente(ctx):
    datos = audio.a_wav(tono(1.0))
    assert ctx["cliente"].post("/api/voz/transcribir", files=archivo(datos), data={"modelo": "no-existe"}).status_code == 422
    assert ctx["cliente"].post("/api/voz/transcribir", files=archivo(datos), data={"modelo": "ausente"}).status_code == 503


def test_transcribir_audio_indecodificable(ctx):
    r = ctx["cliente"].post("/api/voz/transcribir", files=archivo(b"no soy audio"))
    assert r.status_code == 400


def test_transcribir_audio_mas_de_30_s(ctx):
    r = ctx["cliente"].post("/api/voz/transcribir", files=archivo(audio.a_wav(tono(31.0))))
    assert r.status_code == 413


def test_transcribir_archivo_mas_de_10_mb(ctx):
    r = ctx["cliente"].post("/api/voz/transcribir", files=archivo(b"\x00" * (10 * 1024 * 1024 + 1)))
    assert r.status_code == 413


def test_transcribir_sin_archivo(ctx):
    assert ctx["cliente"].post("/api/voz/transcribir").status_code == 422


# ---- sintetizar ----

def test_sintetizar(ctx):
    r = ctx["cliente"].post("/api/voz/sintetizar", json={"texto": "  Hay 5 galletas.  "})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    assert r.headers["x-modelo"] == "falso/voz-x" and float(r.headers["x-tiempo-s"]) >= 0
    assert ctx["tts"].texto == "Hay 5 galletas."


@pytest.mark.parametrize("texto", ["", "   ", "a" * 501])
def test_sintetizar_texto_invalido(ctx, texto):
    assert ctx["cliente"].post("/api/voz/sintetizar", json={"texto": texto}).status_code == 422


def test_sintetizar_voz_no_disponible(ctx, monkeypatch):
    def falla(self, texto):
        raise errores.ModeloNoDisponible("sin voz")
    monkeypatch.setattr(TTSFalso, "sintetizar", falla)
    assert ctx["cliente"].post("/api/voz/sintetizar", json={"texto": "hola"}).status_code == 503


# ---- modelos ----

def test_modelos(ctx, monkeypatch):
    monkeypatch.setattr(servicios, "info", lambda: {
        "stt": {"motor": "faster-whisper", "modelo": "small", "dispositivo": "cpu", "cargado": False},
        "tts": {"motor": "piper", "voz": "es_MX-claude-high", "cargado": False},
        "vad": {"motor": "silero-vad", "cargado": False}})
    r = ctx["cliente"].get("/api/voz/modelos")
    assert r.status_code == 200 and r.json()["stt"]["modelo"] == "small"


# ---- grabaciones ----

def test_frases(ctx):
    r = ctx["cliente"].get("/api/voz/grabaciones/frases", params={"hablante": "ana"})
    j = r.json()
    assert r.status_code == 200 and j["total"] == 100 and j["grabadas"] == 0
    assert j["frases"][0]["id"] == "p001"
    r = ctx["cliente"].get("/api/voz/grabaciones/frases", params={"hablante": "ana", "conjunto": "entrenamiento"})
    assert r.json()["frases"][0]["id"] == "e001"


@pytest.mark.parametrize("params", [{"hablante": "../x"}, {"hablante": "Ana"}, {}, {"hablante": "ana", "conjunto": "otro"}])
def test_frases_parametros_invalidos(ctx, params):
    assert ctx["cliente"].get("/api/voz/grabaciones/frases", params=params).status_code == 422


def grabar(ctx, hablante="ana", frase_id="p001", conjunto="prueba", datos=None):
    datos = datos or codificar(tono(1.2, tasa=48000), "webm", "libopus")
    return ctx["cliente"].post("/api/voz/grabaciones", files=archivo(datos),
                               data={"hablante": hablante, "frase_id": frase_id, "conjunto": conjunto})


def test_ciclo_grabar_escuchar_borrar(ctx):
    r = grabar(ctx)
    assert r.status_code == 201
    j = r.json()
    assert set(j) == {"hablante", "frase_id", "duracion_s", "url"}
    assert j["duracion_s"] == pytest.approx(1.2, abs=0.1)
    assert j["url"] == "/api/voz/grabaciones/audio/ana/p001"
    estado = ctx["cliente"].get("/api/voz/grabaciones/frases", params={"hablante": "ana"}).json()
    assert estado["grabadas"] == 1 and estado["frases"][0]["grabada"] is True
    r = ctx["cliente"].get(j["url"])
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    assert ctx["cliente"].delete("/api/voz/grabaciones/ana/p001").status_code == 204
    assert ctx["cliente"].get(j["url"]).status_code == 404
    assert ctx["cliente"].delete("/api/voz/grabaciones/ana/p001").status_code == 404


def test_regrabar_reemplaza(ctx):
    grabar(ctx, datos=audio.a_wav(tono(1.0)))
    r = grabar(ctx, datos=audio.a_wav(tono(2.0)))
    assert r.status_code == 201 and r.json()["duracion_s"] == pytest.approx(2.0, abs=0.01)


def test_grabar_validaciones(ctx):
    assert grabar(ctx, hablante="../x").status_code == 422
    assert grabar(ctx, hablante="A b").status_code == 422
    assert grabar(ctx, frase_id="p999").status_code == 404
    assert grabar(ctx, frase_id="../p001").status_code == 404
    assert grabar(ctx, frase_id="e001", conjunto="prueba").status_code == 404
    assert grabar(ctx, conjunto="otro").status_code == 422
    assert grabar(ctx, datos=b"basura").status_code == 400
    assert grabar(ctx, datos=audio.a_wav(tono(31.0))).status_code == 413


def test_audio_y_borrado_validan_nombres(ctx):
    c = ctx["cliente"]
    assert c.get("/api/voz/grabaciones/audio/Ana/p001").status_code == 422
    assert c.get("/api/voz/grabaciones/audio/ana/p999").status_code == 404
    assert c.get("/api/voz/grabaciones/audio/ana/p001").status_code == 404
    assert c.delete("/api/voz/grabaciones/..%2Fx/p001").status_code in (404, 422)
    assert c.delete("/api/voz/grabaciones/ana/zzz").status_code == 404
