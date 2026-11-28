"""Almacén de grabaciones del conjunto de evaluación: validaciones y archivos en una carpeta temporal."""

import csv
import wave

import pytest

from backend.app.voz import grabaciones
from backend.tests.audio_prueba import tono


@pytest.fixture(autouse=True)
def carpeta(tmp_path, monkeypatch):
    monkeypatch.setenv("VOZ_GRABACIONES_DIR", str(tmp_path / "voz"))
    return tmp_path / "voz"


@pytest.mark.parametrize("nombre", ["ana", "juan_perez", "p-01", "a" * 30, "0"])
def test_hablante_valido(nombre):
    assert grabaciones.validar_hablante(nombre) == nombre


@pytest.mark.parametrize("nombre", ["", "Ana", "a b", "../x", "a/b", "a\\b", "..", "a" * 31, "ñandú", "x.wav", "a\n"])
def test_hablante_invalido(nombre):
    with pytest.raises(grabaciones.HablanteInvalido):
        grabaciones.validar_hablante(nombre)


def test_frases_tienen_ids_estables_y_conjuntos_separados():
    prueba = grabaciones.cargar_frases("prueba")
    entren = grabaciones.cargar_frases("entrenamiento")
    assert prueba[0].id == "p001" and entren[0].id == "e001"
    assert len({f.id for f in prueba}) == len(prueba) == 100
    assert len(entren) == 319
    assert all(f.texto and f.intencion for f in prueba + entren)
    assert grabaciones.cargar_frases("prueba")[0] == prueba[0]  # determinista


def test_conjunto_invalido():
    with pytest.raises(ValueError):
        grabaciones.cargar_frases("otro")


def test_buscar_frase():
    assert grabaciones.buscar_frase("p001").id == "p001"
    assert grabaciones.buscar_frase("e319").id == "e319"
    for malo in ["p999", "x001", "p1", "../p001", "p001/../p002", "", "p001.wav"]:
        with pytest.raises(grabaciones.FraseDesconocida):
            grabaciones.buscar_frase(malo)


def leer_metadatos(carpeta):
    with open(carpeta / "metadatos.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_guardar_crea_wav_16k_mono_y_metadatos(carpeta):
    r = grabaciones.guardar("ana", "p001", "prueba", tono(1.5))
    assert r["duracion_s"] == pytest.approx(1.5, abs=0.01)
    with wave.open(str(carpeta / "ana" / "p001.wav")) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    filas = leer_metadatos(carpeta)
    assert len(filas) == 1
    assert filas[0]["hablante"] == "ana" and filas[0]["frase_id"] == "p001" and filas[0]["conjunto"] == "prueba"
    assert filas[0]["texto"] == grabaciones.buscar_frase("p001").texto
    assert filas[0]["archivo"] == "ana/p001.wav"


def test_regrabar_reemplaza_archivo_y_fila(carpeta):
    grabaciones.guardar("ana", "p001", "prueba", tono(1.0))
    grabaciones.guardar("ana", "p002", "prueba", tono(1.0))
    grabaciones.guardar("ana", "p001", "prueba", tono(2.0))
    filas = leer_metadatos(carpeta)
    assert [(f["frase_id"], float(f["duracion_s"])) for f in filas if f["frase_id"] == "p001"] == [("p001", 2.0)]
    assert len(filas) == 2


def test_conjunto_no_coincide_con_la_frase():
    with pytest.raises(grabaciones.FraseDesconocida):
        grabaciones.guardar("ana", "e001", "prueba", tono(1.0))


def test_guardar_rechaza_hablante_con_ruta(carpeta):
    with pytest.raises(grabaciones.HablanteInvalido):
        grabaciones.guardar("../fuera", "p001", "prueba", tono(1.0))
    assert not (carpeta.parent / "fuera").exists()


def test_listado_marca_grabadas():
    grabaciones.guardar("ana", "p003", "prueba", tono(1.0))
    grabaciones.guardar("luis", "p004", "prueba", tono(1.0))
    r = grabaciones.frases_con_estado("ana", "prueba")
    assert r["total"] == 100 and r["grabadas"] == 1
    assert [f["id"] for f in r["frases"] if f["grabada"]] == ["p003"]
    assert set(r["frases"][0]) == {"id", "texto", "intencion", "grabada"}
    assert grabaciones.frases_con_estado("nadie", "prueba")["grabadas"] == 0
    assert grabaciones.frases_con_estado("ana", "entrenamiento")["grabadas"] == 0


def test_ruta_audio_y_borrar(carpeta):
    assert grabaciones.ruta_audio("ana", "p001") is None
    grabaciones.guardar("ana", "p001", "prueba", tono(1.0))
    assert grabaciones.ruta_audio("ana", "p001") == carpeta / "ana" / "p001.wav"
    assert grabaciones.borrar("ana", "p001") is True
    assert grabaciones.ruta_audio("ana", "p001") is None
    assert grabaciones.borrar("ana", "p001") is False
    assert leer_metadatos(carpeta) == []
