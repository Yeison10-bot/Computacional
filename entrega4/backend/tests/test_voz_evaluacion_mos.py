"""MOS: lectura de las respuestas de los oyentes, unión con la clave oculta y media con intervalo de confianza."""

import csv
import json

import pytest

from backend.app.voz.evaluacion import __main__ as cli
from backend.app.voz.evaluacion import mos


def escribir(ruta, columnas, filas):
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        escritor = csv.writer(f)
        escritor.writerow(columnas)
        escritor.writerows(filas)
    return ruta


@pytest.fixture
def clave(tmp_path):
    return escribir(tmp_path / "clave_oculta.csv", ["muestra", "voz", "frase_indice", "texto"],
                    [("muestra_001", "piper:a", 0, "x"), ("muestra_002", "kokoro:b", 0, "x"),
                     ("muestra_003", "piper:a", 1, "y"), ("muestra_004", "kokoro:b", 1, "y")])


def respuestas(tmp_path, oyente, puntajes, nombre=None):
    filas = [(oyente, f"muestra_00{i}", p) for i, p in enumerate(puntajes, start=1)]
    return escribir(tmp_path / (nombre or f"mos_{oyente}.csv"), ["oyente", "muestra", "puntaje"], filas)


def test_media_e_intervalo_por_voz(tmp_path, clave):
    r1 = respuestas(tmp_path, "ana", [4, 3, 5, 3])
    r2 = respuestas(tmp_path, "luis", [5, 2, 4, 3])
    r = mos.calcular_mos([r1, r2], clave)
    a, b = r["voces"]["piper:a"], r["voces"]["kokoro:b"]
    assert a["puntajes"]["media"] == pytest.approx(4.5) and a["puntajes"]["n"] == 4
    assert b["puntajes"]["media"] == pytest.approx(2.75)
    assert a["puntajes"]["ic95"] > 0
    assert r["oyentes"] == 2 and r["respuestas"] == 8
    assert a["por_oyente"]["n"] == 2 and a["por_oyente"]["media"] == pytest.approx(4.5)
    json.dumps(r)


def test_ignora_las_filas_sin_puntaje_como_la_plantilla_vacia(tmp_path, clave):
    plantilla = escribir(tmp_path / "mos_plantilla.csv", ["oyente", "muestra", "puntaje"],
                         [("", "muestra_001", ""), ("", "muestra_002", "")])
    r1 = respuestas(tmp_path, "ana", [4, 3, 5, 3])
    r = mos.calcular_mos([plantilla, r1], clave)
    assert r["respuestas"] == 4 and r["oyentes"] == 1


def test_un_solo_puntaje_no_tiene_intervalo(tmp_path, clave):
    r = mos.calcular_mos([escribir(tmp_path / "a.csv", ["oyente", "muestra", "puntaje"],
                                   [("ana", "muestra_001", 4)])], clave)
    assert r["voces"]["piper:a"]["puntajes"] == {"media": 4.0, "ic95": None, "n": 1}


@pytest.mark.parametrize("malo", ["0", "6", "abc", "3.5"])
def test_rechaza_puntajes_fuera_de_rango_con_la_linea(tmp_path, clave, malo):
    ruta = escribir(tmp_path / "a.csv", ["oyente", "muestra", "puntaje"],
                    [("ana", "muestra_001", 4), ("ana", "muestra_002", malo)])
    with pytest.raises(ValueError, match=r"a\.csv.*línea 3"):
        mos.calcular_mos([ruta], clave)


def test_rechaza_muestras_que_no_estan_en_la_clave(tmp_path, clave):
    ruta = escribir(tmp_path / "a.csv", ["oyente", "muestra", "puntaje"], [("ana", "muestra_099", 4)])
    with pytest.raises(ValueError, match="muestra_099"):
        mos.calcular_mos([ruta], clave)


def test_rechaza_un_archivo_sin_las_columnas_esperadas(tmp_path, clave):
    ruta = escribir(tmp_path / "a.csv", ["nombre", "audio"], [("ana", "m")])
    with pytest.raises(ValueError, match="columnas"):
        mos.calcular_mos([ruta], clave)


def test_sin_respuestas_explica_que_hacer(tmp_path, clave):
    with pytest.raises(ValueError, match="puntajes"):
        mos.calcular_mos([escribir(tmp_path / "a.csv", ["oyente", "muestra", "puntaje"], [("", "muestra_001", "")])],
                         clave)


def test_main_escribe_el_json_y_avisa_si_falta_el_kit(tmp_path, clave, monkeypatch, capsys):
    monkeypatch.setattr(mos, "CARPETA_EVIDENCIAS", tmp_path / "evid")
    args = cli.construir_parser().parse_args(["mos", "--respuestas", str(respuestas(tmp_path, "ana", [4, 3, 5, 3])),
                                              "--clave", str(clave)])
    assert mos.main(args) == 0
    datos = json.loads((tmp_path / "evid" / "mos.json").read_text(encoding="utf-8"))
    assert datos["tipo"] == "mos" and "informal" in datos["nota"]
    assert "piper:a" in capsys.readouterr().out
    args = cli.construir_parser().parse_args(["mos", "--clave", str(tmp_path / "no_existe.csv")])
    assert mos.main(args) == 1
    assert "tts" in capsys.readouterr().out


# ---------------------------------------------------------------- códigos de la página web

MUESTRAS = ["muestra_001", "muestra_002", "muestra_003", "muestra_004"]


def test_muestras_del_kit_en_orden_alfabetico(tmp_path):
    ruta = escribir(tmp_path / "clave.csv", ["muestra", "voz", "frase_indice", "texto"],
                    [("muestra_003", "a", 0, "x"), ("muestra_001", "b", 0, "x"), ("muestra_002", "a", 1, "y")])
    assert mos.muestras_del_kit(ruta) == ["muestra_001", "muestra_002", "muestra_003"]


def test_lee_codigos_dentro_de_un_chat_pegado_y_salta_los_ceros():
    texto = ("[29/11 21:40] Ana: listo, aquí va\n"
             "[29/11 21:41] Ana: MOS1;Ana María;4305 \n"
             "Luis: MOS1;Luis;5241\n")
    r = mos.leer_codigos(texto, MUESTRAS)
    assert list(r) == ["Ana María", "Luis"]
    assert [(f["muestra"], f["puntaje"]) for f in r["Ana María"]] == [
        ("muestra_001", 4), ("muestra_002", 3), ("muestra_004", 5)]


def test_si_un_oyente_repite_vale_el_ultimo_codigo():
    r = mos.leer_codigos("MOS1;Ana;1111\nMOS1;Ana;5555", MUESTRAS)
    assert [f["puntaje"] for f in r["Ana"]] == [5, 5, 5, 5]


@pytest.mark.parametrize("malo", ["MOS1;Ana;123", "MOS1;Ana;12345", "MOS1;Ana;1263", "MOS1;;1234", "MOS1;Ana"])
def test_rechaza_codigos_mal_formados_con_la_linea(malo):
    with pytest.raises(ValueError, match="Línea 2"):
        mos.leer_codigos("hola\n" + malo, MUESTRAS)


def test_main_importa_los_codigos_y_calcula(tmp_path, clave, monkeypatch, capsys):
    monkeypatch.setattr(mos, "CARPETA_EVIDENCIAS", tmp_path / "evid")
    codigos = tmp_path / "codigos.txt"
    codigos.write_text("MOS1;Ana;4353\nMOS1;Luis Pérez;5243\n", encoding="utf-8")
    args = cli.construir_parser().parse_args(["mos", "--clave", str(clave), "--codigos", str(codigos)])
    assert mos.main(args) == 0
    assert (tmp_path / "mos_ana.csv").is_file() and (tmp_path / "mos_luis_pérez.csv").is_file()
    datos = json.loads((tmp_path / "evid" / "mos.json").read_text(encoding="utf-8"))
    assert datos["oyentes"] == 2 and datos["respuestas"] == 8
    assert datos["voces"]["piper:a"]["puntajes"]["media"] == pytest.approx(4.5)


def test_main_con_un_codigo_de_otro_kit_falla_sin_escribir(tmp_path, clave, monkeypatch, capsys):
    monkeypatch.setattr(mos, "CARPETA_EVIDENCIAS", tmp_path / "evid")
    codigos = tmp_path / "codigos.txt"
    codigos.write_text("MOS1;Ana;43534", encoding="utf-8")
    args = cli.construir_parser().parse_args(["mos", "--clave", str(clave), "--codigos", str(codigos)])
    assert mos.main(args) == 1
    assert "otro kit" in capsys.readouterr().out
    assert not list(tmp_path.glob("mos_*.csv"))


def test_por_defecto_lee_los_mos_del_kit(tmp_path, monkeypatch):
    monkeypatch.setenv("VOZ_GRABACIONES_DIR", str(tmp_path / "voz"))
    kit = tmp_path / "voz" / "_muestras_tts"
    kit.mkdir(parents=True)
    for nombre in ("mos_plantilla.csv", "mos_ana.csv", "otra_cosa.csv"):
        (kit / nombre).write_text("x", encoding="utf-8")
    assert [p.name for p in mos.respuestas_por_defecto()] == ["mos_ana.csv", "mos_plantilla.csv"]
