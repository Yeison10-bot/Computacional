"""MOS (Mean Opinion Score): naturalidad de cada voz según los oyentes, con intervalo de confianza del 95 %.

Lee las respuestas (oyente, muestra, puntaje 1-5) y las une con la clave oculta que dejó el subcomando tts
(muestra -> voz). Es una prueba informal: con pocos oyentes el intervalo es ancho. Se informa de dos maneras:
con todos los puntajes de la voz juntos y con la media de cada oyente (los puntajes de una misma persona no son
independientes, así que el segundo intervalo es el más prudente).
"""

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .. import config
from . import metricas
from .comparar_stt import CARPETA_EVIDENCIAS

COLUMNAS = {"oyente", "muestra", "puntaje"}
NOTA = ("Prueba informal: pocos oyentes y frases; el intervalo de confianza es ancho y no permite concluir "
        "diferencias pequeñas entre voces.")


def _carpeta_kit() -> Path:
    return config.carpeta_grabaciones() / "_muestras_tts"


def respuestas_por_defecto() -> list:
    """Los mos_*.csv del kit (la plantilla vacía y las copias que llenó cada oyente)."""
    return sorted(_carpeta_kit().glob("mos_*.csv"))


def _puntaje(texto: str):
    if not texto.isdigit() or not 1 <= int(texto) <= 5:
        raise ValueError
    return int(texto)


def leer_respuestas(rutas) -> list:
    """Filas válidas [{oyente, muestra, puntaje}]; las filas sin puntaje (plantilla vacía) se ignoran."""
    filas = []
    for ruta in map(Path, rutas):
        with open(ruta, encoding="utf-8-sig", newline="") as f:
            lector = csv.DictReader(f)
            if not COLUMNAS <= set(lector.fieldnames or []):
                raise ValueError(f"{ruta.name}: faltan columnas; se esperan {sorted(COLUMNAS)} (hay {lector.fieldnames}).")
            for n, fila in enumerate(lector, start=2):
                texto = (fila["puntaje"] or "").strip()
                if not texto:
                    continue
                try:
                    puntaje = _puntaje(texto)
                except ValueError:
                    raise ValueError(f"{ruta.name}: línea {n}: el puntaje debe ser un entero de 1 a 5 (hay {texto!r}).") from None
                filas.append({"oyente": (fila["oyente"] or "").strip() or ruta.stem, "muestra": fila["muestra"].strip(),
                              "puntaje": puntaje})
    return filas


# ---------------------------------------------------------------- códigos de la página web de la prueba

PREFIJO_CODIGO = "MOS1"


def muestras_del_kit(ruta_clave) -> list:
    """Nombres de las muestras en el orden que usa el código de la página web (orden alfabético)."""
    with open(ruta_clave, encoding="utf-8", newline="") as f:
        return sorted(fila["muestra"] for fila in csv.DictReader(f))


def leer_codigos(texto: str, muestras: list) -> dict:
    """{oyente: [filas]} a partir de los códigos «MOS1;<nombre>;<dígitos>» que entrega la página de la prueba.

    Cada dígito es el puntaje de una muestra, en el orden de `muestras` (0 = sin puntuar). El texto puede traer
    otras líneas (un chat pegado, por ejemplo): solo se leen las que contienen un código. Si un oyente aparece
    dos veces vale el último código, porque pudo revisar sus puntajes y volver a enviarlo.
    """
    por_oyente = {}
    for n, linea in enumerate(texto.splitlines(), start=1):
        inicio = linea.find(PREFIJO_CODIGO + ";")
        if inicio < 0:
            continue
        partes = linea[inicio:].strip().split(";")
        if len(partes) != 3 or not partes[1].strip():
            raise ValueError(f"Línea {n}: el código debe tener la forma {PREFIJO_CODIGO};<nombre>;<dígitos>.")
        oyente, digitos = partes[1].strip(), partes[2].strip()
        if len(digitos) != len(muestras) or any(d not in "012345" for d in digitos):
            raise ValueError(f"Línea {n} ({oyente}): se esperaban {len(muestras)} dígitos de 0 a 5 y llegaron "
                             f"{len(digitos)}. ¿Es el código de otro kit?")
        por_oyente[oyente] = [{"oyente": oyente, "muestra": m, "puntaje": int(d)}
                              for m, d in zip(muestras, digitos) if d != "0"]
    return por_oyente


def _nombre_archivo(oyente: str) -> str:
    base = "".join(c if c.isalnum() else "_" for c in oyente.lower()).strip("_")
    return f"mos_{base or 'oyente'}.csv"


def escribir_codigos(texto: str, ruta_clave, carpeta) -> list:
    """Convierte los códigos en mos_<oyente>.csv (el mismo formato que se llena a mano) y devuelve las rutas."""
    carpeta = Path(carpeta)
    rutas = []
    for oyente, filas in leer_codigos(texto, muestras_del_kit(ruta_clave)).items():
        ruta = carpeta / _nombre_archivo(oyente)
        with open(ruta, "w", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=["oyente", "muestra", "puntaje"])
            escritor.writeheader()
            escritor.writerows(filas)
        rutas.append(ruta)
    return rutas


def calcular_mos(rutas_respuestas, ruta_clave) -> dict:
    with open(ruta_clave, encoding="utf-8", newline="") as f:
        voz_de = {fila["muestra"]: fila["voz"] for fila in csv.DictReader(f)}
    filas = leer_respuestas(rutas_respuestas)
    if not filas:
        raise ValueError("No hay puntajes: llene la columna 'puntaje' de mos_<oyente>.csv (instrucciones en LEEME.txt).")
    desconocidas = sorted({f["muestra"] for f in filas} - set(voz_de))
    if desconocidas:
        raise ValueError(f"Muestras que no están en la clave: {desconocidas[:5]}. ¿Es el kit de otra ejecución de tts?")
    por_voz, por_voz_oyente = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for f in filas:
        por_voz[voz_de[f["muestra"]]].append(f["puntaje"])
        por_voz_oyente[voz_de[f["muestra"]]][f["oyente"]].append(f["puntaje"])
    voces = {voz: {"puntajes": metricas.media_ic95(p),
                   "por_oyente": metricas.media_ic95([sum(v) / len(v) for v in por_voz_oyente[voz].values()])}
             for voz, p in sorted(por_voz.items())}
    return {"tipo": "mos", "fecha": datetime.now().isoformat(timespec="seconds"), "nota": NOTA,
            "oyentes": len({f["oyente"] for f in filas}), "respuestas": len(filas), "voces": voces}


def tabla_resumen(resultado: dict) -> str:
    lineas = [f"{resultado['oyentes']} oyentes, {resultado['respuestas']} puntajes",
              f"{'voz':<28}{'MOS':>6}{'± IC95':>9}{'n':>5}"]
    for voz, v in resultado["voces"].items():
        p = v["puntajes"]
        ic = "-" if p["ic95"] is None else f"{p['ic95']:.2f}"
        lineas.append(f"{voz:<28}{p['media']:>6.2f}{ic:>9}{p['n']:>5}")
    return "\n".join(lineas)


def main(args) -> int:
    ruta_clave = Path(args.clave) if args.clave else _carpeta_kit() / "clave_oculta.csv"
    if getattr(args, "codigos", None):
        if not ruta_clave.is_file():
            print(f"No se encontró la clave del kit ({ruta_clave}). Genere el kit con el subcomando tts.")
            return 1
        try:
            texto = Path(args.codigos).read_text(encoding="utf-8-sig")
            for ruta in escribir_codigos(texto, ruta_clave, ruta_clave.parent):
                print(f"Respuestas importadas: {ruta}")
        except (OSError, ValueError) as e:
            print(f"Error: {e}")
            return 1
        rutas = args.respuestas or sorted(ruta_clave.parent.glob("mos_*.csv"))
    else:
        rutas = args.respuestas or respuestas_por_defecto()
    if not ruta_clave.is_file() or not rutas:
        print(f"No se encontró el kit de MOS en {_carpeta_kit()}.\n"
              "Genérelo con el subcomando tts, haga que los oyentes llenen mos_<nombre>.csv y vuelva a ejecutar mos.")
        return 1
    try:
        resultado = calcular_mos(rutas, ruta_clave)
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    carpeta = Path(getattr(args, "salida", None) or CARPETA_EVIDENCIAS)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / "mos.json"
    ruta.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(tabla_resumen(resultado))
    print(f"\nResultados: {ruta}")
    return 0
