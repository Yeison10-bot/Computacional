"""Comparación de motores de reconocimiento de voz con el mismo recorrido que la aplicación.

Por cada clip: recorte con Silero VAD -> reconocedor -> clasificador de intenciones -> producto. Se mide, por
configuración y por condición de ruido: WER, CER, RTF y latencia, exactitud de intención (con el texto
reconocido y con el texto de referencia, que es el límite superior), exactitud de producto y recall de las
palabras del dominio.

Tiempos: el VAD se calcula una sola vez por clip (es igual para todos los motores) y NO entra en el RTF; el RTF
es tiempo del reconocedor / duración del audio que recibe. Una llamada de calentamiento por motor queda fuera de
los tiempos y la carga del modelo se mide aparte.
"""

import ast
import csv
import gc
import json
import math
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ...config import RAIZ
from .. import config, errores, vad
from . import entorno, metricas, motores_stt

CARPETA_EVIDENCIAS = RAIZ / "docs" / "evidencias" / "voz"
COLUMNAS_DETALLE = ["config", "id", "condicion", "conjunto", "referencia", "hipotesis", "wer", "tiempo_s", "duracion_s",
                    "intencion_esperada", "intencion_predicha", "intencion_referencia", "producto_ref", "producto_hip"]


def cargar_catalogo() -> list:
    """Los 5 productos que crea database/crear_bd.py, leídos de su lista CATALOGO sin importar el módulo.

    Importarlo abriría la conexión a PostgreSQL (crea el motor de SQLAlchemy al cargar); la lista es un literal.
    """
    arbol = ast.parse((RAIZ / "database" / "crear_bd.py").read_text(encoding="utf-8"))
    for nodo in arbol.body:
        if isinstance(nodo, ast.Assign) and any(getattr(t, "id", "") == "CATALOGO" for t in nodo.targets):
            return [{"id": i, "clase_id": clase_id, "categoria": categoria, "nombre": nombre,
                     "precio": precio}
                    for i, (clase_id, categoria, nombre, precio) in enumerate(ast.literal_eval(nodo.value), start=1)]
    raise RuntimeError("No se encontró CATALOGO en database/crear_bd.py")


class Clip:
    """Una muestra con su audio ya recortado por el VAD (lo que recibiría el reconocedor)."""

    def __init__(self, muestra, resultado_vad):
        self.muestra = muestra
        self.hay_voz = resultado_vad.hay_voz
        self.audio = resultado_vad.audio
        self.duracion_s = len(self.audio) / vad.FRECUENCIA


def preparar_clips(muestras, detector) -> list:
    return [Clip(m, vad.analizar(m.audio, detector)) for m in muestras]


def _nombre_producto(texto, productos, extraer):
    p = extraer(texto, productos)
    return p["nombre"] if p else None


def _limpiar(valor):
    """NaN -> None (JSON válido) y redondeo para que los archivos sean legibles."""
    if isinstance(valor, float):
        return None if math.isnan(valor) else round(valor, 4)
    if isinstance(valor, dict):
        return {k: _limpiar(v) for k, v in valor.items()}
    if isinstance(valor, list):
        return [_limpiar(v) for v in valor]
    return valor


def _media(valores):
    return sum(valores) / len(valores) if valores else math.nan


def resumir(filas, detalle: bool = True) -> dict:
    """Métricas de un grupo de filas (una por clip). `detalle` añade las sustituciones y el recall por palabra."""
    refs, hips = [f["referencia"] for f in filas], [f["hipotesis"] for f in filas]
    con_voz = [f for f in filas if f["duracion_s"] > 0]
    tiempos = [f["tiempo_s"] for f in con_voz]
    con_producto = [f for f in filas if f["producto_ref"] is not None]
    dominio = metricas.recall_dominio(refs, hips)
    res = {
        "n_clips": len(filas),
        "clips_sin_voz": len(filas) - len(con_voz),
        "wer": metricas.wer(refs, hips),
        "cer": metricas.cer(refs, hips),
        "rtf": metricas.rtf(tiempos, [f["duracion_s"] for f in con_voz]),
        **{f"latencia_{k}": v for k, v in metricas.latencias(tiempos).items()},
        "intencion_exactitud": _media([f["intencion_predicha"] == f["intencion_esperada"] for f in filas]),
        "intencion_exactitud_referencia": _media([f["intencion_referencia"] == f["intencion_esperada"] for f in filas]),
        "producto_exactitud": _media([f["producto_hip"] == f["producto_ref"] for f in con_producto]),
        "producto_n": len(con_producto),
        "recall_dominio": dominio["recall"],
        "palabras_dominio_n": dominio["total"],
    }
    if detalle:
        res["recall_dominio_por_palabra"] = dominio["por_palabra"]
        res["sustituciones_top"] = metricas.sustituciones_top(refs, hips, n=10)
    return res


def _evaluar_motor(motor, clips, referencias_extra, clasificar, productos, extraer, config_) -> tuple:
    """Carga el motor, lo calienta y lo mide sobre todos los clips. Devuelve (resumen del motor, filas)."""
    motor.descargar()                                # la descarga no cuenta como tiempo de carga
    t0 = time.perf_counter()
    motor._cargar()
    carga_s = time.perf_counter() - t0
    primero = clips[0]
    motor.transcribir(primero.audio if primero.hay_voz else primero.muestra.audio)   # calentamiento, sin medir

    filas = []
    for clip in clips:
        m = clip.muestra
        if clip.hay_voz:                              # como la aplicación: sin voz no se llama al reconocedor
            t0 = time.perf_counter()
            hipotesis = motor.transcribir(clip.audio)
            tiempo = time.perf_counter() - t0
        else:
            hipotesis, tiempo = "", 0.0
        extra = referencias_extra[m.id]
        filas.append({
            "config": config_, "id": m.id, "condicion": m.condicion, "conjunto": m.metadatos.get("conjunto", ""),
            "referencia": m.texto, "hipotesis": hipotesis,
            "wer": metricas.wer_frase(m.texto, hipotesis),
            "tiempo_s": tiempo, "duracion_s": clip.duracion_s if clip.hay_voz else 0.0,
            "intencion_esperada": m.intencion, "intencion_predicha": clasificar(hipotesis)["intencion"],
            "intencion_referencia": extra["intencion"], "producto_ref": extra["producto"],
            "producto_hip": _nombre_producto(hipotesis, productos, extraer),
        })
    por_condicion, por_conjunto = defaultdict(list), defaultdict(list)
    for f in filas:
        por_condicion[f["condicion"]].append(f)
        if f["conjunto"]:
            por_conjunto[f["conjunto"]].append(f)
    resumen = {"carga_s": carga_s, "global": resumir(filas),
               "por_condicion": {c: resumir(v, detalle=False) for c, v in por_condicion.items()}}
    # Grabaciones reales: el clasificador se entrenó con los textos de "entrenamiento", así que su exactitud de
    # intención solo es honesta en "prueba". El ASR es preentrenado y no vio ningún audio: su WER vale en ambos.
    if por_conjunto:
        resumen["por_conjunto"] = {c: resumir(v, detalle=False) for c, v in por_conjunto.items()}
    return resumen, filas


def ejecutar(muestras, configs, detector, clasificar=None, productos=None, fabrica_motor=None, tamano=None,
             conjunto: str = "", semilla: int = 42, dispositivo: str = "auto", extraer_producto=None) -> tuple:
    """Evalúa cada configuración sobre `muestras`. Devuelve (resultado agregado, filas de detalle por clip y motor).

    Un motor que no se puede crear o que falla queda con su "estado" y el motivo; los demás continúan.
    """
    from ...lenguaje import clasificador
    from ...lenguaje.entidades import extraer_producto as extraer_producto_real

    clasificar = clasificar or clasificador.clasificar
    productos = productos if productos is not None else cargar_catalogo()
    fabrica_motor = fabrica_motor or motores_stt.crear_motor
    tamano = tamano or motores_stt.tamano_mb
    extraer = extraer_producto or extraer_producto_real

    clips = preparar_clips(muestras, detector)
    referencias_extra = {c.muestra.id: {"intencion": clasificar(c.muestra.texto)["intencion"],
                                        "producto": _nombre_producto(c.muestra.texto, productos, extraer)}
                         for c in clips}
    resultado = {
        "tipo": "stt", "conjunto": conjunto, "sintetico": conjunto == "sintetico", "semilla": semilla,
        "fecha": datetime.now().isoformat(timespec="seconds"), "n_muestras": len(clips),
        "vad": getattr(detector, "nombre", type(detector).__name__),
        "catalogo_productos": [p["nombre"] for p in productos],
        "maquina": entorno.info_maquina(dispositivo), "configs": {},
    }
    filas = []
    for nombre in configs:
        try:
            motor = fabrica_motor(nombre, dispositivo)
            medidas, filas_motor = _evaluar_motor(motor, clips, referencias_extra, clasificar, productos, extraer, nombre)
            resultado["configs"][nombre] = {
                "estado": "ok", "motor": motor.motor, "modelo": motor.modelo, "dispositivo": motor.dispositivo,
                "tamano_mb": tamano(motor), **medidas}
            filas.extend(filas_motor)
        except errores.BibliotecaNoInstalada as e:
            resultado["configs"][nombre] = {"estado": "no instalado", "detalle": str(e)}
        except errores.ModeloNoDisponible as e:
            resultado["configs"][nombre] = {"estado": "no disponible", "detalle": str(e)}
        except Exception as e:  # un motor roto no debe tirar toda la comparación
            resultado["configs"][nombre] = {"estado": "error", "detalle": f"{type(e).__name__}: {e}"}
        motor = None
        gc.collect()                                  # libera el modelo antes de cargar el siguiente (RAM)
    return _limpiar(resultado), filas


def escribir_salidas(resultado, filas, conjunto, carpeta_evidencias=None, carpeta_resultados=None) -> tuple:
    """JSON agregado (versionado, sin audio ni detalle por clip) y CSV con una fila por clip y motor."""
    carpeta_evidencias = Path(carpeta_evidencias or CARPETA_EVIDENCIAS)
    carpeta_resultados = Path(carpeta_resultados or config.carpeta_grabaciones() / "_resultados")
    carpeta_evidencias.mkdir(parents=True, exist_ok=True)
    carpeta_resultados.mkdir(parents=True, exist_ok=True)
    ruta_json = carpeta_evidencias / f"stt_{conjunto}.json"
    ruta_json.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    ruta_csv = carpeta_resultados / f"stt_{conjunto}_detalle.csv"
    with open(ruta_csv, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS_DETALLE)
        escritor.writeheader()
        for fila in filas:
            escritor.writerow({k: ("" if (v is None or (isinstance(v, float) and math.isnan(v))) else
                                   round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()})
    return ruta_json, ruta_csv


def _fmt(valor, formato="{:.3f}"):
    return "-" if valor is None else formato.format(valor)


def tabla_resumen(resultado) -> str:
    """Tabla de texto para la consola: una fila por configuración y el WER por condición."""
    etiqueta = " (SINTÉTICO)" if resultado["sintetico"] else ""
    lineas = [f"Conjunto: {resultado['conjunto']}{etiqueta}, {resultado['n_muestras']} clips",
              f"{'config':<26}{'estado':<13}{'WER':>7}{'CER':>7}{'RTF':>7}{'lat(s)':>8}{'p90(s)':>8}"
              f"{'int.ASR':>9}{'int.ref':>9}{'prod':>7}{'dominio':>9}{'MB':>8}{'carga(s)':>9}"]
    condiciones = []
    for nombre, c in resultado["configs"].items():
        if c["estado"] != "ok":
            lineas.append(f"{nombre:<26}{c['estado']:<13}{c.get('detalle', '')[:90]}")
            continue
        g = c["global"]
        condiciones.append((nombre, c["por_condicion"]))
        lineas.append(f"{nombre:<26}{'ok':<13}{_fmt(g['wer']):>7}{_fmt(g['cer']):>7}{_fmt(g['rtf'], '{:.2f}'):>7}"
                      f"{_fmt(g['latencia_media_s'], '{:.2f}'):>8}{_fmt(g['latencia_p90_s'], '{:.2f}'):>8}"
                      f"{_fmt(g['intencion_exactitud'], '{:.2f}'):>9}{_fmt(g['intencion_exactitud_referencia'], '{:.2f}'):>9}"
                      f"{_fmt(g['producto_exactitud'], '{:.2f}'):>7}{_fmt(g['recall_dominio'], '{:.2f}'):>9}"
                      f"{_fmt(c['tamano_mb'], '{:.0f}'):>8}{_fmt(c['carga_s'], '{:.1f}'):>9}")
    if condiciones:
        nombres = list(dict.fromkeys(cond for _, por in condiciones for cond in por))
        lineas += ["", "WER por condición", f"{'config':<26}" + "".join(f"{n:>9}" for n in nombres)]
        for nombre, por in condiciones:
            lineas.append(f"{nombre:<26}" + "".join(f"{_fmt(por[n]['wer'] if n in por else None):>9}" for n in nombres))
    return "\n".join(lineas)


def main(args) -> int:
    from ..vad import DetectorSilero
    from . import conjuntos

    opciones = {"frases": getattr(args, "frases", "prueba")} if args.conjunto == "grabaciones" else {}
    muestras = conjuntos.cargar(args.conjunto, limite=args.limite, semilla=args.semilla, **opciones)
    if not muestras:
        return 0
    resultado, filas = ejecutar(muestras, args.modelos or list(motores_stt.CONFIGS), DetectorSilero(),
                                conjunto=args.conjunto, semilla=args.semilla, dispositivo=args.dispositivo)
    ruta_json, ruta_csv = escribir_salidas(resultado, filas, args.conjunto,
                                           carpeta_evidencias=getattr(args, "salida", None))
    print(tabla_resumen(resultado))
    print(f"\nResultados: {ruta_json}\nDetalle por clip: {ruta_csv}")
    return 0
