"""Comparación de detectores de actividad de voz (VAD) y su efecto sobre Whisper.

Cuatro experimentos (docs/05_investigacion_modelos_voz.md, sección 6, punto 6):
 1. F1 por cuadros de 10 ms contra los segmentos exactos del conjunto sintético, por detector y por SNR.
 2. Tasa de clips con voz detectada en las grabaciones reales y de falsa alarma en los clips de ruido.
 3. Alucinaciones de Whisper sobre los clips de ruido, sin VAD y detrás de cada detector.
 4. WER de Whisper con y sin el recorte del VAD (el recorte no debe comerse palabras).

El audio sintético NO es voz humana: los resultados del experimento 1 siempre se rotulan como sintéticos.
"""

import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .. import errores
from . import detectores_vad, entorno, metricas, motores_stt
from .comparar_stt import CARPETA_EVIDENCIAS, _fmt, _limpiar

MODELO_POR_DEFECTO = "whisper:small"
MAXIMO_EJEMPLOS = 5
CONJUNTOS = ("grabaciones", "sintetico", "todos")


@dataclass
class Detecciones:
    """Lo que un detector encontró en cada clip (segmentos en segundos) y cuánto tardó."""

    segmentos: dict          # id del clip -> [(inicio_s, fin_s)]
    tiempo_s: float          # tiempo total de detección (sin el calentamiento)
    duracion_s: float        # duración total del audio procesado
    nombre: str = ""

    @property
    def rtf(self) -> float:
        return metricas.rtf([self.tiempo_s], [self.duracion_s])


def detectar_todo(detector, muestras) -> Detecciones:
    """Ejecuta el detector sobre cada clip; una llamada de calentamiento previa queda fuera del tiempo."""
    muestras = list(muestras)
    if muestras:
        detector.detectar(muestras[0].audio)
    segmentos, tiempo = {}, 0.0
    for m in muestras:
        t0 = time.perf_counter()
        segmentos[m.id] = [(float(i), float(f)) for i, f in detector.detectar(m.audio)]
        tiempo += time.perf_counter() - t0
    duracion = sum(len(m.audio) for m in muestras) / 16000
    return Detecciones(segmentos, tiempo, duracion, getattr(detector, "nombre", ""))


# ---------------------------------------------------------------- 1 y 2: F1, detección y falsa alarma

def f1_por_condicion(muestras, detecciones: Detecciones) -> dict:
    """F1 por cuadros por condición de ruido y global; los conteos se suman antes de calcular (no se promedian clips)."""
    conteos = defaultdict(lambda: [0, 0, 0])
    for m in muestras:
        if m.segmentos_voz is None:
            continue
        r = metricas.f1_vad(detecciones.segmentos[m.id], m.segmentos_voz, len(m.audio) / 16000)
        for clave in (m.condicion, "global"):
            for k, campo in enumerate(("tp", "fp", "fn")):
                conteos[clave][k] += r[campo]
    return {clave: metricas.f1_desde_conteos(*v) for clave, v in conteos.items()}


def tasa_deteccion(muestras, detecciones: Detecciones) -> dict:
    """Parte de los clips donde el detector encontró alguna voz (en grabaciones reales debería ser todos)."""
    con_voz = sum(1 for m in muestras if detecciones.segmentos[m.id])
    return {"clips": len(muestras), "con_voz": con_voz, "tasa": con_voz / len(muestras) if muestras else math.nan}


def falsa_alarma(clips_ruido, detecciones: Detecciones) -> dict:
    """Parte de los clips SIN voz donde el detector igualmente encontró voz, y el detalle por tipo de ruido."""
    por_tipo = defaultdict(lambda: {"clips": 0, "con_voz": 0})
    for m in clips_ruido:
        t = por_tipo[m.metadatos.get("tipo", "otro")]
        t["clips"] += 1
        t["con_voz"] += bool(detecciones.segmentos[m.id])
    resumen = tasa_deteccion(clips_ruido, detecciones)
    return {**resumen, "por_tipo": dict(por_tipo)}


# ---------------------------------------------------------------- 3: alucinaciones

def _audio_para_whisper(muestra, detecciones):
    """Lo que Whisper recibe: el clip entero (sin VAD) o el recorte del detector; None si no se oyó voz."""
    if detecciones is None:
        return muestra.audio
    segmentos = detecciones.segmentos[muestra.id]
    return detectores_vad.recortar_segmentos(muestra.audio, segmentos) if segmentos else None


def alucinaciones(clips_ruido, detecciones, motor) -> dict:
    """Clips sin voz para los que Whisper devuelve texto. Con VAD, si no hay voz no se llama al reconocedor."""
    con_texto, ejemplos, llamadas = 0, [], 0
    for m in clips_ruido:
        audio = _audio_para_whisper(m, detecciones)
        texto = ""
        if audio is not None:
            texto = motor.transcribir(audio)
            llamadas += 1
        if metricas.normalizar_wer(texto):
            con_texto += 1
            if len(ejemplos) < MAXIMO_EJEMPLOS:
                ejemplos.append({"clip": m.id, "texto": texto.strip()})
    n = len(clips_ruido)
    return {"clips": n, "con_texto": con_texto, "tasa": con_texto / n if n else math.nan,
            "llamadas_al_reconocedor": llamadas, "ejemplos": ejemplos}


# ---------------------------------------------------------------- 4: WER con y sin recorte

def _wer_cer(filas) -> dict:
    refs, hips = [f[0] for f in filas], [f[1] for f in filas]
    return {"wer": metricas.wer(refs, hips), "cer": metricas.cer(refs, hips), "n_clips": len(filas)}


def _resumen_wer(filas_por_condicion) -> dict:
    todas = [f for filas in filas_por_condicion.values() for f in filas]
    return {"global": _wer_cer(todas),
            "por_condicion": {c: _wer_cer(filas) for c, filas in filas_por_condicion.items()}}


def wer_con_y_sin_recorte(muestras, detecciones: Detecciones, motor) -> dict:
    """WER del mismo Whisper con el clip entero y con el recorte del VAD. Sin voz detectada, el texto queda vacío."""
    sin, con = defaultdict(list), defaultdict(list)
    sin_voz = 0
    for m in muestras:
        sin[m.condicion].append((m.texto, motor.transcribir(m.audio)))
        recorte = _audio_para_whisper(m, detecciones)
        if recorte is None:
            sin_voz += 1
        con[m.condicion].append((m.texto, "" if recorte is None else motor.transcribir(recorte)))
    return {"detector": detecciones.nombre, "sin_vad": _resumen_wer(sin),
            "con_vad": {**_resumen_wer(con), "clips_sin_voz_detectada": sin_voz}}


# ---------------------------------------------------------------- recorrido completo

def _crear_detectores(fabricas) -> tuple:
    """(detectores listos, estado por detector); uno que no se puede crear queda con su motivo y los demás siguen."""
    listos, estados = {}, {}
    for nombre, fabrica in fabricas.items():
        try:
            listos[nombre] = fabrica()
            estados[nombre] = {"estado": "ok", "parametros": getattr(listos[nombre], "parametros", {})}
        except errores.BibliotecaNoInstalada as e:
            estados[nombre] = {"estado": "no instalado", "detalle": str(e)}
        except Exception as e:  # un detector roto no debe tirar toda la comparación
            estados[nombre] = {"estado": "error", "detalle": f"{type(e).__name__}: {e}"}
    return listos, estados


def ejecutar(sintetico, grabaciones, ruido, fabricas_detectores, fabrica_motor, modelo: str = MODELO_POR_DEFECTO,
             dispositivo: str = "auto", semilla: int = 42) -> dict:
    """Corre los cuatro experimentos con los conjuntos dados (cualquiera puede estar vacío)."""
    detectores, estados = _crear_detectores(fabricas_detectores)
    conjuntos_ = {"sintetico": list(sintetico), "grabaciones": list(grabaciones), "ruido": list(ruido)}
    detecciones = {nombre: {c: detectar_todo(d, m) for c, m in conjuntos_.items()} for nombre, d in detectores.items()}
    for nombre, por_conjunto in detecciones.items():
        total_t = sum(d.tiempo_s for d in por_conjunto.values())
        total_d = sum(d.duracion_s for d in por_conjunto.values())
        estados[nombre]["rtf"] = metricas.rtf([total_t], [total_d])

    resultado = {
        "tipo": "vad", "semilla": semilla, "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo_whisper": modelo, "maquina": entorno.info_maquina(dispositivo),
        "conjuntos": {c: len(m) for c, m in conjuntos_.items()},
        "detectores": estados,
        "f1_sintetico": {n: f1_por_condicion(conjuntos_["sintetico"], d["sintetico"])
                         for n, d in detecciones.items()} if conjuntos_["sintetico"] else {},
        "deteccion_grabaciones": {n: tasa_deteccion(conjuntos_["grabaciones"], d["grabaciones"])
                                  for n, d in detecciones.items()} if conjuntos_["grabaciones"] else {},
        "falsa_alarma_ruido": {n: falsa_alarma(conjuntos_["ruido"], d["ruido"])
                               for n, d in detecciones.items()} if conjuntos_["ruido"] else {},
        "alucinaciones": {}, "wer_recorte": {},
    }

    datos_wer = conjuntos_["grabaciones"] or conjuntos_["sintetico"]
    if conjuntos_["ruido"] or datos_wer:
        try:
            motor = fabrica_motor(modelo, dispositivo)
            motor.transcribir(next(iter(datos_wer or conjuntos_["ruido"])).audio)   # calentamiento, sin medir
        except (errores.ModeloNoDisponible, errores.ModeloDesconocido) as e:
            estado = {"estado": "no instalado" if isinstance(e, errores.BibliotecaNoInstalada) else "no disponible",
                      "detalle": str(e)}
            resultado["alucinaciones"] = estado if conjuntos_["ruido"] else {}
            resultado["wer_recorte"] = estado if datos_wer else {}
            return _limpiar(resultado)
        resultado["dispositivo_whisper"] = getattr(motor, "dispositivo", dispositivo)
        if conjuntos_["ruido"]:
            resultado["alucinaciones"] = {"sin_vad": alucinaciones(conjuntos_["ruido"], None, motor)}
            for nombre, d in detecciones.items():
                resultado["alucinaciones"][nombre] = alucinaciones(conjuntos_["ruido"], d["ruido"], motor)
        if datos_wer:
            clave = "grabaciones" if conjuntos_["grabaciones"] else "sintetico"
            elegido = "silero-vad" if "silero-vad" in detecciones else next(iter(detecciones), None)
            resultado["wer_recorte"] = {"conjunto": clave, "sintetico": clave == "sintetico", "modelo": modelo}
            if elegido is None:
                resultado["wer_recorte"].update(estado="sin detectores")
            else:
                resultado["wer_recorte"].update(wer_con_y_sin_recorte(datos_wer, detecciones[elegido][clave], motor))
    return _limpiar(resultado)


def escribir_salida(resultado: dict, carpeta_evidencias=None) -> Path:
    carpeta = Path(carpeta_evidencias or CARPETA_EVIDENCIAS)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / "vad.json"
    ruta.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


def tabla_resumen(resultado: dict) -> str:
    """Texto para la consola: F1 por SNR, falsas alarmas, alucinaciones y WER con/sin recorte."""
    c = resultado["conjuntos"]
    lineas = [f"Clips: sintético {c['sintetico']} (SINTÉTICO, no es voz humana), grabaciones {c['grabaciones']}, "
              f"ruido {c['ruido']}",
              "", f"{'detector':<12}{'estado':<13}{'RTF':>8}{'F1 global':>11}{'falsa alarma':>14}{'detecta grab.':>15}"]
    for nombre, e in resultado["detectores"].items():
        if e["estado"] != "ok":
            lineas.append(f"{nombre:<12}{e['estado']:<13}{e.get('detalle', '')[:80]}")
            continue
        f1 = resultado["f1_sintetico"].get(nombre, {}).get("global", {}).get("f1")
        fa = resultado["falsa_alarma_ruido"].get(nombre, {}).get("tasa")
        dg = resultado["deteccion_grabaciones"].get(nombre, {}).get("tasa")
        lineas.append(f"{nombre:<12}{'ok':<13}{_fmt(e.get('rtf'), '{:.4f}'):>8}{_fmt(f1):>11}{_fmt(fa, '{:.2f}'):>14}"
                      f"{_fmt(dg, '{:.2f}'):>15}")
    condiciones = list(dict.fromkeys(k for por in resultado["f1_sintetico"].values() for k in por if k != "global"))
    if condiciones:
        lineas += ["", "F1 por condición (sintético)", f"{'detector':<12}" + "".join(f"{k:>9}" for k in condiciones)]
        for nombre, por in resultado["f1_sintetico"].items():
            lineas.append(f"{nombre:<12}" + "".join(f"{_fmt(por.get(k, {}).get('f1')):>9}" for k in condiciones))
    alu = resultado["alucinaciones"]
    if alu and "estado" not in alu:
        lineas += ["", f"Alucinaciones de {resultado['modelo_whisper']} en clips sin voz",
                   f"{'detrás de':<12}{'con texto':>10}{'de':>5}{'tasa':>8}"]
        for nombre, a in alu.items():
            lineas.append(f"{nombre:<12}{a['con_texto']:>10}{a['clips']:>5}{_fmt(a['tasa'], '{:.2f}'):>8}")
        ejemplos = [e["texto"] for e in alu.get("sin_vad", {}).get("ejemplos", [])]
        if ejemplos:
            lineas.append("Ejemplos sin VAD: " + " | ".join(ejemplos))
    w = resultado["wer_recorte"]
    if w and "estado" not in w:
        etiqueta = " (SINTÉTICO)" if w["sintetico"] else ""
        lineas += ["", f"WER con y sin recorte, {w['modelo']}, {w['conjunto']}{etiqueta}, detector {w['detector']}",
                   f"  sin VAD: {_fmt(w['sin_vad']['global']['wer'])}   con VAD: {_fmt(w['con_vad']['global']['wer'])}"
                   f"   clips sin voz detectada: {w['con_vad']['clips_sin_voz_detectada']}"]
    for clave, titulo in (("alucinaciones", "alucinaciones"), ("wer_recorte", "WER con recorte")):
        if resultado[clave] and "estado" in resultado[clave]:
            lineas.append(f"{titulo}: {resultado[clave]['estado']} ({resultado[clave].get('detalle', '')[:80]})")
    return "\n".join(lineas)


def main(args) -> int:
    from . import conjuntos

    sintetico = conjuntos.cargar("sintetico", limite=args.limite, semilla=args.semilla) \
        if args.conjunto in ("sintetico", "todos") else []
    grab = conjuntos.cargar("grabaciones", limite=args.limite, frases=getattr(args, "frases", "prueba")) \
        if args.conjunto in ("grabaciones", "todos") else []
    ruido = conjuntos.cargar("ruido", semilla=args.semilla)
    resultado = ejecutar(sintetico, grab, ruido, detectores_vad.FABRICAS, motores_stt.crear_motor,
                         modelo=args.modelo, dispositivo=args.dispositivo, semilla=args.semilla)
    ruta = escribir_salida(resultado, carpeta_evidencias=getattr(args, "salida", None))
    print(tabla_resumen(resultado))
    print(f"\nResultados: {ruta}")
    return 0
