"""Informe final: tablas en Markdown y gráficas a partir de los JSON de docs/evidencias/voz/.

Solo lee lo que existe: un componente sin JSON queda con la nota "Todavía no hay resultados" y el comando que lo
genera. Incluye la regla de decisión de docs/05_investigacion_modelos_voz.md (sección 6): se elige el
reconocedor de menor WER cuyo RTF en CPU sea menor que 0,5; y la pista de ajuste fino: si la exhaustividad de las
palabras del dominio del elegido, medida en grabaciones reales, es menor que 90 %, se listan las que fallan.
"""

import json
from pathlib import Path

from .comparar_stt import CARPETA_EVIDENCIAS

RTF_MAXIMO_CPU = 0.5
RECALL_MINIMO_DOMINIO = 0.9
MARGEN_WER_RECORTE = 0.01   # diferencia de WER con recorte que todavía se considera igual
CONDICIONES = ("limpio", "snr20", "snr10", "snr5", "snr0")
ARCHIVOS = {"stt_grabaciones": "stt_grabaciones.json", "stt_sintetico": "stt_sintetico.json", "vad": "vad.json",
            "tts": "tts.json", "mos": "mos.json"}
COMANDOS = {"stt": "python -m backend.app.voz.evaluacion stt --conjunto grabaciones",
            "vad": "python -m backend.app.voz.evaluacion vad", "tts": "python -m backend.app.voz.evaluacion tts",
            "mos": "python -m backend.app.voz.evaluacion mos"}
AVISO_SINTETICO = ("**SINTÉTICO**: las frases las dicen voces de Piper (que la aplicación no usa) mezcladas con "
                   "ruido artificial. Sirve para medir robustez y validar los scripts, pero no es voz humana: sus "
                   "cifras NO sustituyen a las de las grabaciones reales.")


# ---------------------------------------------------------------- lectura

def cargar_resultados(carpeta) -> tuple:
    """(datos por clave, problemas): un JSON que falta se omite; uno corrupto se omite y se informa."""
    datos, problemas = {}, []
    for clave, nombre in ARCHIVOS.items():
        ruta = Path(carpeta) / nombre
        if not ruta.is_file():
            continue
        try:
            datos[clave] = json.loads(ruta.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            problemas.append(f"{nombre}: {e}")
    return datos, problemas


# ---------------------------------------------------------------- regla de decisión

def elegir_asr(resultado_stt: dict) -> dict | None:
    """Menor WER entre las configuraciones medidas en CPU con RTF < 0,5; None si ninguna cumple."""
    candidatos = []
    for nombre, c in resultado_stt["configs"].items():
        if c.get("estado") != "ok" or c.get("dispositivo") != "cpu":
            continue
        g = c["global"]
        if g["rtf"] is not None and g["wer"] is not None and g["rtf"] < RTF_MAXIMO_CPU:
            candidatos.append({"config": nombre, "wer": g["wer"], "rtf": g["rtf"], "datos": c})
    return min(candidatos, key=lambda c: c["wer"]) if candidatos else None


def palabras_a_ajustar(config_stt: dict, umbral: float = RECALL_MINIMO_DOMINIO) -> list:
    """Palabras del dominio con exhaustividad menor que el umbral, las que más faltan primero."""
    fallan = []
    for palabra, v in config_stt["global"].get("recall_dominio_por_palabra", {}).items():
        if v["total"] and v["encontradas"] / v["total"] < umbral:
            fallan.append({"palabra": palabra, "recall": v["encontradas"] / v["total"], "encontradas": v["encontradas"],
                           "total": v["total"], "faltan": v["total"] - v["encontradas"]})
    return sorted(fallan, key=lambda p: (-p["faltan"], p["palabra"]))


# ---------------------------------------------------------------- formato

def _n(valor, formato="{:.3f}") -> str:
    return "-" if valor is None else formato.format(valor)


def _tabla(encabezados, filas) -> list:
    lineas = ["| " + " | ".join(encabezados) + " |", "|" + "|".join("---" for _ in encabezados) + "|"]
    lineas += ["| " + " | ".join(str(c) for c in fila) + " |" for fila in filas]
    return lineas + [""]


def _sin_resultados(clave: str) -> list:
    return [f"Todavía no hay resultados. Se generan con `{COMANDOS[clave]}`.", ""]


# ---------------------------------------------------------------- Markdown

def _tabla_stt(resultado: dict) -> list:
    filas = []
    for nombre, c in resultado["configs"].items():
        if c.get("estado") != "ok":
            filas.append([nombre, c.get("estado", "?"), "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-"])
            continue
        g = c["global"]
        filas.append([nombre, "ok", c["dispositivo"], _n(g["wer"]), _n(g["cer"]), _n(g["rtf"], "{:.2f}"),
                      _n(g["latencia_media_s"], "{:.2f}"), _n(g["latencia_p90_s"], "{:.2f}"),
                      _n(g["intencion_exactitud"], "{:.2f}"), _n(g["intencion_exactitud_referencia"], "{:.2f}"),
                      _n(g["producto_exactitud"], "{:.2f}"), _n(g["recall_dominio"], "{:.2f}"),
                      _n(c["tamano_mb"], "{:.0f}"), _n(c["carga_s"], "{:.1f}")])
    return _tabla(["Configuración", "Estado", "Dispositivo", "WER", "CER", "RTF", "Latencia media (s)",
                   "Latencia p90 (s)", "Intención (ASR)", "Intención (texto ref.)", "Producto", "Palabras del dominio",
                   "Tamaño (MB)", "Carga (s)"], filas)


def _tabla_wer_por_condicion(resultado: dict) -> list:
    condiciones = [c for c in CONDICIONES if any(c in x.get("por_condicion", {}) for x in resultado["configs"].values())]
    filas = [[n] + [_n(c["por_condicion"].get(k, {}).get("wer")) for k in condiciones]
             for n, c in resultado["configs"].items() if c.get("estado") == "ok"]
    return _tabla(["Configuración", *condiciones], filas) if len(condiciones) > 1 and filas else []


def _tabla_por_conjunto(resultado: dict) -> list:
    """WER e intención de las grabaciones reales separadas en frases de prueba y de entrenamiento."""
    conjuntos = [c for c in ("prueba", "entrenamiento")
                 if any(c in x.get("por_conjunto", {}) for x in resultado["configs"].values())]
    if len(conjuntos) < 2:                            # solo tiene sentido si se evaluaron los dos
        return []
    filas = []
    for n, c in resultado["configs"].items():
        if c.get("estado") != "ok":
            continue
        por = c.get("por_conjunto", {})
        filas.append([n] + [_n(por.get(k, {}).get("n_clips"), "{}") for k in conjuntos]
                     + [_n(por.get(k, {}).get("wer")) for k in conjuntos]
                     + [_n(por.get(k, {}).get("intencion_exactitud"), "{:.2f}") for k in conjuntos])
    encabezados = (["Configuración"] + [f"Clips {k}" for k in conjuntos] + [f"WER {k}" for k in conjuntos]
                   + [f"Intención {k}" for k in conjuntos])
    return (["Por conjunto de frases. El clasificador de intenciones se entrenó con los textos de `entrenamiento`, así "
             "que su exactitud ahí es optimista: la cifra de punta a punta que cuenta es la de `prueba`. Los "
             "reconocedores son preentrenados y no vieron ningún audio, así que el WER vale en ambos.", ""]
            + _tabla(encabezados, filas))


def _seccion_asr(datos: dict) -> list:
    lineas = ["## 1. Reconocimiento de voz (ASR)", ""]
    if "stt_grabaciones" not in datos and "stt_sintetico" not in datos:
        return lineas + _sin_resultados("stt")
    lineas += ["WER y CER sobre texto normalizado (números en palabras). RTF = tiempo del reconocedor / duración del "
               "audio que recibe (sin el VAD). \"Intención (texto ref.)\" es el límite superior: lo que acierta el "
               "clasificador con el texto perfecto.", ""]
    for clave, titulo in (("stt_grabaciones", "### 1.1 Grabaciones reales"),
                          ("stt_sintetico", "### 1.2 Conjunto sintético (SINTÉTICO)")):
        if clave not in datos:
            lineas += [titulo, ""] + _sin_resultados("stt")
            continue
        r = datos[clave]
        lineas += [titulo, "", f"{r['n_muestras']} clips; VAD previo: {r.get('vad', '-')}.", ""]
        if r.get("sintetico"):
            lineas += [AVISO_SINTETICO, ""]
        lineas += _tabla_stt(r)
        por_condicion = _tabla_wer_por_condicion(r)
        if por_condicion:
            lineas += ["WER por condición de ruido:", ""] + por_condicion
        lineas += _tabla_por_conjunto(r)
    lineas += _decision_asr(datos)
    return lineas


def _decision_asr(datos: dict) -> list:
    lineas = ["### 1.3 Decisión", "",
              f"Regla (docs/05, sección 6): se elige el reconocedor de menor WER con RTF en CPU menor que "
              f"{RTF_MAXIMO_CPU:g}".replace(".", ",") + ". Las configuraciones medidas en GPU no cuentan.", ""]
    fuente = "stt_grabaciones" if "stt_grabaciones" in datos else "stt_sintetico" if "stt_sintetico" in datos else None
    elegido = elegir_asr(datos[fuente]) if fuente else None
    if elegido is None:
        return lineas + ["Ninguna configuración medida en CPU cumple la regla: ejecute stt con `--dispositivo cpu` o "
                         "revise los RTF de la tabla.", ""]
    lineas.append(f"**Elegido: `{elegido['config']}`** (WER {elegido['wer']:.3f}, RTF {elegido['rtf']:.2f} en CPU).")
    if fuente == "stt_sintetico":
        lineas.append("Decisión provisional: se tomó del conjunto sintético porque todavía no hay resultados con "
                      "grabaciones reales; hay que repetirla con ellas.")
    lineas.append("")
    if fuente == "stt_grabaciones":
        recall = elegido["datos"]["global"]["recall_dominio"]
        fallan = palabras_a_ajustar(elegido["datos"])
        if recall is not None and recall < RECALL_MINIMO_DOMINIO:
            lineas += [f"Palabras del dominio: exhaustividad {recall:.2f} < {RECALL_MINIMO_DOMINIO:.2f}. Candidatas a ajuste "
                       "fino (o a más vocabulario en el prompt):", ""]
            lineas += _tabla(["Palabra", "Exhaustividad", "Encontradas", "Apariciones"],
                             [[p["palabra"], f"{p['recall']:.2f}", p["encontradas"], p["total"]] for p in fallan])
        else:
            lineas += [f"Palabras del dominio: exhaustividad {_n(recall, '{:.2f}')} >= {RECALL_MINIMO_DOMINIO:.2f}: "
                       "no hace falta ajuste fino.", ""]
    else:
        lineas += ["La pista de ajuste fino (exhaustividad de las palabras del dominio) solo se evalúa con "
                   "grabaciones reales.", ""]
    return lineas


def _seccion_vad(datos: dict) -> list:
    lineas = ["## 2. Detección de actividad de voz (VAD)", ""]
    if "vad" not in datos:
        return lineas + _sin_resultados("vad")
    v = datos["vad"]
    c = v["conjuntos"]
    lineas += [f"Clips: sintético {c['sintetico']}, grabaciones {c['grabaciones']}, ruido {c['ruido']} (sin voz). "
               f"Reconocedor de los experimentos de alucinación y WER: `{v['modelo_whisper']}`.", ""]
    filas = []
    for nombre, e in v["detectores"].items():
        if e["estado"] != "ok":
            filas.append([nombre, e["estado"], "-", "-", "-", "-"])
            continue
        filas.append([nombre, "ok", _n(e.get("rtf"), "{:.4f}"),
                      _n(v["f1_sintetico"].get(nombre, {}).get("global", {}).get("f1")),
                      _n(v["falsa_alarma_ruido"].get(nombre, {}).get("tasa"), "{:.2f}"),
                      _n(v["deteccion_grabaciones"].get(nombre, {}).get("tasa"), "{:.2f}")])
    lineas += _tabla(["Detector", "Estado", "RTF", "F1 global (sintético)", "Falsa alarma en ruido",
                      "Detección en grabaciones"], filas)
    condiciones = [k for k in CONDICIONES if any(k in por for por in v["f1_sintetico"].values())]
    if condiciones:
        lineas += ["F1 por cuadros de 10 ms según la SNR (SINTÉTICO, voz exacta conocida):", "", AVISO_SINTETICO, ""]
        lineas += _tabla(["Detector", *condiciones],
                         [[n] + [_n(por.get(k, {}).get("f1")) for k in condiciones] for n, por in v["f1_sintetico"].items()])
    alu = v.get("alucinaciones", {})
    if alu and "estado" not in alu:
        lineas += [f"Alucinaciones de `{v['modelo_whisper']}` sobre clips sin voz (ruido y silencio):", ""]
        lineas += _tabla(["Detrás de", "Clips con texto", "Clips", "Tasa", "Llamadas al reconocedor"],
                         [[n, a["con_texto"], a["clips"], _n(a["tasa"], "{:.2f}"), a["llamadas_al_reconocedor"]]
                          for n, a in alu.items()])
        ejemplos = alu.get("sin_vad", {}).get("ejemplos", [])
        if ejemplos:
            lineas += ["Ejemplos de texto inventado sin VAD: " + "; ".join(f"\"{e['texto']}\" ({e['clip']})" for e in ejemplos),
                       ""]
    elif alu:
        lineas += [f"Alucinaciones: {alu['estado']} ({alu.get('detalle', '')}).", ""]
    w = v.get("wer_recorte", {})
    if w and "estado" not in w:
        etiqueta = " (SINTÉTICO)" if w["sintetico"] else ""
        lineas += [f"WER de `{w['modelo']}` con y sin el recorte del VAD ({w['detector']}), conjunto {w['conjunto']}"
                   f"{etiqueta}:", ""]
        lineas += _tabla(["Entrada", "WER", "CER", "Clips sin voz detectada"],
                         [["Clip entero (sin VAD)", _n(w["sin_vad"]["global"]["wer"]), _n(w["sin_vad"]["global"].get("cer")),
                           "-"],
                          ["Recortado por el VAD", _n(w["con_vad"]["global"]["wer"]), _n(w["con_vad"]["global"].get("cer")),
                           w["con_vad"]["clips_sin_voz_detectada"]]])
        sin_wer, con_wer = w["sin_vad"]["global"]["wer"], w["con_vad"]["global"]["wer"]
        if sin_wer is not None and con_wer is not None and con_wer <= sin_wer + MARGEN_WER_RECORTE:
            lineas += ["El WER con recorte no es peor que con el clip entero: el VAD no se come palabras.", ""]
        elif sin_wer is not None and con_wer is not None:
            lineas += [f"El WER con recorte es mayor que con el clip entero (diferencia {con_wer - sin_wer:.3f}): revise "
                       "si el VAD corta palabras. Con pocos clips la diferencia puede ser ruido del propio Whisper, que "
                       "a veces muestrea al azar al reintentar una frase dudosa; repita con el conjunto completo.", ""]
    return lineas


def _seccion_tts(datos: dict) -> list:
    lineas = ["## 3. Síntesis de voz (TTS)", ""]
    if "tts" not in datos:
        lineas += _sin_resultados("tts")
    else:
        t = datos["tts"]
        lineas += [f"{t['n_frases']} respuestas reales del asistente. Inteligibilidad = WER/CER de `{t['asr']}` sobre el "
                   "audio sintetizado contra el texto con los números en palabras (un WER bajo no mide naturalidad).", ""]
        filas = []
        for nombre, v in t["voces"].items():
            if v["estado"] != "ok":
                filas.append([nombre, f"{v['estado']}: {v.get('detalle', '')[:60]}", "-", "-", "-", "-", "-", "-", "-", "-"])
                continue
            filas.append([nombre, "ok", _n(v["wer"]), _n(v["cer"]), _n(v["rtf"], "{:.2f}"),
                          _n(v["latencia_media_s"], "{:.2f}"), _n(v["latencia_p90_s"], "{:.2f}"),
                          _n(v["tamano_mb"], "{:.0f}"), _n(v["frecuencia_hz"], "{:d}"), _n(v["carga_s"], "{:.1f}")])
        lineas += _tabla(["Voz", "Estado", "WER", "CER", "RTF", "Latencia media (s)", "Latencia p90 (s)", "Tamaño (MB)",
                          "Frecuencia (Hz)", "Carga (s)"], filas)
    if "mos" not in datos:                           # la prueba de oyentes es opcional: sin ella no hay sección
        return lineas
    lineas += ["### 3.1 Naturalidad (MOS)", ""]
    m = datos["mos"]
    lineas += [f"{m['oyentes']} oyentes, {m['respuestas']} puntajes (1 a 5). {m['nota']}", ""]
    return lineas + _tabla(["Voz", "MOS", "± IC 95 %", "Puntajes", "IC 95 % (media por oyente)"],
                           [[n, _n(x["puntajes"]["media"], "{:.2f}"), _n(x["puntajes"]["ic95"], "{:.2f}"),
                             x["puntajes"]["n"], _n(x["por_oyente"]["ic95"], "{:.2f}")] for n, x in m["voces"].items()])


def _maquina(datos: dict) -> list:
    """Un bloque por equipo distinto, con los resultados que se midieron en él."""
    equipos = {}
    for clave in ("stt_grabaciones", "stt_sintetico", "vad", "tts"):
        m = datos.get(clave, {}).get("maquina")
        if m:
            huella = (m.get("procesador"), m.get("nucleos"), m.get("so"), m.get("python"), m.get("gpu"))
            equipos.setdefault(huella, (m, []))[1].append(clave)
    if not equipos:
        return []
    lineas = ["## Equipo de medición", ""]
    for m, claves in equipos.values():
        paquetes = ", ".join(f"{p} {v}" for p, v in m.get("paquetes", {}).items() if v)
        if len(equipos) > 1:
            lineas.append(f"Resultados: {', '.join(claves)}")
        lineas += [f"- Procesador: {m.get('procesador')} ({m.get('nucleos')} núcleos)", f"- Sistema: {m.get('so')}",
                   f"- Python: {m.get('python')}", f"- GPU: {m.get('gpu') or 'ninguna'}",
                   f"- Paquetes: {paquetes}", ""]
    return lineas + ["Los tiempos (RTF, latencia) solo se pueden comparar entre ejecuciones del mismo equipo.", ""]


def generar_markdown(datos: dict, graficas) -> str:
    lineas = ["# Resultados de la evaluación de modelos de voz", "",
              "Generado por `python -m backend.app.voz.evaluacion informe` a partir de los JSON de esta carpeta. "
              "Metodología: docs/05_investigacion_modelos_voz.md, sección 6.", ""]
    lineas += _maquina(datos)
    lineas += _seccion_asr(datos) + _seccion_vad(datos) + _seccion_tts(datos)
    if graficas:
        lineas += ["## Gráficas", ""] + [f"![{Path(g).stem.replace('_', ' ')}]({Path(g).name})" for g in graficas] + [""]
    return "\n".join(lineas).rstrip() + "\n"


# ---------------------------------------------------------------- gráficas

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _guardar(fig, ruta: Path) -> Path:
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    _plt().close(fig)
    return ruta


def _fuente_stt(datos: dict):
    for clave in ("stt_grabaciones", "stt_sintetico"):
        if clave in datos:
            return datos[clave]
    return None


def _grafica_wer_vs_rtf(datos, carpeta):
    r = _fuente_stt(datos)
    puntos = [(n, c["global"]["rtf"], c["global"]["wer"], c["dispositivo"]) for n, c in (r or {"configs": {}})["configs"].items()
              if c.get("estado") == "ok" and c["global"]["rtf"] is not None and c["global"]["wer"] is not None]
    if not puntos:
        return None
    fig, ax = _plt().subplots(figsize=(7, 4.5))
    for nombre, rtf, wer, dispositivo in puntos:
        ax.scatter(rtf, wer, marker="o" if dispositivo == "cpu" else "^", s=50)
        ax.annotate(nombre, (rtf, wer), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.axvline(RTF_MAXIMO_CPU, color="gray", linestyle="--", linewidth=1)
    ax.text(RTF_MAXIMO_CPU, ax.get_ylim()[1], " RTF = 0,5", va="top", fontsize=8, color="gray")
    ax.set(xlabel="RTF (menor es más rápido; triángulo = GPU)", ylabel="WER",
           title="ASR: error frente a velocidad" + (" (SINTÉTICO)" if r.get("sintetico") else " (grabaciones reales)"))
    ax.grid(alpha=0.3)
    return _guardar(fig, carpeta / "asr_wer_vs_rtf.png")


def _grafica_wer_por_snr(datos, carpeta):
    r = datos.get("stt_sintetico")
    if r is None:
        r = datos.get("stt_grabaciones")
    if r is None:
        return None
    series = {n: c["por_condicion"] for n, c in r["configs"].items() if c.get("estado") == "ok"}
    condiciones = [k for k in CONDICIONES if any(k in s for s in series.values())]
    if len(condiciones) < 2:
        return None
    fig, ax = _plt().subplots(figsize=(7, 4.5))
    for nombre, por in series.items():
        ax.plot(condiciones, [por.get(k, {}).get("wer") for k in condiciones], marker="o", label=nombre)
    ax.set(xlabel="Condición (SNR decreciente hacia la derecha)", ylabel="WER",
           title="ASR: WER según el ruido" + (" (SINTÉTICO)" if r.get("sintetico") else ""))
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    return _guardar(fig, carpeta / "asr_wer_por_snr.png")


def _grafica_vad(datos, carpeta):
    f1 = datos.get("vad", {}).get("f1_sintetico")
    condiciones = [k for k in CONDICIONES if f1 and any(k in por for por in f1.values())]
    if not condiciones:
        return None
    fig, ax = _plt().subplots(figsize=(7, 4.5))
    for nombre, por in f1.items():
        ax.plot(condiciones, [por.get(k, {}).get("f1") for k in condiciones], marker="o", label=nombre)
    ax.set(xlabel="Condición (SNR decreciente hacia la derecha)", ylabel="F1 por cuadros de 10 ms", ylim=(0, 1.02),
           title="VAD: F1 según el ruido (SINTÉTICO)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return _guardar(fig, carpeta / "vad_f1_por_snr.png")


def _grafica_tts(datos, carpeta):
    voces = [(n, v["rtf"], v["wer"]) for n, v in datos.get("tts", {}).get("voces", {}).items()
             if v.get("estado") == "ok" and v.get("rtf") is not None and v.get("wer") is not None]
    if not voces:
        return None
    fig, ax = _plt().subplots(figsize=(7, 4.5))
    for nombre, rtf, wer in voces:
        ax.scatter(rtf, wer, s=50)
        ax.annotate(nombre, (rtf, wer), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set(xlabel="RTF (menor es más rápido)", ylabel="WER del ASR sobre la voz (menor es más inteligible)",
           title="TTS: inteligibilidad frente a velocidad")
    ax.grid(alpha=0.3)
    return _guardar(fig, carpeta / "tts_inteligibilidad_vs_rtf.png")


def generar_graficas(datos: dict, carpeta) -> list:
    """Crea los PNG que tienen datos; devuelve sus rutas."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = [g(datos, carpeta) for g in (_grafica_wer_vs_rtf, _grafica_wer_por_snr, _grafica_vad, _grafica_tts)]
    return [r for r in rutas if r is not None]


def main(args) -> int:
    carpeta = Path(getattr(args, "salida", None) or CARPETA_EVIDENCIAS)
    datos, problemas = cargar_resultados(carpeta)
    for p in problemas:
        print(f"Se omite un JSON ilegible: {p}")
    graficas = generar_graficas(datos, carpeta)
    ruta = carpeta / "resultados_voz.md"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta.write_text(generar_markdown(datos, graficas), encoding="utf-8")
    print(f"Informe: {ruta}")
    for g in graficas:
        print(f"Gráfica: {g}")
    print("Resultados usados: " + (", ".join(datos) if datos else "ninguno"))
    return 0
