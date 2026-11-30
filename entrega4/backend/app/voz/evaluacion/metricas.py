"""Métricas de la evaluación de voz: WER/CER, palabras del dominio, velocidad, F1 del VAD e intervalo de confianza.

Son funciones puras (sin modelos ni disco) para poder probarlas con valores conocidos.
"""

import math
from collections import Counter

import numpy as np

from ...lenguaje.entidades import SINONIMOS, _formas
from ...lenguaje.texto import normalizar, quitar_tildes

PASO_VAD_S = 0.010  # el VAD se compara cuadro a cuadro, de 10 ms

# Raíces de las palabras que delatan la intención (vendió/vendimos/vendido, precio, reponer/repongo...).
RAICES_INTENCION = ("vend", "precio", "cuest", "repon", "repos", "queda", "existenc", "stock", "inventario",
                    "movimiento")
PALABRAS_PRODUCTO = {p for palabras in SINONIMOS.values() for p in palabras}


# ---------------------------------------------------------------- texto

def normalizar_wer(texto: str) -> str:
    """Texto comparable: normalizar() del proyecto y los dígitos escritos en palabras ("3.000" = "tres mil").

    normalizar() convierte "dos" en "2"; aquí se vuelve a palabras, así que "2" y "dos" quedan iguales.
    """
    from num2words import num2words

    palabras = []
    for p in normalizar(texto).split():
        if p.isdigit():
            palabras.extend(quitar_tildes(num2words(int(p), lang="es")).replace("-", " ").split())
        else:
            palabras.append(p)
    return " ".join(palabras)


def _pares_normalizados(referencias, hipotesis):
    """Pares (ref, hip) normalizados; se descartan las referencias vacías (el WER no está definido para ellas)."""
    pares = [(normalizar_wer(r), normalizar_wer(h)) for r, h in zip(referencias, hipotesis)]
    return [(r, h) for r, h in pares if r]


def wer(referencias, hipotesis) -> float:
    """WER agregado del conjunto: errores totales / palabras totales (no el promedio de los WER por frase)."""
    import jiwer

    pares = _pares_normalizados(referencias, hipotesis)
    if not pares:
        return math.nan
    return float(jiwer.wer([r for r, _ in pares], [h for _, h in pares]))


def cer(referencias, hipotesis) -> float:
    import jiwer

    pares = _pares_normalizados(referencias, hipotesis)
    if not pares:
        return math.nan
    return float(jiwer.cer([r for r, _ in pares], [h for _, h in pares]))


def wer_frase(referencia: str, hipotesis: str) -> float:
    return wer([referencia], [hipotesis])


def sustituciones_top(referencias, hipotesis, n: int = 10) -> list:
    """Las n sustituciones palabra -> palabra más repetidas, según el alineamiento de jiwer."""
    import jiwer

    pares = _pares_normalizados(referencias, hipotesis)
    if not pares:
        return []
    resultado = jiwer.process_words([r for r, _ in pares], [h for _, h in pares])
    contador = Counter()
    for (ref, hip), alineacion in zip(pares, resultado.alignments):
        ref_p, hip_p = ref.split(), hip.split()
        for tramo in alineacion:
            if tramo.type != "substitute":
                continue
            for i, j in zip(range(tramo.ref_start_idx, tramo.ref_end_idx), range(tramo.hyp_start_idx, tramo.hyp_end_idx)):
                contador[(ref_p[i], hip_p[j])] += 1
    return [{"ref": r, "hip": h, "veces": v} for (r, h), v in contador.most_common(n)]


# ---------------------------------------------------------------- vocabulario del dominio

def es_palabra_dominio(palabra: str) -> bool:
    """Producto (o su plural) o raíz de una intención; `palabra` ya viene normalizada (sin tildes)."""
    return any(f in PALABRAS_PRODUCTO for f in _formas(palabra)) or palabra.startswith(RAICES_INTENCION)


def recall_dominio(referencias, hipotesis) -> dict:
    """Parte de las apariciones de palabras del dominio en la referencia que también salen en la hipótesis.

    Una palabra repetida dos veces en la referencia necesita aparecer dos veces en la hipótesis.
    """
    por_palabra: dict = {}
    for ref, hip in zip(referencias, hipotesis):
        en_ref = Counter(p for p in normalizar_wer(ref).split() if es_palabra_dominio(p))
        en_hip = Counter(normalizar_wer(hip).split())
        for palabra, veces in en_ref.items():
            actual = por_palabra.setdefault(palabra, {"encontradas": 0, "total": 0})
            actual["total"] += veces
            actual["encontradas"] += min(veces, en_hip[palabra])
    total = sum(v["total"] for v in por_palabra.values())
    encontradas = sum(v["encontradas"] for v in por_palabra.values())
    return {"recall": encontradas / total if total else math.nan, "total": total, "encontradas": encontradas,
            "por_palabra": dict(sorted(por_palabra.items()))}


# ---------------------------------------------------------------- velocidad

def rtf(tiempos, duraciones) -> float:
    """Factor de tiempo real: tiempo de proceso total / duración total del audio (menor que 1 = más rápido que la voz)."""
    return float(sum(tiempos) / sum(duraciones)) if sum(duraciones) else math.nan


def latencias(tiempos) -> dict:
    if not len(tiempos):
        return {"media_s": math.nan, "p90_s": math.nan}
    return {"media_s": float(np.mean(tiempos)), "p90_s": float(np.percentile(tiempos, 90))}


# ---------------------------------------------------------------- VAD

def _cuadros(segmentos, n: int) -> np.ndarray:
    mascara = np.zeros(n, dtype=bool)
    for ini, fin in segmentos:
        mascara[int(round(ini / PASO_VAD_S)):int(round(fin / PASO_VAD_S))] = True
    return mascara


def f1_desde_conteos(tp: int, fp: int, fn: int) -> dict:
    """Precisión, exhaustividad y F1 a partir de cuadros; sin voz que encontrar ni predicha cuenta como acierto."""
    precision = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def f1_vad(predichos, referencia, duracion_s: float) -> dict:
    """F1 por cuadros de 10 ms; segmentos como (inicio_s, fin_s). Devuelve también los conteos para agregar clips."""
    n = int(math.ceil(duracion_s / PASO_VAD_S))
    pred, ref = _cuadros(predichos, n), _cuadros(referencia, n)
    return f1_desde_conteos(int((pred & ref).sum()), int((pred & ~ref).sum()), int((~pred & ref).sum()))


# ---------------------------------------------------------------- estadística

def media_ic95(valores) -> dict:
    """Media e intervalo de confianza del 95 % (semiancho, distribución t); con una sola muestra no hay intervalo."""
    from scipy import stats

    x = np.asarray(valores, dtype=np.float64)
    n = len(x)
    media = float(x.mean()) if n else math.nan
    if n < 2:
        return {"media": media, "ic95": None, "n": n}
    semiancho = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return {"media": media, "ic95": semiancho, "n": n}
