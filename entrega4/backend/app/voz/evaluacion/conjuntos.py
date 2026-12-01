"""Conjuntos de audio para evaluar los modelos de voz.

- grabaciones: las que cada persona hizo en la página /grabaciones (voces reales; la evaluación que cuenta).
- sintetico:   las 100 frases de prueba dichas por voces de Piper que la aplicación NO usa, con silencio
               alrededor y ruido a varias SNR. Sirve para medir robustez y validar los scripts; los segmentos
               de voz son exactos, pero NO son voz humana y siempre se rotula como sintético.
- ruido:       clips de 3 s sin voz (ruido de colores, silencio digital y los WAV de datos/voz/_ruido/).

Todo es determinista: el azar sale de una semilla.
"""

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import audio, config, grabaciones
from ..audio import FRECUENCIA
from . import ruido

# Voces de Piper distintas de la de la aplicación (es_MX-claude-high): así el ASR no ve su propia voz de salida.
VOCES_SINTETICO = ("es_ES-davefx-medium", "es_MX-ald-medium", "es_AR-daniela-high")
CONDICIONES = (("limpio", None), ("snr20", 20), ("snr10", 10), ("snr5", 5), ("snr0", 0))
RELLENO_MIN_S, RELLENO_MAX_S = 0.5, 1.0   # silencio antes y después de la voz
UMBRAL_RECORTE_DB = -40.0                 # lo que esté 40 dB por debajo del pico se considera silencio de Piper
MARGEN_RECORTE_S = 0.01
VERSION_CACHE = 2
COLUMNAS_MANIFIESTO = ["id", "indice", "frase_id", "voz", "texto", "intencion", "condicion", "ruido", "snr_db",
                       "inicio_s", "fin_s", "archivo"]
NIVELES_RUIDO_DBFS = (-50, -40, -30, -20)
DURACION_RUIDO_S = 3
NOMBRES = ("grabaciones", "sintetico", "ruido")


@dataclass
class Muestra:
    id: str
    hablante: str
    texto: str                  # transcripción de referencia
    intencion: str              # intención esperada
    audio: np.ndarray           # float32, mono, 16 kHz
    condicion: str              # "limpio", "snr20", "snr10", "snr5", "snr0" o "ruido"
    segmentos_voz: list | None  # [(inicio_s, fin_s)] reales; None si no se conocen; [] si no hay voz
    metadatos: dict = field(default_factory=dict)


def _como_wav16(x: np.ndarray) -> np.ndarray:
    """El audio tal como quedará en un WAV de 16 bits (así lo generado y lo leído de la caché son idénticos)."""
    enteros = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    return enteros.astype(np.float32) / 32768.0


# ---------------------------------------------------------------- grabaciones

FRASES_GRABACIONES = ("prueba", "entrenamiento", "todas")


def cargar_grabaciones(limite: int | None = None, frases: str = "prueba") -> list:
    """Grabaciones reales. Por defecto solo las frases de prueba: es el corpus de evaluación (docs/05, sección 6)
    y el único en el que la intención de punta a punta es honesta, porque el clasificador se entrenó con los
    textos de entrenamiento."""
    if frases not in FRASES_GRABACIONES:
        raise ValueError(f"frases debe ser uno de {FRASES_GRABACIONES}, no {frases!r}.")
    base = config.carpeta_grabaciones()
    filas = grabaciones._leer_metadatos(base / "metadatos.csv")
    muestras = []
    for fila in filas:
        if frases != "todas" and fila.get("conjunto") != frases:
            continue
        ruta = base / fila["archivo"]
        if not ruta.is_file():
            continue
        muestras.append(Muestra(
            id=f"{fila['hablante']}_{fila['frase_id']}", hablante=fila["hablante"], texto=fila["texto"],
            intencion=fila["intencion"], audio=audio.decodificar(ruta.read_bytes()), condicion="limpio",
            segmentos_voz=None, metadatos={"sintetico": False, "conjunto": fila.get("conjunto", "")}))
        if limite is not None and len(muestras) >= limite:
            break
    if not muestras:
        print(f"No hay grabaciones en {base}.\n"
              "Grábelas en la página /grabaciones de la aplicación (cada persona lee las frases en voz alta), "
              "o use --conjunto sintetico para validar los scripts con voz sintética.")
    return muestras


# ---------------------------------------------------------------- sintético

def sintetizador_piper():
    """Sintetizador real: (voz, texto) -> WAV. Reutiliza el motor Piper de la aplicación (descarga la voz si falta)."""
    from .. import tts

    motores = {}

    def sintetizar(voz: str, texto: str) -> bytes:
        if voz not in motores:
            motores[voz] = tts.crear_tts("piper", voz, descarga_automatica=True)
        return motores[voz].sintetizar(texto)

    return sintetizar


def recortar_silencio(x: np.ndarray) -> np.ndarray:
    """Quita el silencio que Piper deja al inicio y al final (para conocer con exactitud dónde empieza la voz)."""
    if not len(x):
        return x
    umbral = np.max(np.abs(x)) * 10 ** (UMBRAL_RECORTE_DB / 20)
    activas = np.flatnonzero(np.abs(x) > umbral)
    if not len(activas):
        return x[:0]
    margen = int(MARGEN_RECORTE_S * FRECUENCIA)
    return x[max(0, activas[0] - margen):min(len(x), activas[-1] + 1 + margen)]


def _parametros(semilla, voces, frases, n) -> dict:
    huella = hashlib.sha1("\n".join(f.texto for f in frases).encode("utf-8")).hexdigest()
    return {"version": VERSION_CACHE, "semilla": semilla, "voces": list(voces), "frases": huella, "n": n}


def _cache_valida(carpeta: Path, esperado: dict, n_pedido: int) -> bool:
    ruta = carpeta / "parametros.json"
    if not ruta.is_file() or not (carpeta / "manifiesto.csv").is_file():
        return False
    guardado = json.loads(ruta.read_text(encoding="utf-8"))
    return (guardado.get("n", 0) >= n_pedido
            and {k: v for k, v in guardado.items() if k != "n"} == {k: v for k, v in esperado.items() if k != "n"})


def _leer_cache(carpeta: Path, n: int, frases) -> list | None:
    with open(carpeta / "manifiesto.csv", encoding="utf-8", newline="") as f:
        filas = [r for r in csv.DictReader(f) if int(r["indice"]) < n]
    muestras = []
    for r in filas:
        ruta = carpeta / r["archivo"]
        if not ruta.is_file():
            return None
        muestras.append(Muestra(
            id=r["id"], hablante=r["voz"], texto=r["texto"], intencion=r["intencion"],
            audio=audio.decodificar(ruta.read_bytes()), condicion=r["condicion"],
            segmentos_voz=[(float(r["inicio_s"]), float(r["fin_s"]))],
            metadatos={"sintetico": True, "voz": r["voz"], "frase_id": r["frase_id"],
                       "ruido": r["ruido"] or None, "snr_db": int(r["snr_db"]) if r["snr_db"] else None}))
    return muestras if len(muestras) == n * len(CONDICIONES) else None


def _generar(frases, n, semilla, voces, sintetizador) -> tuple:
    habla_cache = {}

    def habla(j: int) -> np.ndarray:
        j %= len(frases)
        if j not in habla_cache:
            voz = voces[j % len(voces)]
            habla_cache[j] = recortar_silencio(audio.decodificar(sintetizador(voz, frases[j].texto)))
        return habla_cache[j]

    muestras, filas = [], []
    for i in range(n):
        frase, voz = frases[i], voces[i % len(voces)]
        rng = np.random.default_rng([semilla, i])
        voz_pura = habla(i)
        antes, despues = (int(rng.uniform(RELLENO_MIN_S, RELLENO_MAX_S) * FRECUENCIA) for _ in range(2))
        limpio = np.concatenate([ruido.silencio(antes), voz_pura, ruido.silencio(despues)])
        segmento = (antes / FRECUENCIA, (antes + len(voz_pura)) / FRECUENCIA)
        for condicion, snr in CONDICIONES:
            tipo = None
            if snr is None:
                senal = limpio
            else:
                tipo = ruido.TIPOS[int(rng.integers(len(ruido.TIPOS)))]
                socios = [habla(i + k) for k in range(1, ruido.BABBLE_MINIMO + 1)] if tipo == "babble" else None
                senal = ruido.mezclar(limpio, ruido.generar(tipo, len(limpio), rng, enunciados=socios), snr,
                                      segmentos=[segmento])
            senal = _como_wav16(senal)
            id_ = f"{frase.id}_{condicion}"
            muestras.append(Muestra(
                id=id_, hablante=voz, texto=frase.texto, intencion=frase.intencion, audio=senal, condicion=condicion,
                segmentos_voz=[segmento],
                metadatos={"sintetico": True, "voz": voz, "frase_id": frase.id, "ruido": tipo, "snr_db": snr}))
            filas.append({"id": id_, "indice": i, "frase_id": frase.id, "voz": voz, "texto": frase.texto,
                          "intencion": frase.intencion, "condicion": condicion, "ruido": tipo or "",
                          "snr_db": "" if snr is None else snr, "inicio_s": repr(segmento[0]),
                          "fin_s": repr(segmento[1]), "archivo": f"{id_}.wav"})
    return muestras, filas


def _guardar_cache(carpeta: Path, muestras, filas, parametros: dict):
    carpeta.mkdir(parents=True, exist_ok=True)
    for m in muestras:
        (carpeta / f"{m.id}.wav").write_bytes(audio.a_wav(m.audio))
    with open(carpeta / "manifiesto.csv", "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS_MANIFIESTO)
        escritor.writeheader()
        escritor.writerows(filas)
    (carpeta / "parametros.json").write_text(json.dumps(parametros, indent=2), encoding="utf-8")


def cargar_sintetico(semilla: int = 42, limite: int | None = None, voces=VOCES_SINTETICO, sintetizador=None,
                     usar_cache: bool = True, carpeta: Path | None = None) -> list:
    """Cinco clips (limpio y SNR 20/10/5/0 dB) por cada una de las primeras `limite` frases de prueba."""
    frases = grabaciones.cargar_frases("prueba")
    n = len(frases) if limite is None else min(limite, len(frases))
    carpeta = carpeta or config.carpeta_grabaciones() / "_sintetico"
    parametros = _parametros(semilla, voces, frases, n)
    if usar_cache and _cache_valida(carpeta, parametros, n):
        guardadas = _leer_cache(carpeta, n, frases)
        if guardadas is not None:
            return guardadas
    muestras, filas = _generar(frases, n, semilla, voces, sintetizador or sintetizador_piper())
    if usar_cache:
        _guardar_cache(carpeta, muestras, filas, parametros)
    return muestras


# ---------------------------------------------------------------- ruido

def cargar_ruido(semilla: int = 42) -> list:
    """Clips de 3 s sin voz; el reconocedor no debería devolver texto con ellos."""
    n = DURACION_RUIDO_S * FRECUENCIA
    clips = [("ruido_silencio", ruido.silencio(n), {"tipo": "silencio"})]
    k = 0
    for tipo in ("blanco", "rosa", "marron"):
        for nivel in NIVELES_RUIDO_DBFS:
            rng = np.random.default_rng([semilla, k])
            k += 1
            clips.append((f"ruido_{tipo}_{nivel}dBFS", ruido.con_nivel_dbfs(ruido.generar(tipo, n, rng), nivel),
                          {"tipo": tipo, "nivel_dbfs": nivel}))
    carpeta = config.carpeta_grabaciones() / "_ruido"
    for ruta in sorted(carpeta.glob("*.wav")) if carpeta.is_dir() else []:
        clips.append((f"ruido_usuario_{ruta.stem}", audio.decodificar(ruta.read_bytes()), {"tipo": "usuario"}))
    return [Muestra(id=id_, hablante="ruido", texto="", intencion="", audio=_como_wav16(x),
                    condicion="ruido", segmentos_voz=[], metadatos={"sintetico": tipo["tipo"] != "usuario", **tipo})
            for id_, x, tipo in clips]


def cargar(nombre: str, limite: int | None = None, semilla: int = 42, **opciones) -> list:
    if nombre == "grabaciones":
        return cargar_grabaciones(limite, **opciones)
    if nombre == "sintetico":
        return cargar_sintetico(semilla=semilla, limite=limite, **opciones)
    if nombre == "ruido":
        return cargar_ruido(semilla)
    raise ValueError(f"Conjunto desconocido: {nombre!r}. Disponibles: {list(NOMBRES)}")
