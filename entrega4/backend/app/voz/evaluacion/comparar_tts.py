"""Comparación de voces de síntesis (TTS): velocidad, tamaño e inteligibilidad por ida y vuelta, y el kit de MOS.

Por cada voz: tiempo de carga (aparte), RTF y latencia por frase (con una frase de calentamiento fuera de los
tiempos), tamaño en disco y frecuencia de muestreo. Inteligibilidad (docs/05_investigacion_modelos_voz.md, sección
6, punto 4): el audio sintetizado se transcribe con un ASR fijo y se calcula el WER/CER contra la referencia (las
frases con los números escritos con palabras). El ASR va SIN el vocabulario del dominio como guía: así no corrige
por su cuenta lo que la voz pronunció mal. Un WER bajo no mide naturalidad; para eso está el MOS (subcomando mos).
"""

import csv
import io
import json
import math
import random
import time
import wave
from datetime import datetime
from pathlib import Path

from .. import audio, config, errores
from . import entorno, metricas, motores_stt, motores_tts
from .comparar_stt import CARPETA_EVIDENCIAS, _fmt, _limpiar

ASR_POR_DEFECTO = "medium"
TAMANOS_ASR = ("tiny", "base", "small", "medium", "turbo")
MUESTRAS_MOS_POR_VOZ = 10
COLUMNAS_DETALLE = ["voz", "indice", "texto", "referencia", "hipotesis", "wer", "tiempo_s", "duracion_s"]
COLUMNAS_CLAVE = ["muestra", "voz", "frase_indice", "texto"]
LEEME_MOS = """Prueba de naturalidad (MOS) de las voces del asistente

1. Escuche cada archivo muestra_XXX.wav, en cualquier orden, sin saber qué voz es cada uno.
2. Puntúe de 1 a 5 qué tan natural suena (1 = mala, robótica; 3 = aceptable; 5 = excelente, casi humana).
3. Copie mos_plantilla.csv como mos_<su nombre>.csv, escriba su nombre en la columna "oyente" de cada fila y el
   número entero en "puntaje".
4. NO abra clave_oculta.csv: dice qué voz es cada muestra y sesgaría el resultado.
5. Cuando todos los oyentes terminen:  python -m backend.app.voz.evaluacion mos

Es una prueba informal: con pocos oyentes el intervalo de confianza es ancho; hay que leerlo así.
"""


def _carpeta_muestras() -> Path:
    return config.carpeta_grabaciones() / "_muestras_tts"


def _duracion_y_frecuencia(wav: bytes) -> tuple:
    with wave.open(io.BytesIO(wav)) as w:
        return w.getnframes() / w.getframerate(), w.getframerate()


def _estado_error(e: Exception) -> dict:
    if isinstance(e, errores.BibliotecaNoInstalada):
        return {"estado": "no instalado", "detalle": str(e)}
    if isinstance(e, (errores.ModeloNoDisponible, errores.ModeloDesconocido)):
        return {"estado": "no disponible", "detalle": str(e)}
    return {"estado": "error", "detalle": f"{type(e).__name__}: {e}"}


def _sintetizar_voz(sintetizador, frases, tamano) -> tuple:
    """Descarga, carga (medida), calienta y sintetiza todas las frases (medidas). Devuelve (medidas, wavs, tiempos, duraciones)."""
    sintetizador.descargar()                          # la descarga no cuenta como tiempo de carga
    t0 = time.perf_counter()
    sintetizador.cargar()
    carga_s = time.perf_counter() - t0
    sintetizador.sintetizar(frases[0]["texto"])       # calentamiento, sin medir

    wavs, tiempos, duraciones, frecuencia = [], [], [], None
    for f in frases:
        t0 = time.perf_counter()
        wav = sintetizador.sintetizar(f["texto"])
        tiempos.append(time.perf_counter() - t0)
        duracion, frecuencia = _duracion_y_frecuencia(wav)
        wavs.append(wav)
        duraciones.append(duracion)
    medidas = {"motor": sintetizador.motor, "voz": sintetizador.voz, "tamano_mb": tamano(sintetizador),
               "frecuencia_hz": frecuencia, "carga_s": carga_s, "n_frases": len(frases),
               "rtf": metricas.rtf(tiempos, duraciones),
               **{f"latencia_{k}": v for k, v in metricas.latencias(tiempos).items()},
               "duracion_media_s": sum(duraciones) / len(duraciones)}
    return medidas, wavs, tiempos, duraciones


def ejecutar(frases, configs, fabrica_tts, fabrica_asr, asr: str = ASR_POR_DEFECTO, dispositivo: str = "auto",
             semilla: int = 42, carpeta_muestras=None, tamano=None) -> tuple:
    """Mide cada voz. Devuelve (resultado agregado, filas por frase y voz, {voz: {índice: wav}}).

    Una voz que no se puede crear o que falla queda con su "estado" y el motivo; las demás continúan.
    """
    tamano = tamano or motores_tts.tamano_mb
    config_asr = f"whisper:{asr}:{motores_stt.SIN_PROMPT}"
    reconocedor = {}

    def asr_listo():
        if "motor" not in reconocedor:
            try:
                reconocedor["motor"] = fabrica_asr(config_asr, dispositivo)
            except Exception as e:  # sin ASR se conserva la velocidad y se anota por qué falta la inteligibilidad
                reconocedor["motor"], reconocedor["error"] = None, _estado_error(e)
        return reconocedor["motor"]

    resultado = {"tipo": "tts", "semilla": semilla, "fecha": datetime.now().isoformat(timespec="seconds"),
                 "n_frases": len(frases), "asr": config_asr, "maquina": entorno.info_maquina(dispositivo),
                 "voces": {}}
    filas, audios = [], {}
    for nombre in configs:
        try:
            sintetizador = fabrica_tts(nombre)
            medidas, wavs, tiempos, duraciones = _sintetizar_voz(sintetizador, frases, tamano)
        except Exception as e:  # una voz rota no debe tirar toda la comparación
            resultado["voces"][nombre] = _estado_error(e)
            continue
        audios[nombre] = dict(enumerate(wavs))
        motor_asr = asr_listo()
        medidas.update(estado="ok", wer=None, cer=None, sustituciones_top=[])
        if motor_asr is not None:
            hipotesis = [motor_asr.transcribir(audio.decodificar(w)) for w in wavs]
            refs = [f["referencia"] for f in frases]
            medidas.update(wer=metricas.wer(refs, hipotesis), cer=metricas.cer(refs, hipotesis),
                           sustituciones_top=metricas.sustituciones_top(refs, hipotesis, n=10))
            filas += [{"voz": nombre, "indice": i, "texto": f["texto"], "referencia": f["referencia"], "hipotesis": h,
                       "wer": metricas.wer_frase(f["referencia"], h), "tiempo_s": t, "duracion_s": d}
                      for i, (f, h, t, d) in enumerate(zip(frases, hipotesis, tiempos, duraciones))]
        resultado["voces"][nombre] = medidas
    resultado["asr_estado"] = ({"estado": "ok", "dispositivo": getattr(reconocedor.get("motor"), "dispositivo", None)}
                               if reconocedor.get("motor") is not None else
                               reconocedor.get("error", {"estado": "sin usar"}))
    if carpeta_muestras is not None and audios:
        clave = exportar_kit_mos(audios, frases, carpeta_muestras, semilla)
        resultado["muestras_mos"] = {"por_voz": len(clave) // len(audios), "voces": len(audios)}
    return _limpiar(resultado), filas, audios


# ---------------------------------------------------------------- kit de MOS

def exportar_kit_mos(audios: dict, frases, carpeta, semilla: int = 42, por_voz: int = MUESTRAS_MOS_POR_VOZ) -> list:
    """Audios para que los oyentes puntúen: las mismas frases en cada voz, mezcladas y con nombres anónimos.

    Escribe muestra_NNN.wav, clave_oculta.csv (muestra -> voz y frase), mos_plantilla.csv y LEEME.txt; devuelve la
    clave. Un kit anterior en la misma carpeta se reemplaza.
    """
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    for viejo in [*carpeta.glob("muestra_*.wav"), carpeta / "clave_oculta.csv", carpeta / "mos_plantilla.csv"]:
        viejo.unlink(missing_ok=True)
    rng = random.Random(semilla)
    comunes = sorted(set.intersection(*(set(a) for a in audios.values())))
    elegidas = sorted(rng.sample(comunes, min(por_voz, len(comunes))))
    pares = [(voz, i) for voz in audios for i in elegidas]
    rng.shuffle(pares)
    clave = []
    for k, (voz, i) in enumerate(pares, start=1):
        nombre = f"muestra_{k:03d}"
        (carpeta / f"{nombre}.wav").write_bytes(audios[voz][i])
        clave.append({"muestra": nombre, "voz": voz, "frase_indice": i, "texto": frases[i]["texto"]})
    for ruta, columnas, filas in (
            (carpeta / "clave_oculta.csv", COLUMNAS_CLAVE, clave),
            (carpeta / "mos_plantilla.csv", ["oyente", "muestra", "puntaje"],
             [{"oyente": "", "muestra": c["muestra"], "puntaje": ""} for c in clave])):
        with open(ruta, "w", encoding="utf-8", newline="") as f:
            escritor = csv.DictWriter(f, fieldnames=columnas)
            escritor.writeheader()
            escritor.writerows(filas)
    (carpeta / "LEEME.txt").write_text(LEEME_MOS, encoding="utf-8")
    return clave


# ---------------------------------------------------------------- salidas

def escribir_salidas(resultado, filas, carpeta_evidencias=None, carpeta_resultados=None) -> tuple:
    """JSON agregado (versionado) y CSV con una fila por frase y voz."""
    carpeta_evidencias = Path(carpeta_evidencias or CARPETA_EVIDENCIAS)
    carpeta_resultados = Path(carpeta_resultados or config.carpeta_grabaciones() / "_resultados")
    carpeta_evidencias.mkdir(parents=True, exist_ok=True)
    carpeta_resultados.mkdir(parents=True, exist_ok=True)
    ruta_json = carpeta_evidencias / "tts.json"
    ruta_json.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    ruta_csv = carpeta_resultados / "tts_detalle.csv"
    with open(ruta_csv, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS_DETALLE)
        escritor.writeheader()
        for fila in filas:
            escritor.writerow({k: ("" if (isinstance(v, float) and math.isnan(v)) else
                                   round(v, 4) if isinstance(v, float) else v) for k, v in fila.items()})
    return ruta_json, ruta_csv


def tabla_resumen(resultado) -> str:
    lineas = [f"{resultado['n_frases']} frases; inteligibilidad con {resultado['asr']}",
              f"{'voz':<28}{'estado':<13}{'WER':>7}{'CER':>7}{'RTF':>7}{'lat(s)':>8}{'p90(s)':>8}{'MB':>7}{'kHz':>6}"
              f"{'carga(s)':>9}"]
    for nombre, v in resultado["voces"].items():
        if v["estado"] != "ok":
            lineas.append(f"{nombre:<28}{v['estado']:<13}{v.get('detalle', '')[:80]}")
            continue
        khz = None if v["frecuencia_hz"] is None else v["frecuencia_hz"] / 1000
        lineas.append(f"{nombre:<28}{'ok':<13}{_fmt(v['wer']):>7}{_fmt(v['cer']):>7}{_fmt(v['rtf'], '{:.2f}'):>7}"
                      f"{_fmt(v['latencia_media_s'], '{:.2f}'):>8}{_fmt(v['latencia_p90_s'], '{:.2f}'):>8}"
                      f"{_fmt(v['tamano_mb'], '{:.0f}'):>7}{_fmt(khz, '{:.1f}'):>6}{_fmt(v['carga_s'], '{:.1f}'):>9}")
    if resultado.get("asr_estado", {}).get("estado") not in ("ok", "sin usar", None):
        lineas.append(f"ASR: {resultado['asr_estado']['estado']} ({resultado['asr_estado'].get('detalle', '')[:80]})")
    return "\n".join(lineas)


def main(args) -> int:
    from . import frases_tts

    frases = frases_tts.cargar_frases(args.limite)
    configs = args.voces or list(motores_tts.CONFIGS_TTS)
    resultado, filas, _ = ejecutar(frases, configs, motores_tts.crear_sintetizador, motores_stt.crear_motor,
                                   asr=args.asr, dispositivo=args.dispositivo, semilla=args.semilla,
                                   carpeta_muestras=None if args.sin_kit else _carpeta_muestras())
    ruta_json, ruta_csv = escribir_salidas(resultado, filas, carpeta_evidencias=getattr(args, "salida", None))
    print(tabla_resumen(resultado))
    print(f"\nResultados: {ruta_json}\nDetalle por frase: {ruta_csv}")
    if not args.sin_kit and "muestras_mos" in resultado:
        print(f"Kit de MOS: {_carpeta_muestras()} (instrucciones en LEEME.txt)")
    return 0
