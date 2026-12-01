"""Punto de entrada:  python -m backend.app.voz.evaluacion <subcomando> [opciones]

Subcomandos: stt (reconocedores), vad (detectores de voz), tts (voces de síntesis), mos (naturalidad según los
oyentes) e informe (tablas y gráficas con lo que haya en docs/evidencias/voz/). Para añadir uno basta una entrada
más en COMANDOS.

Carpetas útiles (ver docs/05_investigacion_modelos_voz.md, sección 6):
  datos/voz/<hablante>/        grabaciones reales hechas en la página /grabaciones (el conjunto que cuenta)
  datos/voz/_ruido/*.wav       sonido ambiente real de la cafetería u otro lugar (opcional, para el conjunto "ruido")
  datos/voz/_muestras_tts/     kit de MOS que genera tts (los oyentes llenan mos_<nombre>.csv; luego: mos)
  docs/evidencias/voz/         resultados agregados (JSON, Markdown, gráficas)
"""

import argparse
import sys

from . import comparar_stt, comparar_tts, comparar_vad, conjuntos, informe, mos, motores_stt, motores_tts


def _lista_modelos(texto: str) -> list:
    try:
        return motores_stt.lista_de_modelos(texto)
    except Exception as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _opciones_stt(p: argparse.ArgumentParser):
    p.add_argument("--conjunto", choices=["grabaciones", "sintetico"], default="grabaciones",
                   help="grabaciones = voces reales de datos/voz/<hablante>/ (la evaluación que cuenta); "
                        "sintetico = frases de prueba dichas por voces de Piper, con ruido (solo valida y mide robustez)")
    p.add_argument("--modelos", type=_lista_modelos, default=None,
                   help="lista separada por comas; por defecto todos: " + ", ".join(motores_stt.CONFIGS))
    p.add_argument("--limite", type=int, default=None, help="solo las N primeras frases (para pruebas rápidas)")
    p.add_argument("--dispositivo", choices=["auto", "cpu", "cuda"], default="auto",
                   help="dispositivo de Whisper (Parakeet y Vosk siempre usan CPU)")
    p.add_argument("--semilla", type=int, default=42, help="semilla del azar (por defecto 42)")
    _opcion_frases(p)


def _opcion_frases(p: argparse.ArgumentParser):
    p.add_argument("--frases", choices=list(conjuntos.FRASES_GRABACIONES), default="prueba",
                   help="qué grabaciones reales usar: prueba (el corpus de evaluación, por defecto), entrenamiento "
                        "o todas")


def _opciones_vad(p: argparse.ArgumentParser):
    _opcion_frases(p)
    p.add_argument("--conjunto", choices=list(comparar_vad.CONJUNTOS), default="todos",
                   help="grabaciones = voces reales de datos/voz/<hablante>/; sintetico = frases de prueba dichas por "
                        "voces de Piper con ruido (el F1 por cuadros solo se puede medir con él); todos = ambos. "
                        "Los clips de ruido (con los WAV de datos/voz/_ruido/ si existen) se usan siempre")
    p.add_argument("--modelo", default=comparar_vad.MODELO_POR_DEFECTO,
                   help="configuración de Whisper para los experimentos de alucinaciones y de WER "
                        "(por defecto %(default)s)")
    p.add_argument("--limite", type=int, default=None, help="solo las N primeras frases (para pruebas rápidas)")
    p.add_argument("--dispositivo", choices=["auto", "cpu", "cuda"], default="auto", help="dispositivo de Whisper")
    p.add_argument("--semilla", type=int, default=42, help="semilla del azar (por defecto 42)")


def _lista_voces(texto: str) -> list:
    try:
        return motores_tts.lista_de_voces(texto)
    except Exception as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _opciones_tts(p: argparse.ArgumentParser):
    p.add_argument("--voces", type=_lista_voces, default=None,
                   help="lista 'motor:voz' separada por comas; por defecto todas: " + ", ".join(motores_tts.CONFIGS_TTS)
                        + ". Kokoro es opcional: sin kokoro-onnx esas voces quedan como 'no instalado'")
    p.add_argument("--asr", choices=list(comparar_tts.TAMANOS_ASR), default=comparar_tts.ASR_POR_DEFECTO,
                   help="tamaño de Whisper que transcribe el audio sintetizado para medir la inteligibilidad "
                        "(por defecto %(default)s; small es más rápido)")
    p.add_argument("--limite", type=int, default=None, help="solo las N primeras frases (para pruebas rápidas)")
    p.add_argument("--dispositivo", choices=["auto", "cpu", "cuda"], default="auto", help="dispositivo de Whisper")
    p.add_argument("--semilla", type=int, default=42, help="semilla del azar (por defecto 42)")
    p.add_argument("--sin-kit", action="store_true", dest="sin_kit",
                   help="no exportar el kit de MOS a datos/voz/_muestras_tts/")


def _opciones_mos(p: argparse.ArgumentParser):
    p.add_argument("--respuestas", nargs="+", default=None, metavar="CSV",
                   help="CSV con columnas oyente, muestra, puntaje (uno por oyente); por defecto todos los "
                        "mos_*.csv de datos/voz/_muestras_tts/")
    p.add_argument("--clave", default=None,
                   help="clave oculta muestra -> voz; por defecto datos/voz/_muestras_tts/clave_oculta.csv")
    p.add_argument("--codigos", default=None, metavar="TXT",
                   help="archivo de texto con los códigos MOS1;<nombre>;<dígitos> de la página web de la prueba; "
                        "se convierten en mos_<nombre>.csv junto a la clave antes de calcular")


COMANDOS = {
    "stt": ("Compara reconocedores de voz (WER, CER, RTF, intención, producto)", _opciones_stt, comparar_stt.main),
    "vad": ("Compara detectores de actividad de voz (F1, falsas alarmas, alucinaciones de Whisper)", _opciones_vad,
            comparar_vad.main),
    "tts": ("Compara voces de síntesis (RTF, inteligibilidad) y exporta el kit de MOS", _opciones_tts, comparar_tts.main),
    "mos": ("Calcula el MOS (media e IC 95 %) a partir de las respuestas de los oyentes", _opciones_mos, mos.main),
    "informe": ("Genera resultados_voz.md y las gráficas a partir de los JSON", lambda p: None, informe.main),
}


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m backend.app.voz.evaluacion",
                                     description="Evaluación reproducible de los modelos de voz.")
    sub = parser.add_subparsers(dest="orden", required=True)
    for nombre, (ayuda, opciones, _) in COMANDOS.items():
        p = sub.add_parser(nombre, help=ayuda, description=ayuda)
        opciones(p)
        p.add_argument("--salida", default=None, metavar="CARPETA",
                       help="carpeta de los resultados (por defecto docs/evidencias/voz/); sirve para guardar aparte "
                            "las mediciones de otro equipo sin pisar las existentes")
    return parser


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = construir_parser().parse_args(argv)
    return COMANDOS[args.orden][2](args)


if __name__ == "__main__":
    sys.exit(main())
