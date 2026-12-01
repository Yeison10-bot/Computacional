"""Informe en Markdown y gráficas a partir de los JSON de resultados (con datos inventados)."""

import json

import pytest

from backend.app.voz.evaluacion import __main__ as cli
from backend.app.voz.evaluacion import informe

MAQUINA = {"procesador": "Intel(R) Core(TM) i7", "nucleos": 12, "so": "Windows-11", "python": "3.11.9",
           "gpu": "NVIDIA GeForce RTX 3050", "dispositivo": "cpu",
           "paquetes": {"faster-whisper": "1.2.1", "kokoro-onnx": None}}


def config_stt(wer, rtf, dispositivo="cpu", recall=0.95, por_palabra=None, estado="ok"):
    if estado != "ok":
        return {"estado": estado, "detalle": "falta algo"}
    por_condicion = {c: {"wer": wer + d, "rtf": rtf} for c, d in
                     (("limpio", 0.0), ("snr20", 0.02), ("snr10", 0.05), ("snr5", 0.1), ("snr0", 0.3))}
    return {"estado": "ok", "motor": "faster-whisper", "modelo": "x", "dispositivo": dispositivo, "tamano_mb": 460.0,
            "carga_s": 1.2,
            "global": {"wer": wer, "cer": wer / 2, "rtf": rtf, "latencia_media_s": 1.0, "latencia_p90_s": 1.5,
                       "intencion_exactitud": 0.9, "intencion_exactitud_referencia": 0.95, "producto_exactitud": 0.85,
                       "recall_dominio": recall, "n_clips": 50,
                       "recall_dominio_por_palabra": por_palabra or {}},
            "por_condicion": por_condicion}


def stt(conjunto, configs):
    return {"tipo": "stt", "conjunto": conjunto, "sintetico": conjunto == "sintetico", "n_muestras": 50,
            "fecha": "2026-11-28T10:00:00", "maquina": MAQUINA, "configs": configs}


CONFIGS = {"whisper:tiny": config_stt(0.30, 0.05), "whisper:small": config_stt(0.12, 0.30),
           "whisper:medium": config_stt(0.08, 0.80), "whisper:turbo": config_stt(0.06, 0.20, dispositivo="cuda"),
           "vosk": config_stt(0.0, 0.0, estado="no instalado")}


def vad_json():
    f1 = lambda v: {"precision": v, "recall": v, "f1": v}
    return {"tipo": "vad", "modelo_whisper": "whisper:small", "maquina": MAQUINA,
            "conjuntos": {"sintetico": 50, "grabaciones": 0, "ruido": 13},
            "detectores": {"silero-vad": {"estado": "ok", "rtf": 0.01}, "energia": {"estado": "ok", "rtf": 0.001},
                           "webrtc-3": {"estado": "no instalado", "detalle": "falta"}},
            "f1_sintetico": {"silero-vad": {c: f1(v) for c, v in (("limpio", 0.97), ("snr0", 0.8), ("global", 0.9))},
                             "energia": {c: f1(v) for c, v in (("limpio", 0.9), ("snr0", 0.4), ("global", 0.7))}},
            "deteccion_grabaciones": {},
            "falsa_alarma_ruido": {"silero-vad": {"clips": 13, "con_voz": 0, "tasa": 0.0, "por_tipo": {}},
                                   "energia": {"clips": 13, "con_voz": 3, "tasa": 0.23, "por_tipo": {}}},
            "alucinaciones": {"sin_vad": {"clips": 13, "con_texto": 6, "tasa": 0.46, "llamadas_al_reconocedor": 13,
                                          "ejemplos": [{"clip": "ruido_rosa_-40dBFS", "texto": "¡Suscríbete!"}]},
                              "silero-vad": {"clips": 13, "con_texto": 0, "tasa": 0.0, "llamadas_al_reconocedor": 0,
                                             "ejemplos": []}},
            "wer_recorte": {"conjunto": "sintetico", "sintetico": True, "modelo": "whisper:small",
                            "detector": "silero-vad",
                            "sin_vad": {"global": {"wer": 0.15}, "por_condicion": {}},
                            "con_vad": {"global": {"wer": 0.12}, "por_condicion": {}, "clips_sin_voz_detectada": 0}}}


def tts_json():
    voz = lambda wer, rtf: {"estado": "ok", "motor": "piper", "voz": "v", "tamano_mb": 60.0, "frecuencia_hz": 22050,
                            "carga_s": 0.5, "rtf": rtf, "latencia_media_s": 0.8, "latencia_p90_s": 1.2,
                            "wer": wer, "cer": wer / 2, "n_frases": 29, "duracion_media_s": 5.0}
    return {"tipo": "tts", "asr": "whisper:medium:sin_prompt", "n_frases": 29, "maquina": MAQUINA,
            "voces": {"piper:es_MX-claude-high": voz(0.03, 0.12), "kokoro:ef_dora": voz(0.05, 0.45),
                      "kokoro:em_alex": {"estado": "no instalado", "detalle": "falta kokoro-onnx"}}}


MOS = {"tipo": "mos", "oyentes": 3, "respuestas": 60, "nota": "informal",
       "voces": {"piper:es_MX-claude-high": {"puntajes": {"media": 3.9, "ic95": 0.4, "n": 30},
                                             "por_oyente": {"media": 3.9, "ic95": 1.1, "n": 3}}}}


# ---------------------------------------------------------------- regla de decisión

def test_elige_el_menor_wer_con_rtf_en_cpu_menor_que_medio():
    elegido = informe.elegir_asr(stt("grabaciones", CONFIGS))
    assert elegido["config"] == "whisper:small"           # medium es mejor pero RTF 0,8; turbo se midió en GPU
    assert elegido["wer"] == 0.12 and elegido["rtf"] == 0.30


def test_sin_candidatos_en_cpu_no_elige_nada():
    assert informe.elegir_asr(stt("grabaciones", {"a": config_stt(0.1, 0.9), "b": config_stt(0.1, 0.1, "cuda")})) is None
    assert informe.elegir_asr(stt("grabaciones", {"a": config_stt(0, 0, estado="error")})) is None


def test_palabras_a_ajustar_lista_las_que_fallan():
    por_palabra = {"cuca": {"encontradas": 2, "total": 10}, "leche": {"encontradas": 10, "total": 10},
                   "ducales": {"encontradas": 8, "total": 10}}
    cfg = config_stt(0.1, 0.1, recall=0.67, por_palabra=por_palabra)
    palabras = informe.palabras_a_ajustar(cfg)
    assert [p["palabra"] for p in palabras] == ["cuca", "ducales"] and palabras[0]["recall"] == pytest.approx(0.2)


# ---------------------------------------------------------------- Markdown

def todos():
    return {"stt_grabaciones": stt("grabaciones", {**CONFIGS, "whisper:small": config_stt(
        0.12, 0.30, recall=0.7, por_palabra={"cuca": {"encontradas": 3, "total": 10}})}),
            "stt_sintetico": stt("sintetico", CONFIGS), "vad": vad_json(), "tts": tts_json(), "mos": MOS}


def test_markdown_completo_tiene_una_tabla_por_componente_y_las_advertencias():
    md = informe.generar_markdown(todos(), graficas=["asr_wer_vs_rtf.png"])
    for titulo in ("## 1. Reconocimiento de voz", "## 2. Detección de actividad de voz", "## 3. Síntesis de voz"):
        assert titulo in md
    assert "SINTÉTICO" in md and "no es voz humana" in md          # advertencia del conjunto sintético
    assert "RTX 3050" in md and "3.11.9" in md                     # datos de la máquina
    assert "| whisper:small |" in md and "no instalado" in md      # tabla de ASR con el estado de lo que falta
    assert "silero-vad" in md and "¡Suscríbete!" in md             # VAD y ejemplo de alucinación
    assert "piper:es_MX-claude-high" in md and "3.90" in md        # TTS y MOS
    assert "![" in md and "asr_wer_vs_rtf.png" in md


def test_markdown_comenta_si_el_recorte_del_vad_empeora_el_wer():
    d = todos()
    assert "no se come palabras" in informe.generar_markdown(d, graficas=[])           # 0,15 sin VAD, 0,12 con VAD
    d["vad"]["wer_recorte"]["con_vad"]["global"]["wer"] = 0.30
    md = informe.generar_markdown(d, graficas=[])
    assert "revise si el VAD corta palabras" in md and "no se come palabras" not in md


def test_markdown_aplica_la_regla_de_decision_y_el_ajuste_fino():
    md = informe.generar_markdown(todos(), graficas=[])
    assert "whisper:small" in md and "menor WER con RTF en CPU menor que 0,5" in md
    assert "ajuste fino" in md and "cuca" in md                    # recall de dominio 0,70 < 0,90 en grabaciones


def test_markdown_sin_ajuste_fino_si_el_recall_alcanza():
    d = todos()
    d["stt_grabaciones"] = stt("grabaciones", CONFIGS)             # recall 0,95
    assert "no hace falta ajuste fino" in informe.generar_markdown(d, graficas=[]).lower()


def test_markdown_sin_grabaciones_avisa_que_la_decision_es_provisional():
    d = todos()
    del d["stt_grabaciones"]
    md = informe.generar_markdown(d, graficas=[])
    assert "provisional" in md and "grabaciones" in md


def test_markdown_con_json_ausentes_dice_que_no_hay_resultados():
    md = informe.generar_markdown({}, graficas=[])
    assert md.count("Todavía no hay resultados") >= 3
    assert "python -m backend.app.voz.evaluacion stt" in md
    assert "MOS" not in md                            # sin respuestas de oyentes no se muestra la sección


def test_markdown_solo_con_vad_no_falla():
    md = informe.generar_markdown({"vad": vad_json()}, graficas=[])
    assert "silero-vad" in md and "Todavía no hay resultados" in md


# ---------------------------------------------------------------- gráficas

def test_graficas_crea_los_cuatro_png(tmp_path):
    rutas = informe.generar_graficas(todos(), tmp_path)
    assert sorted(p.name for p in rutas) == ["asr_wer_por_snr.png", "asr_wer_vs_rtf.png", "tts_inteligibilidad_vs_rtf.png",
                                             "vad_f1_por_snr.png"]
    assert all(p.stat().st_size > 1000 and p.read_bytes()[:4] == b"\x89PNG" for p in rutas)


def test_graficas_omite_las_que_no_tienen_datos(tmp_path):
    rutas = informe.generar_graficas({"vad": vad_json()}, tmp_path)
    assert [p.name for p in rutas] == ["vad_f1_por_snr.png"]
    assert informe.generar_graficas({}, tmp_path) == []


# ---------------------------------------------------------------- recorrido completo

def test_main_lee_los_json_y_escribe_el_informe(tmp_path, monkeypatch):
    monkeypatch.setattr(informe, "CARPETA_EVIDENCIAS", tmp_path)
    (tmp_path / "vad.json").write_text(json.dumps(vad_json()), encoding="utf-8")
    (tmp_path / "tts.json").write_text(json.dumps(tts_json()), encoding="utf-8")
    assert informe.main(cli.construir_parser().parse_args(["informe"])) == 0
    md = (tmp_path / "resultados_voz.md").read_text(encoding="utf-8")
    assert "silero-vad" in md and "![" in md
    assert (tmp_path / "vad_f1_por_snr.png").is_file() and (tmp_path / "tts_inteligibilidad_vs_rtf.png").is_file()


def test_main_con_salida_usa_otra_carpeta_y_no_toca_la_de_siempre(tmp_path, monkeypatch):
    normal, otra = tmp_path / "normal", tmp_path / "portatil"
    monkeypatch.setattr(informe, "CARPETA_EVIDENCIAS", normal)
    otra.mkdir()
    (otra / "vad.json").write_text(json.dumps(vad_json()), encoding="utf-8")
    args = cli.construir_parser().parse_args(["informe", "--salida", str(otra)])
    assert informe.main(args) == 0
    assert (otra / "resultados_voz.md").is_file()
    assert not normal.exists()


def test_todos_los_subcomandos_aceptan_salida():
    for orden in ("stt", "vad", "tts", "mos", "informe"):
        assert cli.construir_parser().parse_args([orden]).salida is None
        assert cli.construir_parser().parse_args([orden, "--salida", "x"]).salida == "x"


def test_main_ignora_un_json_corrupto_y_lo_informa(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(informe, "CARPETA_EVIDENCIAS", tmp_path)
    (tmp_path / "vad.json").write_text("{no es json", encoding="utf-8")
    assert informe.main(cli.construir_parser().parse_args(["informe"])) == 0
    assert "vad.json" in capsys.readouterr().out
