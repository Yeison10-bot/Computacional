"""Métricas de la evaluación de voz: normalización, WER/CER, vocabulario del dominio, RTF, F1 del VAD, IC 95 %."""

import math

import pytest

from backend.app.voz.evaluacion import metricas


def test_normalizar_quita_tildes_signos_y_pasa_digitos_a_palabras():
    assert metricas.normalizar_wer("¿Cuántas latas quedan?") == "cuantas latas quedan"
    assert metricas.normalizar_wer("Dame 2 botellas") == "dame dos botellas"


@pytest.mark.parametrize("texto", ["3.000", "3000", "tres mil", "Tres mil"])
def test_miles_se_unifican_como_palabras(texto):
    assert metricas.normalizar_wer(f"cuesta {texto} pesos") == "cuesta tres mil pesos"


def test_numero_con_palabras_y_con_digitos_coinciden():
    assert metricas.normalizar_wer("vendí 15 latas") == metricas.normalizar_wer("vendí quince latas")
    assert metricas.normalizar_wer("cuesta 3500") == "cuesta tres mil quinientos"


def test_wer_y_cer_de_coincidencia_exacta_son_cero():
    assert metricas.wer(["Hola, ¿qué tal?"], ["hola que tal"]) == 0.0
    assert metricas.cer(["Hola, ¿qué tal?"], ["hola que tal"]) == 0.0


def test_wer_cuenta_sustituciones_omisiones_e_inserciones():
    # 4 palabras de referencia: 1 sustitución + 1 omisión = 2/4
    assert metricas.wer(["cuantas latas quedan hoy"], ["cuantas botellas quedan"]) == pytest.approx(0.5)
    assert metricas.wer(["una dos"], ["una dos tres"]) == pytest.approx(0.5)  # inserción


def test_wer_agregado_pesa_por_palabras_no_por_frase():
    # frase 1: 1 error de 2 palabras; frase 2: 0 errores de 8 palabras -> 1/10 y no 0.25
    assert metricas.wer(["a b", "c d e f g h i j"], ["a x", "c d e f g h i j"]) == pytest.approx(0.1)


def test_wer_con_hipotesis_vacia_es_uno():
    assert metricas.wer(["cuantas latas quedan"], [""]) == pytest.approx(1.0)


def test_wer_ignora_referencias_vacias():
    assert metricas.wer(["", "hola mundo"], ["algo", "hola mundo"]) == 0.0
    assert math.isnan(metricas.wer([""], [""]))


def test_wer_de_frase():
    assert metricas.wer_frase("hola mundo", "hola") == pytest.approx(0.5)


def test_sustituciones_mas_frecuentes():
    refs = ["cuantas latas quedan", "cuantas latas hay", "dame una botella"]
    hips = ["cuantas lacas quedan", "cuantas lacas hay", "dame una botella"]
    top = metricas.sustituciones_top(refs, hips, n=3)
    assert top[0] == {"ref": "latas", "hip": "lacas", "veces": 2}


def test_vocabulario_de_dominio_incluye_sinonimos_y_raices_de_intencion():
    assert metricas.es_palabra_dominio("galletas")
    assert metricas.es_palabra_dominio("leche")
    assert metricas.es_palabra_dominio("vendio")      # raíz "vend"
    assert metricas.es_palabra_dominio("precio")
    assert metricas.es_palabra_dominio("quedan")
    assert not metricas.es_palabra_dominio("hola")


def test_recall_dominio_cuenta_apariciones_de_la_referencia_presentes_en_la_hipotesis():
    refs = ["cuantas leches quedan", "cuanto vendio hoy"]
    hips = ["cuantas lechas quedan", "cuanto vendio hoy"]
    r = metricas.recall_dominio(refs, hips)
    assert r["total"] == 3 and r["encontradas"] == 2
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["por_palabra"]["leches"] == {"encontradas": 0, "total": 1}
    assert r["por_palabra"]["quedan"] == {"encontradas": 1, "total": 1}


def test_recall_dominio_no_cuenta_dos_veces_una_palabra_repetida_una_vez():
    r = metricas.recall_dominio(["leche leche"], ["leche"])
    assert (r["encontradas"], r["total"]) == (1, 2)


def test_recall_dominio_sin_palabras_de_dominio_es_nan():
    assert math.isnan(metricas.recall_dominio(["hola buenos dias"], ["hola"])["recall"])


def test_rtf_y_latencias():
    assert metricas.rtf([1.0, 3.0], [4.0, 4.0]) == pytest.approx(0.5)
    lat = metricas.latencias([1.0, 2.0, 3.0, 4.0, 10.0])
    assert lat["media_s"] == pytest.approx(4.0)
    assert lat["p90_s"] == pytest.approx(7.6)


def test_f1_vad_por_cuadros_perfecto_y_parcial():
    perfecto = metricas.f1_vad([(1.0, 2.0)], [(1.0, 2.0)], duracion_s=3.0)
    assert perfecto["f1"] == pytest.approx(1.0)
    # se predice la mitad de la voz y nada más: precisión 1, exhaustividad 0.5
    mitad = metricas.f1_vad([(1.0, 1.5)], [(1.0, 2.0)], duracion_s=3.0)
    assert mitad["precision"] == pytest.approx(1.0)
    assert mitad["recall"] == pytest.approx(0.5, abs=0.01)
    assert mitad["f1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5, abs=0.01)


def test_f1_vad_falsa_alarma_baja_la_precision():
    r = metricas.f1_vad([(0.0, 2.0)], [(1.0, 2.0)], duracion_s=3.0)
    assert r["recall"] == pytest.approx(1.0)
    assert r["precision"] == pytest.approx(0.5, abs=0.01)


def test_f1_vad_se_puede_agregar_sumando_conteos():
    a = metricas.f1_vad([(0.0, 1.0)], [(0.0, 1.0)], duracion_s=2.0)
    b = metricas.f1_vad([], [(0.0, 1.0)], duracion_s=2.0)
    total = metricas.f1_desde_conteos(a["tp"] + b["tp"], a["fp"] + b["fp"], a["fn"] + b["fn"])
    assert total["recall"] == pytest.approx(0.5)
    assert total["precision"] == pytest.approx(1.0)


def test_media_con_intervalo_de_confianza_t():
    r = metricas.media_ic95([4, 5, 3, 4, 4])
    assert r["media"] == pytest.approx(4.0)
    assert r["n"] == 5
    # t(0.975, 4 gl) = 2.776; desviación muestral = sqrt(0.5); semiancho = 2.776 * sqrt(0.5) / sqrt(5)
    assert r["ic95"] == pytest.approx(2.776 * math.sqrt(0.5) / math.sqrt(5), abs=1e-3)


def test_media_con_una_muestra_no_tiene_intervalo():
    r = metricas.media_ic95([4])
    assert r["media"] == 4 and r["ic95"] is None
