"""Entrena y evalúa el clasificador de intenciones y guarda el modelo y sus métricas.

Ejecutar desde la raíz del proyecto (con el mismo Python que usa iniciar.ps1):
    .\\.venv\\Scripts\\python.exe -m backend.app.lenguaje.entrenar

Genera:
    backend/app/lenguaje/modelo/intenciones.joblib   modelo listo para usar
    backend/app/lenguaje/modelo/metricas.json        comparación, umbral (CV), métricas de prueba y matriz de confusión
    docs/evidencias/matriz_confusion_intenciones.png gráfica de la matriz de confusión
"""

import json
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo se guarda el archivo
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate  # noqa: E402

from .clasificador import (CANDIDATOS, CARPETA, CSV_ENTRENAMIENTO, CSV_PRUEBA, RUTA_METRICAS,  # noqa: E402
                           Clasificador, cargar_frases, construir_pipeline,
                           guardar_modelo)
from .intenciones import CLAVES, DESCONOCIDA  # noqa: E402

RAIZ = CARPETA.parents[2]
RUTA_MATRIZ = RAIZ / "docs" / "evidencias" / "matriz_confusion_intenciones.png"
PLIEGUES = 5
SEMILLA = 42
GRILLA_UMBRAL = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70)


def comparar_modelos(frases: list[str], etiquetas: list[str]) -> list[dict]:
    """Validación cruzada estratificada (5 pliegues) de cada modelo candidato."""
    pliegues = StratifiedKFold(n_splits=PLIEGUES, shuffle=True, random_state=SEMILLA)
    resultados = []
    for nombre in CANDIDATOS:
        r = cross_validate(construir_pipeline(nombre), frases, etiquetas, cv=pliegues,
                           scoring=("accuracy", "f1_macro", "neg_log_loss"))
        resultados.append({"modelo": nombre,
                           "exactitud_cv": round(float(r["test_accuracy"].mean()), 4),
                           "f1_macro_cv": round(float(r["test_f1_macro"].mean()), 4),
                           "desviacion_f1_cv": round(float(r["test_f1_macro"].std()), 4),
                           "log_loss_cv": round(float(-r["test_neg_log_loss"].mean()), 4)})
    return resultados


def elegir_mejor(comparacion: list[dict]) -> str:
    """El modelo con mejor F1 macro; las diferencias menores que su desviación estándar son empate.

    Entre los empatados se elige el de menor pérdida logarítmica (log loss): es el que entrega
    probabilidades más confiables, y la confianza es lo que el umbral de `desconocida` utiliza.
    """
    mejor = max(comparacion, key=lambda c: c["f1_macro_cv"])
    empatados = [c for c in comparacion if c["f1_macro_cv"] >= mejor["f1_macro_cv"] - mejor["desviacion_f1_cv"]]
    return min(empatados, key=lambda c: c["log_loss_cv"])["modelo"]


def evaluar(clasificador: Clasificador, frases: list[str], esperadas: list[str],
            umbral: float | None = None) -> dict:
    """Exactitud, F1 macro, métricas por clase y matriz de confusión sobre un conjunto de frases."""
    obtenidas = [clasificador.clasificar(f, umbral)["intencion"] for f in frases]
    etiquetas = [c for c in CLAVES + [DESCONOCIDA] if c in set(esperadas) | set(obtenidas)]
    precision, recall, f1, soporte = precision_recall_fscore_support(
        esperadas, obtenidas, labels=etiquetas, zero_division=0)
    return {
        "exactitud": round(float(accuracy_score(esperadas, obtenidas)), 4),
        "f1_macro": round(float(f1_score(esperadas, obtenidas, labels=etiquetas, average="macro",
                                          zero_division=0)), 4),
        "frases": len(frases),
        "por_clase": [{"intencion": c, "precision": round(float(p), 4), "recall": round(float(r), 4),
                       "f1": round(float(f), 4), "soporte": int(s)}
                      for c, p, r, f, s in zip(etiquetas, precision, recall, f1, soporte)],
        "matriz_confusion": {"etiquetas": etiquetas,
                             "valores": confusion_matrix(esperadas, obtenidas, labels=etiquetas).tolist()},
    }


def elegir_umbral(frases: list[str], etiquetas: list[str], nombre: str) -> tuple[float, list[dict]]:
    """Elige el umbral de confianza solo con datos de entrenamiento (nunca con el de prueba).

    Obtiene con la misma validación cruzada estratificada las probabilidades "fuera de pliegue"
    de cada frase (el modelo no la vio al calcularlas), aplica la regla de `Clasificador.clasificar`
    (confianza menor que el umbral -> `desconocida`) a cada valor de la rejilla y se queda con el
    de mayor F1 macro. En caso de empate gana el umbral más pequeño. Devuelve (umbral, barrido).
    """
    pliegues = StratifiedKFold(n_splits=PLIEGUES, shuffle=True, random_state=SEMILLA)
    probas = cross_val_predict(construir_pipeline(nombre), frases, etiquetas, cv=pliegues,
                               method="predict_proba")
    clases = np.array(sorted(set(etiquetas)))  # mismo orden de columnas que `classes_`
    mejor_clase, confianza = clases[probas.argmax(axis=1)], probas.max(axis=1)
    barrido = []
    for umbral in GRILLA_UMBRAL:
        obtenidas = np.where(confianza >= umbral, mejor_clase, DESCONOCIDA)
        barrido.append({"umbral": umbral,
                        "exactitud": round(float(accuracy_score(etiquetas, obtenidas)), 4),
                        "f1_macro": round(float(f1_score(etiquetas, obtenidas, labels=list(clases),
                                                          average="macro", zero_division=0)), 4)})
    mejor = max(b["f1_macro"] for b in barrido)
    return next(b["umbral"] for b in barrido if b["f1_macro"] == mejor), barrido  # el primero = el menor


def dibujar_matriz(matriz: dict, ruta, titulo: str):
    etiquetas, valores = matriz["etiquetas"], np.array(matriz["valores"])
    fig, ax = plt.subplots(figsize=(8.5, 7))
    imagen = ax.imshow(valores, cmap="Blues")
    ax.set_xticks(range(len(etiquetas)), etiquetas, rotation=45, ha="right")
    ax.set_yticks(range(len(etiquetas)), etiquetas)
    ax.set_xlabel("Intención predicha")
    ax.set_ylabel("Intención real")
    ax.set_title(titulo)
    for i in range(len(etiquetas)):
        for j in range(len(etiquetas)):
            ax.text(j, i, valores[i, j], ha="center", va="center",
                    color="white" if valores[i, j] > valores.max() / 2 else "black")
    fig.colorbar(imagen, ax=ax, fraction=0.046)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    frases, etiquetas = cargar_frases(CSV_ENTRENAMIENTO)
    prueba, esperadas = cargar_frases(CSV_PRUEBA)
    print(f"Entrenamiento: {len(frases)} frases ({len(set(etiquetas))} intenciones). Prueba: {len(prueba)} frases.")

    print(f"\nValidación cruzada estratificada de {PLIEGUES} pliegues:")
    comparacion = comparar_modelos(frases, etiquetas)
    for c in comparacion:
        print(f"  {c['modelo']:<26} exactitud {c['exactitud_cv']:.4f}   F1 macro {c['f1_macro_cv']:.4f}"
              f" (±{c['desviacion_f1_cv']:.4f})   log loss {c['log_loss_cv']:.3f}")
    mejor = elegir_mejor(comparacion)
    print(f"Modelo elegido: {mejor}")

    umbral, barrido = elegir_umbral(frases, etiquetas, mejor)
    print("Umbral por validación cruzada (F1 macro): "
          + "; ".join(f"{b['umbral']:.2f} -> {b['f1_macro']:.3f}" for b in barrido))
    print(f"Umbral elegido: {umbral:.2f}")

    pipeline = construir_pipeline(mejor).fit(frases, etiquetas)
    entrenado_en = datetime.now().isoformat(timespec="seconds")
    clasificador = Clasificador(pipeline, mejor, len(frases), entrenado_en, "archivo", umbral)
    resultado = evaluar(clasificador, prueba, esperadas)  # el conjunto de prueba se evalúa una sola vez

    print(f"\nPrueba (umbral {umbral:.2f}): exactitud {resultado['exactitud']:.4f}, F1 macro {resultado['f1_macro']:.4f}")
    for c in resultado["por_clase"]:
        print(f"  {c['intencion']:<18} P {c['precision']:.2f}  R {c['recall']:.2f}  F1 {c['f1']:.2f}  n={c['soporte']}")

    guardar_modelo(clasificador)
    metricas = {
        "modelo": {"nombre": mejor, "frases_entrenamiento": len(frases), "entrenado_en": entrenado_en,
                   "umbral_confianza": umbral, "pliegues_cv": PLIEGUES},
        "comparacion": comparacion,
        "prueba": resultado,
        "barrido_umbral_cv": barrido,
    }
    RUTA_METRICAS.write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    dibujar_matriz(resultado["matriz_confusion"], RUTA_MATRIZ,
                   f"Matriz de confusión en prueba ({mejor}, exactitud {resultado['exactitud']:.2f})")
    print(f"\nGuardado: {RUTA_METRICAS.parent / 'intenciones.joblib'}\n          {RUTA_METRICAS}\n          {RUTA_MATRIZ}")


if __name__ == "__main__":
    main()
