"""Clasificador de intenciones: TF-IDF (palabras y caracteres) + un modelo lineal entrenado.

En ejecución el modelo se carga una sola vez desde `modelo/intenciones.joblib`. Si el archivo
no existe o no se puede leer (otra versión de scikit-learn, archivo dañado), se entrena en
memoria con el CSV de entrenamiento: así la aplicación nunca se rompe por esto.
El entrenamiento y la evaluación completos están en `entrenar.py`.
"""

import csv
import threading
from datetime import datetime
from pathlib import Path

import joblib
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .intenciones import DESCONOCIDA
from .texto import normalizar

CARPETA = Path(__file__).resolve().parent
CSV_ENTRENAMIENTO = CARPETA / "datos" / "frases_entrenamiento.csv"
CSV_PRUEBA = CARPETA / "datos" / "frases_prueba.csv"
RUTA_MODELO = CARPETA / "modelo" / "intenciones.joblib"
RUTA_METRICAS = CARPETA / "modelo" / "metricas.json"

# Umbral de respaldo: lo usa un modelo entrenado en memoria, sin el barrido de `entrenar.py`.
# El modelo guardado trae el suyo, elegido con validación cruzada (ver docs/04_lenguaje_natural.md).
UMBRAL_CONFIANZA = 0.45

# Modelos que se comparan con validación cruzada; todos entregan una probabilidad por intención.
CANDIDATOS = {
    "Naive Bayes multinomial": lambda: MultinomialNB(alpha=0.05),
    "Regresión logística": lambda: LogisticRegression(C=30, max_iter=3000),
    "SVM lineal (calibrado)": lambda: CalibratedClassifierCV(LinearSVC(C=1.0), cv=3),
}
MODELO_POR_DEFECTO = "Regresión logística"


def cargar_frases(ruta: Path) -> tuple[list[str], list[str]]:
    """Lee un CSV `intencion,frase` y devuelve (frases, etiquetas)."""
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    return [f["frase"] for f in filas], [f["intencion"] for f in filas]


def construir_pipeline(nombre: str) -> Pipeline:
    """TF-IDF de palabras (1-2) y de caracteres (2-5, dentro de cada palabra) + el modelo `nombre`.

    Los n-gramas de caracteres toleran errores de escritura y de reconocimiento de voz
    ("gasosa", "cafee") que un vocabulario de palabras exactas no vería.
    """
    vectores = FeatureUnion([
        ("palabras", TfidfVectorizer(preprocessor=normalizar, ngram_range=(1, 2), sublinear_tf=True)),
        ("caracteres", TfidfVectorizer(preprocessor=normalizar, analyzer="char_wb", ngram_range=(2, 5),
                                       sublinear_tf=True)),
    ])
    return Pipeline([("vectores", vectores), ("modelo", CANDIDATOS[nombre]())])


class Clasificador:
    def __init__(self, pipeline: Pipeline, nombre: str, frases_entrenamiento: int,
                 entrenado_en: str | None, origen: str, umbral: float = UMBRAL_CONFIANZA):
        self.pipeline = pipeline
        self.nombre = nombre
        self.frases_entrenamiento = frases_entrenamiento
        self.entrenado_en = entrenado_en
        self.origen = origen  # "archivo" o "memoria"
        self.umbral = umbral  # por debajo de esta confianza la pregunta es "desconocida"

    def probabilidades(self, texto: str) -> list[tuple[str, float]]:
        """(intención, probabilidad) de mayor a menor."""
        probas = self.pipeline.predict_proba([texto])[0]
        pares = zip((str(c) for c in self.pipeline.classes_), (float(p) for p in probas))
        return sorted(pares, key=lambda par: par[1], reverse=True)

    def clasificar(self, texto: str, umbral: float | None = None) -> dict:
        """Intención, confianza y las 3 mejores alternativas; `desconocida` si no llega al umbral.

        Sin `umbral` explícito se usa el del propio modelo."""
        umbral = self.umbral if umbral is None else umbral
        if not normalizar(texto):
            return {"intencion": DESCONOCIDA, "confianza": 0.0, "alternativas": []}
        ordenadas = self.probabilidades(texto)
        intencion, confianza = ordenadas[0]
        return {
            "intencion": intencion if confianza >= umbral else DESCONOCIDA,
            "confianza": round(confianza, 4),
            "alternativas": [{"intencion": i, "confianza": round(p, 4)} for i, p in ordenadas[:3]],
        }


def entrenar_en_memoria(nombre: str | None = None) -> Clasificador:
    """Entrena con el CSV de entrenamiento (sin validación cruzada ni archivos)."""
    nombre = nombre or MODELO_POR_DEFECTO
    frases, etiquetas = cargar_frases(CSV_ENTRENAMIENTO)
    pipeline = construir_pipeline(nombre).fit(frases, etiquetas)
    return Clasificador(pipeline, nombre, len(frases), datetime.now().isoformat(timespec="seconds"), "memoria")


def guardar_modelo(clasificador: Clasificador, ruta: Path = RUTA_MODELO):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": clasificador.pipeline, "nombre": clasificador.nombre,
        "frases_entrenamiento": clasificador.frases_entrenamiento, "entrenado_en": clasificador.entrenado_en,
        "umbral_confianza": clasificador.umbral, "version_sklearn": sklearn.__version__,
    }, ruta, compress=3)


def cargar_modelo() -> Clasificador | None:
    """Carga el modelo guardado; None si no existe, está dañado o es de otra versión de scikit-learn."""
    try:
        paquete = joblib.load(RUTA_MODELO)
        if paquete["version_sklearn"] != sklearn.__version__:
            return None
        return Clasificador(paquete["pipeline"], paquete["nombre"], paquete["frases_entrenamiento"],
                            paquete["entrenado_en"], "archivo", paquete.get("umbral_confianza", UMBRAL_CONFIANZA))
    except Exception as e:  # archivo ausente o ilegible: se entrena en memoria
        print(f"AVISO: no se pudo cargar {RUTA_MODELO.name} ({type(e).__name__}); se entrena en memoria.")
        return None


_modelo: Clasificador | None = None
_candado = threading.Lock()


def obtener_clasificador() -> Clasificador:
    """El clasificador de la aplicación, creado la primera vez que se pide."""
    global _modelo
    with _candado:
        if _modelo is None:
            _modelo = cargar_modelo() or entrenar_en_memoria()
        return _modelo


def clasificar(texto: str) -> dict:
    return obtener_clasificador().clasificar(texto)
