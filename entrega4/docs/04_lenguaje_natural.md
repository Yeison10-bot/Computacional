# Etapa 4 — Lenguaje natural: asistente de voz

## 1. Objetivo

Permitir consultar el inventario en español, hablando o escribiendo, y recibir la
respuesta por voz. Ejemplos: "¿cuántas latas hay?", "¿cuánto vendimos hoy?",
"¿qué productos hay que reponer?".

El componente de inteligencia artificial de este corte es un **clasificador de intenciones
entrenado** con frases propias (TF-IDF más un modelo lineal, en la línea del trabajo con
Naive Bayes y SVM de la entrega anterior). No es un conjunto de reglas con palabras clave:
la intención se aprende de ejemplos y se evalúa con frases que el modelo no vio.

## 2. Flujo completo

```mermaid
flowchart LR
    VOZ["Voz del usuario"] -->|"Web Speech API<br/>(SpeechRecognition)"| TXT["Texto"]
    TXT -->|"POST /api/asistente/preguntar"| NORM["Normalización"]
    NORM --> CLF["Clasificador<br/>de intención"]
    NORM --> ENT["Entidades<br/>producto y periodo"]
    CLF --> CONS["Consulta a<br/>PostgreSQL"]
    ENT --> CONS
    CONS --> RESP["Redacción de la<br/>respuesta"]
    RESP -->|"JSON"| SINT["Síntesis de voz<br/>(SpeechSynthesis)"]
    SINT --> OIDO["Respuesta hablada"]
```

| Paso | Dónde ocurre | Qué hace |
|---|---|---|
| Voz → texto | Navegador | `SpeechRecognition` (Web Speech API) transcribe lo que se dice |
| Texto → intención | Backend (`lenguaje/clasificador.py`) | Clasifica la pregunta; si la confianza es baja, la intención es `desconocida` |
| Texto → entidades | Backend (`lenguaje/entidades.py`) | Detecta el producto y el periodo mencionados |
| Consulta | Backend (`lenguaje/consultas.py`) | Lee de la base solo lo que la intención necesita (solo lectura) |
| Respuesta | Backend (`lenguaje/respuestas.py`) | Redacta un texto listo para ser hablado |
| Texto → voz | Navegador | `SpeechSynthesis` lee la respuesta en voz alta |

El texto se normaliza antes de clasificar y de buscar entidades (`lenguaje/texto.py`):
minúsculas, sin tildes ni signos de puntuación, `ñ` como `n`, separador de miles
eliminado (`3.500` → `3500`) y números escritos con letras convertidos a dígitos
(`siete días` → `7 dias`). Así el resultado no depende de si el reconocedor de voz
puso o no tildes y puntuación.

## 3. Intenciones

Las claves son fijas porque la interfaz las usa.

| Clave | Qué responde | Ejemplos |
|---|---|---|
| `existencias` | Unidades en vitrina de un producto o de todos | "¿Cuántas latas hay?", "¿Qué existencias tengo?" |
| `ventas` | Unidades e ingresos vendidos en un periodo | "¿Cuánto vendimos hoy?", "¿Cuántas botellas se vendieron esta semana?" |
| `mas_vendido` | Producto con más unidades vendidas en un periodo | "¿Cuál es el producto más vendido?", "¿Qué se vendió más ayer?" |
| `stock_bajo` | Productos con existencias en o por debajo del stock mínimo | "¿Qué productos tienen stock bajo?", "¿Qué hay que reponer?" |
| `precio` | Precio de un producto o lista de precios | "¿Cuánto cuesta el café?", "Dime los precios." |
| `ultimo_movimiento` | Último retiro, reposición o ajuste registrado | "¿Cuál fue el último movimiento?", "¿Qué acaba de pasar?" |
| `saludo` | Saludo y presentación del asistente | "Hola", "Buenos días" |
| `ayuda` | Qué puede hacer el asistente | "¿Qué puedes hacer?", "Necesito ayuda" |
| `agradecimiento` | Cierre cortés | "Gracias", "Muchas gracias" |
| `desconocida` | Pregunta fuera de lo que el asistente sabe: responde con ejemplos de lo que sí puede contestar | "¿Cuál es la capital de Japón?" |

`stock_bajo` usa el mismo criterio que la interfaz: existencias **menores o iguales** al
stock mínimo del producto.

## 4. Entidades

**Producto.** Se identifica por sinónimos de cada categoría del detector y por las
palabras del nombre que tenga el producto en el catálogo (que el usuario puede editar).
Tolera errores de escritura y de reconocimiento con `difflib` (por ejemplo "gasosa",
"cafee", "botelas"). Si la pregunta nombra dos productos distintos, no se elige ninguno
y la respuesta cubre todos.

| Categoría | Sinónimos |
|---|---|
| `botella` | agua, jugo, botella |
| `lata` | lata, gaseosa, coca, cola, refresco, soda |
| `vaso` | café, tinto, vaso, capuchino |
| `paquete` | paquete, snack, papas, galletas, pasabocas |
| `fruta` | fruta, manzana, banano, naranja, plátano |

**Periodo.** `hoy` (1 día), `ayer` (1 día), `semana` (7 días), `mes` (30 días) y `total`
(sin límite de fecha). En `ventas` y `mas_vendido`, si no se menciona ninguno, se usa
`hoy`. Los días se cuentan igual que en la página de Estadísticas (los últimos N días
incluyen hoy), por lo que las cifras coinciden. Se reconocen expresiones como "esta semana",
"últimos siete días", "este mes", "en total", "histórico" o "desde siempre".

## 5. Dataset de frases

Archivos en `backend/app/lenguaje/datos/`, con el formato `intencion,frase`:

| Archivo | Frases | Uso |
|---|---|---|
| `frases_entrenamiento.csv` | 319 (31 a 33 por intención y 35 de `desconocida`) | Entrenar y comparar modelos con validación cruzada |
| `frases_prueba.csv` | 100 (10 por cada una de las 10 clases) | Medir la generalización: frases con otra redacción, ninguna copiada del entrenamiento |

Las frases están en español colombiano e incluyen variantes habituales del reconocimiento
de voz: sin tildes, sin signos de puntuación y con sinónimos de producto. La clase
`desconocida` del entrenamiento reúne preguntas fuera de tema ("¿qué hora es?", "cuéntame
un chiste") y funciona como clase de rechazo; el umbral de confianza actúa además como
segunda protección. Una prueba automática verifica que ninguna frase de prueba aparezca en
el entrenamiento.

## 6. Modelo y resultados

### 6.1 Representación y modelos comparados

Cada frase se normaliza y se convierte en un vector TF-IDF que une dos vistas:

- palabras sueltas y pares de palabras (n-gramas de 1 a 2);
- n-gramas de caracteres de 2 a 5 dentro de cada palabra (`char_wb`), que ayudan con las
  frases cortas y con las palabras mal escritas o mal reconocidas.

Se compararon tres clasificadores sobre el mismo vector, con validación cruzada
estratificada de 5 pliegues sobre las frases de entrenamiento:

| Modelo | Exactitud (CV) | F1 macro (CV) | Desviación del F1 | Log loss (CV) |
|---|---|---|---|---|
| Naive Bayes multinomial | 0,8715 | 0,8654 | 0,0619 | 0,563 |
| **Regresión logística** | 0,8654 | 0,8636 | 0,0698 | **0,443** |
| SVM lineal (calibrado) | 0,8560 | 0,8552 | 0,0698 | 0,556 |

Las diferencias de F1 entre los tres son menores que la desviación entre pliegues, es
decir, hay un empate técnico. La regla de elección (`entrenar.py`) es: entre los modelos
cuyo F1 macro está dentro de una desviación estándar del mejor, se elige el de menor
*log loss*, porque es el que entrega probabilidades más confiables y esa probabilidad es la
confianza que usa el umbral. El modelo elegido es la **regresión logística**
(C = 30). Naive Bayes tiende a dar confianzas cercanas a 1 incluso en frases ajenas; el SVM
necesita calibración adicional para producir probabilidades.

### 6.2 Resultados en el conjunto de prueba

Con el umbral de 0,45 (elegido con validación cruzada, sección 7), sobre 100 frases nunca vistas:

- **Exactitud: 0,92**
- **F1 macro: 0,9222**

| Intención | Precisión | Recall | F1 | Soporte |
|---|---|---|---|---|
| existencias | 1,00 | 0,90 | 0,95 | 10 |
| ventas | 0,77 | 1,00 | 0,87 | 10 |
| mas_vendido | 1,00 | 0,90 | 0,95 | 10 |
| stock_bajo | 1,00 | 0,90 | 0,95 | 10 |
| precio | 1,00 | 0,90 | 0,95 | 10 |
| ultimo_movimiento | 1,00 | 0,90 | 0,95 | 10 |
| saludo | 1,00 | 0,80 | 0,89 | 10 |
| ayuda | 0,77 | 1,00 | 0,87 | 10 |
| agradecimiento | 1,00 | 1,00 | 1,00 | 10 |
| desconocida | 0,82 | 0,90 | 0,86 | 10 |

Matriz de confusión (filas: intención real; columnas: intención predicha). Imagen:
`docs/evidencias/matriz_confusion_intenciones.png`.

![Matriz de confusión](evidencias/matriz_confusion_intenciones.png)

Los errores son pocos y de tipo semántico: tres frases sobre precio, último movimiento y
producto más vendido se clasificaron como `ventas` (comparten vocabulario como "vende" o
"ventas"), dos saludos coloquiales ("qué onda", "cómo amaneció") se clasificaron como `ayuda`, una frase fuera
de tema ("me puedes decir la hora exacta") también como `ayuda` y dos frases válidas quedaron como
`desconocida` por su baja confianza. Con 10 frases por clase,
una frase equivale a 10 puntos porcentuales de recall en su clase: las cifras son indicativas, no
definitivas.

## 7. Umbral de confianza

La confianza es la probabilidad que el modelo asigna a la intención más probable. Si es
menor que **0,45**, la intención se declara `desconocida` y la respuesta lista lo que sí se
puede preguntar. En ese caso, `confianza` conserva la probabilidad de la mejor
alternativa, y `alternativas` muestra las tres intenciones más probables.

El valor se elige **solo con los datos de entrenamiento**, nunca con el conjunto de prueba.
`entrenar.py` calcula, con la misma validación cruzada estratificada de 5 pliegues, la
probabilidad "fuera de pliegue" de cada frase de entrenamiento (el modelo no la vio al
calcularla), aplica la misma regla que usa la aplicación (confianza menor que el umbral ->
`desconocida`) y recorre la rejilla de umbrales. Se elige el de mayor F1 macro; si dos empatan,
el más pequeño. El resultado queda guardado junto al modelo (`intenciones.joblib`) y en
`metricas.json` (`modelo.umbral_confianza` y `barrido_umbral_cv`), y es el que usa el asistente
en ejecución (`GET /api/asistente/modelo` lo informa). El conjunto de prueba se evalúa una sola
vez, con el umbral ya fijado.

Barrido en validación cruzada (319 frases de entrenamiento):

| Umbral | 0,25 | 0,30 | 0,35 | 0,40 | **0,45** | 0,50 | 0,55 | 0,60 | 0,70 |
|---|---|---|---|---|---|---|---|---|---|
| Exactitud | 0,868 | 0,862 | 0,865 | 0,875 | **0,878** | 0,862 | 0,843 | 0,821 | 0,756 |
| F1 macro | 0,868 | 0,864 | 0,869 | 0,880 | **0,885** | 0,875 | 0,863 | 0,847 | 0,796 |

El máximo de F1 macro está en **0,45**, que coincide con el valor usado antes de separar la
selección. Con umbrales bajos el modelo responde casi siempre, aunque sea con poca seguridad;
con umbrales altos descarta preguntas válidas como `desconocida`, y el rendimiento cae por
encima de 0,50. Como el umbral no se ajustó con las frases de prueba, la exactitud de 0,92 de
la sección 6.2 no está sesgada por esa elección (sigue siendo una estimación con solo 100 frases).
Si el modelo se entrena en memoria (sin el archivo guardado ni el barrido), se usa 0,45 como valor de respaldo.

## 8. Respuestas habladas

Las respuestas se construyen con funciones puras (`respuestas.py`) que reciben datos simples
y no tocan la base, por lo que se prueban sin base de datos. Reglas para que suenen bien:

- Precios con la palabra "pesos": "3.500 pesos", no "$3.500"; "1 unidad", "3 unidades".
- Sin símbolos: el nombre del catálogo se adapta ("Agua / jugo embotellado" se dice "Agua o
  jugo embotellado").
- Sin producto, `existencias` y `precio` listan todos los productos activos.
- Tiempos relativos: "hace 5 minutos", "hace 2 horas".

Ejemplo: "Hoy se vendieron 2 unidades, por 6.000 pesos."

## 9. API

Ambas rutas exigen sesión, igual que el resto de `/api/*` (middleware de `auth.py`).

`POST /api/asistente/preguntar` con `{"texto": "..."}` (1 a 300 caracteres) responde:

```json
{
  "texto": "cuántas latas hay",
  "intencion": "existencias",
  "confianza": 0.9838,
  "alternativas": [{"intencion": "existencias", "confianza": 0.9838},
                   {"intencion": "ventas", "confianza": 0.008},
                   {"intencion": "stock_bajo", "confianza": 0.002}],
  "entidades": {
    "producto": {"id": 2, "nombre": "Gaseosa en lata", "categoria": "lata"},
    "periodo": null
  },
  "respuesta": "De Gaseosa en lata hay 1 unidad en la vitrina."
}
```

`GET /api/asistente/modelo` devuelve las intenciones con ejemplos, los datos del modelo
(nombre, cantidad de frases, umbral, fecha de entrenamiento) y las métricas guardadas
(comparación de modelos y resultados de prueba con la matriz de confusión).

## 10. Tecnología de voz en el navegador

La conversión de voz a texto y de texto a voz la hace el navegador con la **Web Speech API**;
el backend solo recibe texto.

| Requisito | Detalle |
|---|---|
| Navegador | Chrome o Edge. Firefox no ofrece reconocimiento de voz |
| Internet | Chrome y Edge envían el audio a un servicio en la nube para transcribirlo |
| Contexto seguro | Solo funciona en `localhost` o con HTTPS; en una dirección `http://` de la red local el micrófono no se habilita |
| Permisos | El navegador pide permiso para usar el micrófono |
| Alternativa | Escribir la pregunta en la caja de texto equivale a hablarla |

## 11. Reproducir el entrenamiento y las pruebas

Desde la raíz del proyecto:

```powershell
# Entrenar, comparar modelos, evaluar y guardar modelo, métricas y matriz de confusión
.\.venv\Scripts\python.exe -m backend.app.lenguaje.entrenar

# Pruebas automáticas (requiere pip install pytest)
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

Archivos generados: `backend/app/lenguaje/modelo/intenciones.joblib` (unos 190 KB),
`backend/app/lenguaje/modelo/metricas.json` y `docs/evidencias/matriz_confusion_intenciones.png`.
En ejecución, la API carga el modelo la primera vez que se usa; si el archivo falta, está
dañado o fue creado con otra versión de scikit-learn, lo entrena en memoria con el CSV y sigue
funcionando. Versiones fijadas en `requirements-lock.txt`: scikit-learn 1.9.1, SciPy 1.17.1,
joblib 1.6.0, narwhals 2.29.0 y threadpoolctl 3.8.0.

## 12. Limitaciones

- El vocabulario es el de unas 320 frases: expresiones muy distintas o jerga local pueden
  clasificarse mal o caer en `desconocida`.
- Solo se entiende **una pregunta por frase** y un producto a la vez; "agua y gaseosa" se trata
  como pregunta sobre todos los productos.
- Los periodos son los cinco fijos; no se interpretan fechas ni rangos como "del 3 al 10".
- El asistente solo **consulta**: no registra ventas, no repone ni cambia precios.
- El conjunto de prueba es pequeño (100 frases) y lo redactó el mismo equipo que el
  entrenamiento, por lo que la exactitud real con otras personas puede ser menor.
- La calidad de la transcripción depende del navegador, del micrófono y del ruido ambiente.
