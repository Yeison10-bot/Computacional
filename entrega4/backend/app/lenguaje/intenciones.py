"""Catálogo de intenciones que entiende el asistente.

Las claves son fijas: el frontend las usa. `desconocida` no se entrena; se asigna cuando
la confianza del clasificador queda por debajo del umbral.
"""

DESCONOCIDA = "desconocida"

INTENCIONES = [
    {"clave": "existencias", "descripcion": "Cuántas unidades hay en la vitrina, de un producto o de todos.",
     "ejemplos": ["¿Cuántas avenas hay?", "¿Cuántas galletas cuca quedan?", "¿Qué existencias tengo?"]},
    {"clave": "ventas", "descripcion": "Unidades e ingresos vendidos en un periodo (hoy, ayer, semana, mes o total).",
     "ejemplos": ["¿Cuánto vendimos hoy?", "¿Cuántas leches se vendieron esta semana?", "¿Cuánto se vendió ayer?"]},
    {"clave": "mas_vendido", "descripcion": "Producto con más unidades vendidas en un periodo.",
     "ejemplos": ["¿Cuál es el producto más vendido?", "¿Qué se vendió más ayer?", "¿Cuál es el más vendido del mes?"]},
    {"clave": "stock_bajo", "descripcion": "Productos que están en o por debajo de su stock mínimo.",
     "ejemplos": ["¿Qué productos tienen stock bajo?", "¿Qué hay que reponer?", "¿Qué se está acabando?"]},
    {"clave": "precio", "descripcion": "Precio de un producto o lista de precios del catálogo.",
     "ejemplos": ["¿Cuánto cuesta la leche?", "¿A cuánto está la galleta crakeña?", "Dime los precios."]},
    {"clave": "ultimo_movimiento", "descripcion": "Último retiro, reposición o ajuste registrado.",
     "ejemplos": ["¿Cuál fue el último movimiento?", "¿Cuál fue la última venta?", "¿Qué acaba de pasar?"]},
    {"clave": "saludo", "descripcion": "Saludo al asistente.",
     "ejemplos": ["Hola", "Buenos días", "Buenas tardes"]},
    {"clave": "ayuda", "descripcion": "Qué puede hacer el asistente y cómo usarlo.",
     "ejemplos": ["¿Qué puedes hacer?", "Necesito ayuda", "¿Qué te puedo preguntar?"]},
    {"clave": "agradecimiento", "descripcion": "Agradecimiento al asistente.",
     "ejemplos": ["Gracias", "Muchas gracias", "Te lo agradezco"]},
]

CLAVES = [i["clave"] for i in INTENCIONES]
