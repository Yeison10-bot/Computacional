// Funciones para hablar con la API de FastAPI. Todas las rutas son relativas:
// en desarrollo Vite las reenvía al backend (ver vite.config.js).

async function pedir(metodo, ruta, cuerpo) {
  const opciones = { method: metodo, headers: {} };
  if (cuerpo !== undefined) {
    opciones.headers["Content-Type"] = "application/json";
    opciones.body = JSON.stringify(cuerpo);
  }
  const r = await fetch(ruta, opciones);
  if (!r.ok) {
    // Sesión vencida: la aplicación vuelve a la pantalla de ingreso.
    if (r.status === 401 && !ruta.startsWith("/api/auth/")) window.dispatchEvent(new Event("sesion-vencida"));
    const error = new Error(await mensajeDeError(r));
    error.estado = r.status;
    throw error;
  }
  return r.status === 204 ? null : r.json();
}

async function mensajeDeError(respuesta) {
  try {
    const { detail } = await respuesta.json();
    if (typeof detail === "string") return detail;
    // Errores de validación de FastAPI: lista de {loc, msg}
    if (Array.isArray(detail)) return detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join("; ");
  } catch {
    /* la respuesta no era JSON */
  }
  return `Error ${respuesta.status} en el servidor`;
}

// Petición con cuerpo multipart (subida de audio). Devuelve el JSON de la respuesta.
// mensajes: textos propios para ciertos códigos de estado (por ejemplo 413).
async function enviarFormulario(ruta, campos, mensajes = {}) {
  const datos = new FormData();
  for (const [k, v] of Object.entries(campos)) {
    if (v === undefined || v === null) continue;
    if (v instanceof Blob) datos.append(k, v, nombreDeAudio(v));
    else datos.append(k, v);
  }
  const r = await fetch(ruta, { method: "POST", body: datos });
  if (!r.ok) {
    if (r.status === 401) window.dispatchEvent(new Event("sesion-vencida"));
    const error = new Error(mensajes[r.status] ?? (await mensajeDeError(r)));
    error.estado = r.status;
    throw error;
  }
  return r.json();
}

// El backend decodifica el audio por su contenido; la extensión solo ayuda a identificarlo.
function nombreDeAudio(blob) {
  const tipo = blob.type || "";
  const extension = tipo.includes("webm") ? "webm" : tipo.includes("ogg") ? "ogg" : tipo.includes("mp4") ? "m4a" : tipo.includes("wav") ? "wav" : "audio";
  return `grabacion.${extension}`;
}

const consulta = (params) => {
  const limpio = Object.fromEntries(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ""));
  const texto = new URLSearchParams(limpio).toString();
  return texto ? `?${texto}` : "";
};

export const api = {
  yo: () => pedir("GET", "/api/auth/yo"),
  login: (usuario, clave) => pedir("POST", "/api/auth/login", { usuario, clave }),
  salir: () => pedir("POST", "/api/auth/salir"),

  productos: () => pedir("GET", "/api/productos"),
  actualizarProducto: (id, datos) => pedir("PATCH", `/api/productos/${id}`, datos),
  crearProducto: (datos) => pedir("POST", "/api/productos", datos),
  borrarProducto: (id, forzar) => pedir("DELETE", `/api/productos/${id}${forzar ? "?forzar=true" : ""}`),

  sesiones: () => pedir("GET", "/api/sesiones"),
  sesion: (id) => pedir("GET", `/api/sesiones/${id}`),
  crearSesion: (datos) => pedir("POST", "/api/sesiones", datos),
  borrarSesion: (id) => pedir("DELETE", `/api/sesiones/${id}`),

  archivos: (sesionId) => pedir("GET", `/api/sesiones/${sesionId}/archivos`),
  reextraer: (id, params) => pedir("POST", `/api/archivos/${id}/extraer${consulta(params)}`),
  borrarArchivo: (id) => pedir("DELETE", `/api/archivos/${id}`),

  imagenes: (params) => pedir("GET", `/api/imagenes${consulta(params)}`),
  imagen: (id) => pedir("GET", `/api/imagenes/${id}`),
  sugerencias: (id) => pedir("GET", `/api/imagenes/${id}/sugerencias`),
  siguientePendiente: (sesionId) => pedir("GET", `/api/imagenes/siguiente-pendiente${consulta({ sesion_id: sesionId })}`),
  guardarAnotaciones: (id, anotaciones, estado) =>
    pedir("PUT", `/api/imagenes/${id}/anotaciones`, { anotaciones, estado }),
  borrarImagen: (id) => pedir("DELETE", `/api/imagenes/${id}`),

  resumenDataset: () => pedir("GET", "/api/dataset/resumen"),
  exportarDataset: (params) => pedir("POST", "/api/dataset/exportar", params),

  entrenamientos: () => pedir("GET", "/api/entrenamiento"),
  entrenamiento: (id) => pedir("GET", `/api/entrenamiento/${id}`),
  requisitosEntrenamiento: () => pedir("GET", "/api/entrenamiento/requisitos"),
  iniciarEntrenamiento: (params) => pedir("POST", "/api/entrenamiento/iniciar", params),
  detenerEntrenamiento: () => pedir("POST", "/api/entrenamiento/detener"),

  estadisticas: (dias) => pedir("GET", `/api/estadisticas${consulta({ dias })}`),
  reiniciarDatos: () => pedir("POST", "/api/inventario/reiniciar", { confirmacion: "REINICIAR" }),

  salud: () => pedir("GET", "/api/salud"),
  panel: () => pedir("GET", "/api/panel"),
  modelo: () => pedir("GET", "/api/vision/modelo"),
  movimientos: (params) => pedir("GET", `/api/movimientos${consulta(params)}`),
  sincronizar: (evidencia, modo) => pedir("POST", "/api/inventario/sincronizar", { evidencia, modo }),
  monitor: () => pedir("GET", "/api/monitor/estado"),

  // Asistente de voz: el texto reconocido se envía al clasificador de intenciones del backend.
  preguntarAsistente: (texto) => pedir("POST", "/api/asistente/preguntar", { texto }),
  modeloAsistente: () => pedir("GET", "/api/asistente/modelo"),

  // Voz local: reconocimiento, síntesis y modelos en el backend (nada sale a internet).
  modelosVoz: () => pedir("GET", "/api/voz/modelos"),
  transcribirAudio: (audio, modelo) =>
    enviarFormulario("/api/voz/transcribir", { audio, modelo }, {
      413: "El audio es demasiado largo o pesado (máximo 30 segundos). Haz una pregunta más corta.",
      400: "No se pudo leer el audio grabado. Intenta de nuevo.",
    }),
  // Devuelve { audio: Blob, modelo, tiempo_s }.
  sintetizarVoz: async (texto) => {
    const r = await fetch("/api/voz/sintetizar", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ texto }),
    });
    if (!r.ok) {
      if (r.status === 401) window.dispatchEvent(new Event("sesion-vencida"));
      throw new Error(await mensajeDeError(r));
    }
    return { audio: await r.blob(), modelo: r.headers.get("X-Modelo"), tiempo_s: Number(r.headers.get("X-Tiempo-S")) || null };
  },

  // Dataset de voz: frases que el usuario graba para evaluar el reconocimiento.
  frasesGrabacion: (hablante, conjunto) => pedir("GET", `/api/voz/grabaciones/frases${consulta({ hablante, conjunto })}`),
  subirGrabacion: (audio, hablante, fraseId, conjunto) =>
    enviarFormulario("/api/voz/grabaciones", { audio, hablante, frase_id: fraseId, conjunto }, {
      413: "La grabación es demasiado larga o pesada. Grábala de nuevo, más corta.",
      400: "No se pudo leer el audio grabado. Intenta de nuevo.",
    }),
  urlGrabacion: (hablante, fraseId) =>
    `/api/voz/grabaciones/audio/${encodeURIComponent(hablante)}/${encodeURIComponent(fraseId)}`,
  borrarGrabacion: (hablante, fraseId) =>
    pedir("DELETE", `/api/voz/grabaciones/${encodeURIComponent(hablante)}/${encodeURIComponent(fraseId)}`),

  iniciarMonitor: (fuente) => pedir("POST", "/api/monitor/iniciar", { fuente }),
  detenerMonitor: () => pedir("POST", "/api/monitor/detener"),
  camaras: () => pedir("GET", "/api/monitor/camaras"),
  ajustarMonitor: (cambios) => pedir("PATCH", "/api/monitor/parametros", cambios),
  contarFoto: async (archivo) => {
    const datos = new FormData();
    datos.append("foto", archivo);
    const r = await fetch("/api/inventario/conteo", { method: "POST", body: datos });
    if (!r.ok) throw new Error(await mensajeDeError(r));
    return r.json();
  },
};

// Sube un archivo con XMLHttpRequest (fetch no informa el progreso de subida).
export function subirArchivo(sesionId, archivo, alProgresar) {
  return subirFormulario(`/api/sesiones/${sesionId}/archivos`, { archivos: archivo }, alProgresar);
}

// Sube varias fotos o videos en una sola petición (campo repetido «archivos»), en el orden dado.
export const subirArchivos = (sesionId, archivos, alProgresar) =>
  subirFormulario(`/api/sesiones/${sesionId}/archivos`, { archivos }, alProgresar);

function subirFormulario(ruta, campos, alProgresar) {
  return new Promise((resolver, rechazar) => {
    const datos = new FormData();
    for (const [k, v] of Object.entries(campos)) {
      if (Array.isArray(v)) v.forEach((x) => datos.append(k, x));
      else datos.append(k, v);
    }
    const xhr = new XMLHttpRequest();
    xhr.open("POST", ruta);
    xhr.upload.onprogress = (e) => e.lengthComputable && alProgresar(e.loaded / e.total);
    xhr.onload = () => {
      let cuerpo = null;
      try {
        cuerpo = JSON.parse(xhr.responseText);
      } catch {
        /* sin cuerpo JSON */
      }
      if (xhr.status >= 200 && xhr.status < 300) return resolver(cuerpo);
      if (xhr.status === 401) window.dispatchEvent(new Event("sesion-vencida"));
      if (xhr.status === 413) {
        return rechazar(new Error("El archivo pesa más de 100 MB (límite de Cloudflare): graba videos más cortos (≈ 1 minuto)."));
      }
      rechazar(new Error(cuerpo?.detail ?? `Error ${xhr.status}`));
    };
    xhr.onerror = () => rechazar(new Error("No se pudo conectar con el servidor"));
    xhr.send(datos);
  });
}

export const pesos = new Intl.NumberFormat("es-CO", { style: "currency", currency: "COP", maximumFractionDigits: 0 });

export function tamano(bytes) {
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(0)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

// Un color por clase, el mismo en toda la interfaz (índice = clase_id). Son
// variables CSS (ver estilos.css) con un tono para modo claro y otro para oscuro,
// tomados de una paleta validada para daltonismo. Como en modo claro tres de
// ellos tienen poco contraste, el color nunca va solo: siempre con el nombre.
// Hasta 8 productos: un color fijo por clase (paleta validada para daltonismo en estilos.css).
export const COLORES_CLASE = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => `var(--clase-${i})`);

export const fechaHora = new Intl.DateTimeFormat("es-CO", { dateStyle: "medium", timeStyle: "short" });
export const hora = new Intl.DateTimeFormat("es-CO", { timeStyle: "short" });

export function haceCuanto(fecha) {
  if (!fecha) return "nunca";
  const s = (Date.now() - new Date(fecha).getTime()) / 1000;
  if (s < 60) return "hace un momento";
  if (s < 3600) return `hace ${Math.floor(s / 60)} min`;
  if (s < 86400) return `hace ${Math.floor(s / 3600)} h`;
  return fechaHora.format(new Date(fecha));
}

// Fases del monitoreo continuo (backend/app/monitor.py).
export const FASES = {
  detenido: { texto: "Detenido", descripcion: "La cámara no se está analizando." },
  cargando: { texto: "Cargando modelo", descripcion: "Cargando YOLO en la GPU; tarda unos segundos solo la primera vez." },
  iniciando: { texto: "Iniciando", descripcion: "Llenando la ventana de fotogramas y esperando que la escena esté quieta para el conteo inicial." },
  estable: { texto: "Estable", descripcion: "Lo que se ve coincide con el inventario." },
  movimiento: { texto: "Movimiento", descripcion: "Hay movimiento (una mano): no se confirma ningún cambio hasta que la escena se quede quieta." },
  confirmando: { texto: "Confirmando", descripcion: "Un conteo cambió con la escena quieta; si se mantiene el tiempo de confirmación se registra la venta o reposición." },
  finalizado: { texto: "Finalizado", descripcion: "Terminó el video de prueba." },
  error: { texto: "Error", descripcion: "El monitoreo se detuvo por un error." },
};

export const TIPOS_MOVIMIENTO = {
  venta: { texto: "Venta", clase: "venta" },
  reposicion: { texto: "Reposición", clase: "reposicion" },
  ajuste: { texto: "Ajuste", clase: "ajuste" },
};
