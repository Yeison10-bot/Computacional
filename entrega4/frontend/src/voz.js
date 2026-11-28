// Voz del navegador (Web Speech API): reconocimiento de voz para escuchar y síntesis
// de voz para hablar. No necesita librerías ni claves; el reconocimiento funciona
// en Chrome y Edge, y la síntesis en casi todos los navegadores.
// El micrófono solo está disponible en localhost o en una página con HTTPS.

const ClaseReconocimiento = typeof window !== "undefined"
  ? window.SpeechRecognition || window.webkitSpeechRecognition
  : undefined;

export const reconocimientoDisponible = () => Boolean(ClaseReconocimiento);
export const sintesisDisponible = () => typeof window !== "undefined" && "speechSynthesis" in window;

const IDIOMA = "es-CO";

const ERRORES = {
  "not-allowed": "No hay permiso para usar el micrófono. Permítelo en el candado de la barra de direcciones.",
  "service-not-allowed": "El navegador no permite el reconocimiento de voz en esta página.",
  "no-speech": "No se escuchó nada. Pulsa el micrófono e intenta de nuevo.",
  "audio-capture": "No se encontró un micrófono conectado.",
  network: "El reconocimiento de voz necesita conexión a internet.",
};

// ---------------------------------------------------------------- Preferencias

const CLAVE_VOZ_ACTIVA = "asistente_voz_activa";
const CLAVE_ANUNCIOS = "vitrina_anunciar";

function leerPreferencia(clave, porDefecto) {
  try {
    const valor = localStorage.getItem(clave);
    return valor === null ? porDefecto : valor === "1";
  } catch {
    return porDefecto;
  }
}

function guardarPreferencia(clave, valor) {
  try {
    localStorage.setItem(clave, valor ? "1" : "0");
  } catch {
    /* almacenamiento bloqueado: la preferencia solo dura en esta visita */
  }
}

export const leerVozActiva = () => leerPreferencia(CLAVE_VOZ_ACTIVA, true);
export const guardarVozActiva = (v) => guardarPreferencia(CLAVE_VOZ_ACTIVA, v);
export const leerAnuncios = () => leerPreferencia(CLAVE_ANUNCIOS, false);
export const guardarAnuncios = (v) => guardarPreferencia(CLAVE_ANUNCIOS, v);

// ---------------------------------------------------------------- Reconocimiento

/**
 * Escucha una sola frase. Devuelve { detener } para cortar la escucha.
 * alParcial(texto): transcripción provisional mientras la persona habla.
 * alFinal(texto): frase completa (puede no llamarse si no se entendió nada).
 * alError(mensaje): mensaje en español listo para mostrar.
 * alTerminar(): siempre se llama una vez al cerrar la escucha.
 */
export function escuchar({ alParcial, alFinal, alError, alTerminar }) {
  if (!ClaseReconocimiento) {
    alError?.("Este navegador no reconoce voz. Usa Chrome o Edge, o escribe tu pregunta.");
    alTerminar?.();
    return { detener() {} };
  }
  const rec = new ClaseReconocimiento();
  rec.lang = IDIOMA;
  rec.interimResults = true;
  rec.continuous = false; // una frase por pulsación
  rec.maxAlternatives = 1;

  let textoFinal = "";
  let huboError = false;

  rec.onresult = (e) => {
    let provisional = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) textoFinal += r[0].transcript;
      else provisional += r[0].transcript;
    }
    alParcial?.((textoFinal + provisional).trim());
  };
  rec.onerror = (e) => {
    // "aborted" ocurre al cortar la escucha a propósito; no es un fallo.
    if (e.error === "aborted") return;
    huboError = true;
    alError?.(ERRORES[e.error] ?? `No se pudo reconocer la voz (${e.error}).`);
  };
  rec.onend = () => {
    if (!huboError && textoFinal.trim()) alFinal?.(textoFinal.trim());
    alTerminar?.();
  };

  try {
    rec.start();
  } catch {
    // start() falla si ya había una escucha en curso.
    alError?.("No se pudo iniciar el micrófono. Intenta de nuevo.");
    alTerminar?.();
  }
  return { detener: () => { try { rec.stop(); } catch { /* ya estaba detenido */ } } };
}

// ---------------------------------------------------------------- Síntesis

let voces = [];
let vocesListas = null;

// Las voces se cargan de forma asíncrona en algunos navegadores (Chrome).
function cargarVoces() {
  if (!sintesisDisponible()) return Promise.resolve([]);
  if (voces.length) return Promise.resolve(voces);
  if (!vocesListas) {
    vocesListas = new Promise((resolver) => {
      const leer = () => {
        voces = window.speechSynthesis.getVoices();
        return voces.length > 0;
      };
      if (leer()) return resolver(voces);
      const alCambiar = () => { if (leer()) { window.speechSynthesis.removeEventListener("voiceschanged", alCambiar); resolver(voces); } };
      window.speechSynthesis.addEventListener("voiceschanged", alCambiar);
      // Si el navegador no tiene voces, se habla con la predeterminada.
      setTimeout(() => { leer(); resolver(voces); }, 1500);
    }).finally(() => { vocesListas = null; });
  }
  return vocesListas;
}

// Prefiere es-CO, luego es-MX/es-US/es-419, luego cualquier es-*; a igualdad, las voces "Natural" o "Google".
function puntaje(voz) {
  const lang = voz.lang.replace("_", "-").toLowerCase();
  if (!lang.startsWith("es")) return -1;
  let p = { "es-co": 40, "es-mx": 30, "es-us": 30, "es-419": 30 }[lang] ?? 10;
  if (/natural/i.test(voz.name)) p += 6;
  else if (/google/i.test(voz.name)) p += 3;
  return p;
}

function elegirVoz(lista) {
  return lista.map((v) => [v, puntaje(v)]).filter(([, p]) => p >= 0).sort((a, b) => b[1] - a[1])[0]?.[0] ?? null;
}

export function callar() {
  if (sintesisDisponible()) window.speechSynthesis.cancel();
}

/** Dice el texto en voz alta, cortando lo que se estuviera diciendo. */
export async function hablar(texto) {
  if (!sintesisDisponible() || !texto) return;
  const lista = await cargarVoces();
  callar();
  const frase = new SpeechSynthesisUtterance(texto);
  frase.lang = IDIOMA;
  const voz = elegirVoz(lista);
  if (voz) { frase.voice = voz; frase.lang = voz.lang; }
  window.speechSynthesis.speak(frase);
}
