// Voz local: el navegador solo graba el micrófono y reproduce audio. El reconocimiento
// de voz (ASR) y la síntesis (TTS) los hacen modelos que corren en el backend, así que
// ningún audio sale a servicios en la nube.
// El micrófono solo está disponible en localhost o en una página con HTTPS.

import { api } from "./api.js";

export const DURACION_MAXIMA_S = 15; // tope de una grabación; al llegar se detiene sola

export const grabacionDisponible = () =>
  typeof navigator !== "undefined" && Boolean(navigator.mediaDevices?.getUserMedia) && typeof MediaRecorder !== "undefined";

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

// ---------------------------------------------------------------- Grabación

const FORMATOS = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];

function elegirFormato() {
  return FORMATOS.find((f) => MediaRecorder.isTypeSupported?.(f));
}

function mensajeDeMicrofono(error) {
  switch (error?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "No hay permiso para usar el micrófono. Permítelo en el candado de la barra de direcciones.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No se encontró un micrófono conectado.";
    case "NotReadableError":
    case "AbortError":
      return "El micrófono está ocupado por otra aplicación. Ciérrala e intenta de nuevo.";
    default:
      return "No se pudo iniciar el micrófono. Intenta de nuevo.";
  }
}

/**
 * Empieza a grabar el micrófono. Lanza un Error con un mensaje en español listo para
 * mostrar si no se puede (sin permiso, sin micrófono, página sin HTTPS).
 * Devuelve { resultado, detener, cancelar }:
 *  - resultado: promesa que se cumple con { blob, duracionS } cuando la grabación termina
 *    (por detener() o al llegar al máximo); con null si se cancela o no se captó audio.
 *  - detener(): termina y entrega el audio. cancelar(): termina y lo descarta.
 * alNivel(0..1): nivel del micrófono, para mostrar un medidor. Siempre se sueltan las
 * pistas del micrófono al terminar.
 */
export async function iniciarGrabacion({ alNivel } = {}) {
  if (!grabacionDisponible()) {
    throw new Error(
      window.isSecureContext === false
        ? "El micrófono solo funciona en localhost o con HTTPS. Abre la aplicación desde una dirección segura."
        : "Este navegador no puede grabar audio. Usa una versión reciente de Chrome, Edge o Firefox.",
    );
  }
  let flujo;
  try {
    flujo = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch (e) {
    throw new Error(mensajeDeMicrofono(e));
  }

  const formato = elegirFormato();
  let grabador;
  try {
    grabador = new MediaRecorder(flujo, formato ? { mimeType: formato } : undefined);
  } catch {
    flujo.getTracks().forEach((t) => t.stop());
    throw new Error("Este navegador no puede grabar audio. Usa una versión reciente de Chrome, Edge o Firefox.");
  }

  const trozos = [];
  const inicio = performance.now();
  let descartar = false;
  let contexto = null;
  let cuadro = 0;
  let temporizador = 0;

  // Medidor de nivel (opcional): si falla, la grabación sigue sin él.
  if (alNivel) {
    try {
      contexto = new (window.AudioContext || window.webkitAudioContext)();
      const analizador = contexto.createAnalyser();
      analizador.fftSize = 512;
      contexto.createMediaStreamSource(flujo).connect(analizador);
      const muestras = new Uint8Array(analizador.fftSize);
      const medir = () => {
        analizador.getByteTimeDomainData(muestras);
        let suma = 0;
        for (const m of muestras) suma += ((m - 128) / 128) ** 2;
        alNivel(Math.min(1, Math.sqrt(suma / muestras.length) * 3.5));
        cuadro = requestAnimationFrame(medir);
      };
      medir();
    } catch {
      contexto = null;
    }
  }

  const resultado = new Promise((resolver) => {
    grabador.ondataavailable = (e) => { if (e.data?.size) trozos.push(e.data); };
    const cerrar = () => {
      clearTimeout(temporizador);
      cancelAnimationFrame(cuadro);
      flujo.getTracks().forEach((t) => t.stop());
      contexto?.close().catch(() => {});
      alNivel?.(0);
    };
    grabador.onstop = () => {
      cerrar();
      const blob = new Blob(trozos, { type: grabador.mimeType || formato || "audio/webm" });
      resolver(descartar || blob.size === 0 ? null : { blob, duracionS: (performance.now() - inicio) / 1000 });
    };
    grabador.onerror = () => { descartar = true; try { grabador.stop(); } catch { cerrar(); resolver(null); } };
  });

  const parar = () => { if (grabador.state !== "inactive") grabador.stop(); };
  grabador.start();
  temporizador = setTimeout(parar, DURACION_MAXIMA_S * 1000);

  return {
    resultado,
    detener: parar,
    cancelar: () => { descartar = true; parar(); },
  };
}

// ---------------------------------------------------------------- Reproducción

// Solo suena un audio a la vez: uno nuevo corta el anterior.
let actual = null; // { audio, url, revocar }
let turno = 0;

function liberar() {
  if (!actual) return;
  const { audio, url, revocar } = actual;
  actual = null;
  audio.onended = null;
  audio.onerror = null;
  audio.pause();
  audio.removeAttribute("src");
  if (revocar) URL.revokeObjectURL(url);
}

export function callar() {
  turno++;
  liberar();
}

async function reproducir(url, revocar, alTerminar) {
  liberar();
  const audio = new Audio(url);
  actual = { audio, url, revocar };
  const fin = () => { if (actual?.audio === audio) liberar(); alTerminar?.(); };
  audio.onended = fin;
  audio.onerror = fin;
  try {
    await audio.play();
  } catch (e) {
    if (actual?.audio === audio) liberar();
    if (e?.name === "AbortError") return; // otro audio lo reemplazó
    throw new Error(
      e?.name === "NotAllowedError"
        ? "El navegador bloqueó el audio. Pulsa cualquier botón de la página e intenta de nuevo."
        : "No se pudo reproducir el audio.",
    );
  }
}

/** Reproduce un audio del servidor (por ejemplo una grabación guardada) o un blob local. */
export async function reproducirUrl(url, { alTerminar, revocar = false } = {}) {
  turno++;
  await reproducir(url, revocar, alTerminar);
}

/**
 * Dice el texto en voz alta con la síntesis local, cortando lo que se estuviera diciendo.
 * Devuelve { modelo, tiempo_s } cuando empieza a sonar (null si otra voz la reemplazó
 * antes). Lanza un Error con mensaje en español si el backend falla.
 */
export async function hablar(texto) {
  if (!texto) return null;
  const mio = ++turno;
  liberar();
  const { audio, modelo, tiempo_s } = await api.sintetizarVoz(texto);
  if (mio !== turno) return null; // mientras se sintetizaba, se pidió otra voz o se silenció
  await reproducir(URL.createObjectURL(audio), true);
  return { modelo, tiempo_s };
}
