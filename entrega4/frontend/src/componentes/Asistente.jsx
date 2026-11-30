import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api.js";
import {
  DURACION_MAXIMA_S, callar, grabacionDisponible, guardarVozActiva, hablar, iniciarGrabacion, leerVozActiva,
} from "../voz.js";
import { IconoAlerta, IconoAltavoz, IconoAltavozApagado, IconoEnviar, IconoMicrofono } from "./Iconos.jsx";

// Asistente de voz flotante. Se muestra en todas las páginas: la aplicación solo
// se dibuja con una sesión iniciada (ver ProveedorSesion).
// Flujo (todo local): micrófono → POST /api/voz/transcribir → POST /api/asistente/preguntar
// → respuesta escrita → POST /api/voz/sintetizar → respuesta hablada.

const porcentaje = (x) => `${Math.round((x ?? 0) * 100)} %`;
const segundos = (s) => (s == null ? "" : ` · ${s.toFixed(2)} s`);

// Un renglón por etapa de la canalización, con el modelo usado y lo que tardó.
function Paso({ nombre, children, tipo }) {
  return (
    <div className="asistente-paso">
      <span className="asistente-paso-nombre">{nombre}</span>
      <span className={tipo ? `etiqueta ${tipo}` : "asistente-paso-valor"}>{children}</span>
    </div>
  );
}

function Pasos({ turno }) {
  const { asr, resultado, tts, consulta_s: consulta } = turno;
  const desconocida = resultado?.intencion === "desconocida";
  return (
    <div className="asistente-pasos">
      {asr && <Paso nombre="Voz → texto">{asr.modelo}{segundos(asr.tiempo_s)}</Paso>}
      {resultado && (
        <Paso nombre="Intención" tipo={desconocida ? "aviso" : "ok"}>
          {resultado.intencion} · {porcentaje(resultado.confianza)}{segundos(consulta)}
        </Paso>
      )}
      {tts?.estado === "sintetizando" && <Paso nombre="Texto → voz">Sintetizando…</Paso>}
      {tts?.estado === "listo" && <Paso nombre="Texto → voz">{tts.modelo}{segundos(tts.tiempo_s)}</Paso>}
      {tts?.estado === "error" && <Paso nombre="Texto → voz" tipo="error">{tts.error}</Paso>}
    </div>
  );
}

function Deteccion({ resultado }) {
  const producto = resultado.entidades?.producto;
  const periodo = resultado.entidades?.periodo;
  const otras = (resultado.alternativas ?? []).filter((a) => a.intencion !== resultado.intencion).slice(0, 2);
  if (!producto && !periodo && otras.length === 0) return null;
  return (
    <div className="asistente-analisis">
      {producto && <span className="etiqueta" title="Producto detectado">Producto: {producto.nombre}</span>}
      {periodo && <span className="etiqueta" title="Periodo detectado">Periodo: {periodo.etiqueta}</span>}
      {otras.length > 0 && (
        <span className="asistente-otras">
          también: {otras.map((a) => `${a.intencion} ${porcentaje(a.confianza)}`).join(", ")}
        </span>
      )}
    </div>
  );
}

export default function Asistente() {
  const [abierto, setAbierto] = useState(false);
  // { id, pregunta, estado?, asr?, resultado?, consulta_s?, tts?, error?, aviso? }
  const [historial, setHistorial] = useState([]);
  const [texto, setTexto] = useState("");
  const [fase, setFase] = useState("libre"); // libre | iniciando | grabando | transcribiendo
  const [nivel, setNivel] = useState(0);
  const [transcurrido, setTranscurrido] = useState(0);
  const [errorVoz, setErrorVoz] = useState("");
  const [vozActiva, setVozActiva] = useState(leerVozActiva);
  const grabacion = useRef(null);
  const vozActivaRef = useRef(vozActiva);
  const fin = useRef(null);
  const contador = useRef(0);

  const hayMicrofono = grabacionDisponible();

  useEffect(() => { vozActivaRef.current = vozActiva; }, [vozActiva]);
  useEffect(() => { fin.current?.scrollIntoView({ block: "end" }); }, [historial, abierto]);

  // Cronómetro mientras se graba.
  useEffect(() => {
    if (fase !== "grabando") return;
    const inicio = Date.now();
    setTranscurrido(0);
    const t = setInterval(() => setTranscurrido((Date.now() - inicio) / 1000), 200);
    return () => clearInterval(t);
  }, [fase]);

  const cerrar = useCallback(() => {
    grabacion.current?.cancelar();
    grabacion.current = null;
    callar();
    setFase((f) => (f === "grabando" ? "libre" : f));
    setAbierto(false);
  }, []);

  // Esc cierra el panel.
  useEffect(() => {
    if (!abierto) return;
    const alTeclear = (e) => { if (e.key === "Escape") cerrar(); };
    window.addEventListener("keydown", alTeclear);
    return () => window.removeEventListener("keydown", alTeclear);
  }, [abierto, cerrar]);

  // Al salir de la aplicación se corta el micrófono y la voz.
  useEffect(() => () => { grabacion.current?.cancelar(); callar(); }, []);

  const actualizar = (id, cambios) =>
    setHistorial((h) => h.map((x) => (x.id === id ? { ...x, ...cambios } : x)));

  // Pregunta al clasificador y, si la voz está activa, dice la respuesta.
  async function consultar(id, pregunta) {
    actualizar(id, { estado: "Pensando…" });
    const t0 = performance.now();
    let resultado;
    try {
      resultado = await api.preguntarAsistente(pregunta);
    } catch (e) {
      actualizar(id, { estado: null, error: e.message || "No se pudo consultar al asistente." });
      return;
    }
    actualizar(id, { estado: null, resultado, consulta_s: (performance.now() - t0) / 1000 });
    if (!vozActivaRef.current) return;
    actualizar(id, { tts: { estado: "sintetizando" } });
    try {
      const dicho = await hablar(resultado.respuesta);
      actualizar(id, { tts: dicho ? { estado: "listo", ...dicho } : null }); // null: otra voz la reemplazó
    } catch (e) {
      actualizar(id, { tts: { estado: "error", error: e.message || "No se pudo sintetizar la voz." } });
    }
  }

  function preguntarTexto(frase) {
    const pregunta = frase.trim();
    if (!pregunta) return;
    callar();
    const id = ++contador.current;
    setHistorial((h) => [...h, { id, pregunta }]);
    consultar(id, pregunta);
  }

  // Audio grabado → texto → consulta.
  async function procesarAudio(grabado) {
    if (!grabado) { setFase("libre"); return; }
    const id = ++contador.current;
    setFase("transcribiendo");
    setHistorial((h) => [...h, { id, pregunta: "", estado: "Transcribiendo…" }]);
    let r;
    try {
      r = await api.transcribirAudio(grabado.blob);
    } catch (e) {
      actualizar(id, { estado: null, error: e.message || "No se pudo transcribir el audio." });
      setFase("libre");
      return;
    }
    setFase("libre");
    const pregunta = r.texto?.trim();
    if (!r.hay_voz || !pregunta) {
      actualizar(id, { estado: null, aviso: "No se detectó voz. Acércate al micrófono e intenta de nuevo." });
      return;
    }
    actualizar(id, { pregunta, asr: { modelo: r.modelo, tiempo_s: r.tiempo_s } });
    await consultar(id, pregunta);
  }

  async function alternarMicrofono() {
    if (fase === "grabando") { grabacion.current?.detener(); return; }
    if (fase !== "libre") return;
    callar(); // para que el micrófono no capte la propia voz del asistente
    setErrorVoz("");
    setFase("iniciando");
    try {
      const g = await iniciarGrabacion({ alNivel: setNivel });
      grabacion.current = g;
      setFase("grabando");
      g.resultado.then((grabado) => {
        if (grabacion.current === g) grabacion.current = null;
        procesarAudio(grabado);
      });
    } catch (e) {
      setErrorVoz(e.message);
      setFase("libre");
    }
  }

  function enviarTexto(e) {
    e.preventDefault();
    const frase = texto;
    setTexto("");
    preguntarTexto(frase);
  }

  function alternarVoz() {
    const nuevo = !vozActiva;
    setVozActiva(nuevo);
    guardarVozActiva(nuevo);
    if (!nuevo) callar();
  }

  const grabando = fase === "grabando";

  return (
    <>
      <button className="asistente-boton" onClick={() => (abierto ? cerrar() : setAbierto(true))}
        aria-label={abierto ? "Cerrar el asistente de voz" : "Abrir el asistente de voz"} aria-expanded={abierto}
        title="Asistente de voz">
        <IconoMicrofono tamano="26" />
      </button>

      {abierto && (
        <section className="asistente-panel" role="dialog" aria-label="Asistente de voz">
          <header className="asistente-cabeza">
            <b>Asistente de voz</b>
            <span className="espaciador" />
            <button className="pequeno" onClick={alternarVoz} aria-pressed={vozActiva}
              title={vozActiva ? "Silenciar las respuestas" : "Activar la voz de las respuestas"}>
              {vozActiva ? <IconoAltavoz /> : <IconoAltavozApagado />} {vozActiva ? "Voz activa" : "Voz apagada"}
            </button>
            <button className="pequeno" onClick={cerrar} aria-label="Cerrar">✕</button>
          </header>

          <div className="asistente-historial" aria-live="polite">
            {historial.length === 0 && (
              <div className="asistente-ayuda">
                <p>Pregunta por voz o escribiendo. Por ejemplo:</p>
                <ul>
                  <li>«¿Cuántas galletas cuca quedan?»</li>
                  <li>«¿Cuánto se vendió hoy?»</li>
                  <li>«¿Qué producto está por agotarse?»</li>
                </ul>
                <p><Link to="/asistente" onClick={cerrar}>Ver cómo funciona y las métricas del modelo</Link></p>
              </div>
            )}
            {historial.map((x) => (
              <div key={x.id} className="asistente-turno">
                {x.pregunta && <div className="asistente-burbuja pregunta">{x.pregunta}</div>}
                {x.estado && <div className="asistente-burbuja respuesta subtitulo">{x.estado}</div>}
                {x.aviso && <div className="asistente-burbuja respuesta subtitulo">{x.aviso}</div>}
                {x.error && <div className="asistente-burbuja respuesta error"><IconoAlerta /> {x.error}</div>}
                {x.resultado && <div className="asistente-burbuja respuesta">{x.resultado.respuesta}</div>}
                {(x.asr || x.resultado || x.tts) && <Pasos turno={x} />}
                {x.resultado && <Deteccion resultado={x.resultado} />}
              </div>
            ))}
            <div ref={fin} />
          </div>

          <div className="asistente-pie">
            {errorVoz && <div className="alerta error"><IconoAlerta /><span>{errorVoz}</span></div>}
            {!hayMicrofono && (
              <p className="subtitulo asistente-nota">
                Este navegador o esta dirección no permite grabar audio (el micrófono necesita localhost o HTTPS).
                Escribe tu pregunta.
              </p>
            )}
            {hayMicrofono && (
              <div className="asistente-micro">
                <button className={`asistente-micro-boton ${grabando ? "activo" : ""}`} onClick={alternarMicrofono}
                  disabled={fase === "iniciando" || fase === "transcribiendo"}
                  aria-pressed={grabando} aria-label={grabando ? "Detener la grabación" : "Pulsar para hablar"}>
                  <IconoMicrofono tamano="30" />
                </button>
                <div className="asistente-transcripcion">
                  {grabando && (
                    <>
                      <b>Escuchando… {transcurrido.toFixed(0)} s / {DURACION_MAXIMA_S} s</b>
                      <div className="nivel" aria-hidden="true"><div style={{ width: `${Math.round(nivel * 100)}%` }} /></div>
                      <span className="subtitulo">Pulsa de nuevo para enviar.</span>
                    </>
                  )}
                  {fase === "iniciando" && <span className="subtitulo">Abriendo el micrófono…</span>}
                  {fase === "transcribiendo" && <span className="subtitulo">Transcribiendo…</span>}
                  {fase === "libre" && <span className="subtitulo">Pulsa el micrófono, haz tu pregunta y púlsalo otra vez.</span>}
                </div>
              </div>
            )}
            <form className="fila asistente-formulario" onSubmit={enviarTexto}>
              <input value={texto} onChange={(e) => setTexto(e.target.value)} maxLength={300}
                placeholder="O escribe tu pregunta…" aria-label="Escribe tu pregunta" />
              <button className="primario" type="submit" disabled={!texto.trim()} aria-label="Enviar la pregunta">
                <IconoEnviar />
              </button>
            </form>
          </div>
        </section>
      )}
    </>
  );
}
