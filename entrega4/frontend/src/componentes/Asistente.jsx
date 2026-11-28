import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api.js";
import {
  callar, escuchar, guardarVozActiva, hablar, leerVozActiva, reconocimientoDisponible, sintesisDisponible,
} from "../voz.js";
import { IconoAlerta, IconoAltavoz, IconoAltavozApagado, IconoEnviar, IconoMicrofono } from "./Iconos.jsx";

// Asistente de voz flotante. Se muestra en todas las páginas: la aplicación solo
// se dibuja con una sesión iniciada (ver ProveedorSesion).
// Flujo: micrófono → texto → POST /api/asistente/preguntar → respuesta escrita y hablada.

const porcentaje = (x) => `${Math.round((x ?? 0) * 100)} %`;

function Deteccion({ resultado }) {
  const desconocida = resultado.intencion === "desconocida";
  const producto = resultado.entidades?.producto;
  const periodo = resultado.entidades?.periodo;
  const otras = (resultado.alternativas ?? []).filter((a) => a.intencion !== resultado.intencion).slice(0, 2);
  return (
    <div className="asistente-analisis">
      <span className={`etiqueta ${desconocida ? "aviso" : "ok"}`} title="Intención detectada por el clasificador">
        {resultado.intencion} · {porcentaje(resultado.confianza)}
      </span>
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
  const [historial, setHistorial] = useState([]); // { id, pregunta, resultado?, error?, esperando? }
  const [texto, setTexto] = useState("");
  const [escuchando, setEscuchando] = useState(false);
  const [parcial, setParcial] = useState("");
  const [errorVoz, setErrorVoz] = useState("");
  const [vozActiva, setVozActiva] = useState(leerVozActiva);
  const escucha = useRef(null);
  const vozActivaRef = useRef(vozActiva);
  const fin = useRef(null);
  const contador = useRef(0);

  const hayReconocimiento = reconocimientoDisponible();
  const haySintesis = sintesisDisponible();

  useEffect(() => { vozActivaRef.current = vozActiva; }, [vozActiva]);
  useEffect(() => { fin.current?.scrollIntoView({ block: "end" }); }, [historial, parcial, abierto]);

  const detener = useCallback(() => {
    escucha.current?.detener();
    escucha.current = null;
    setEscuchando(false);
    setParcial("");
  }, []);

  const cerrar = useCallback(() => {
    detener();
    callar();
    setAbierto(false);
  }, [detener]);

  // Esc cierra el panel.
  useEffect(() => {
    if (!abierto) return;
    const alTeclear = (e) => { if (e.key === "Escape") cerrar(); };
    window.addEventListener("keydown", alTeclear);
    return () => window.removeEventListener("keydown", alTeclear);
  }, [abierto, cerrar]);

  // Al salir de la aplicación se corta el micrófono y la voz.
  useEffect(() => () => { escucha.current?.detener(); callar(); }, []);

  async function preguntar(frase) {
    const pregunta = frase.trim();
    if (!pregunta) return;
    const id = ++contador.current;
    setHistorial((h) => [...h, { id, pregunta, esperando: true }]);
    try {
      const resultado = await api.preguntarAsistente(pregunta);
      setHistorial((h) => h.map((x) => (x.id === id ? { id, pregunta, resultado } : x)));
      if (vozActivaRef.current) hablar(resultado.respuesta);
    } catch (e) {
      setHistorial((h) => h.map((x) => (x.id === id ? { id, pregunta, error: e.message || "No se pudo consultar al asistente." } : x)));
    }
  }

  function alternarEscucha() {
    if (escuchando) { detener(); return; }
    callar(); // para que el micrófono no capte la propia voz del asistente
    setErrorVoz("");
    setParcial("");
    setEscuchando(true);
    escucha.current = escuchar({
      alParcial: setParcial,
      alFinal: preguntar,
      alError: setErrorVoz,
      alTerminar: () => { escucha.current = null; setEscuchando(false); setParcial(""); },
    });
  }

  function enviarTexto(e) {
    e.preventDefault();
    const frase = texto;
    setTexto("");
    preguntar(frase);
  }

  function alternarVoz() {
    const nuevo = !vozActiva;
    setVozActiva(nuevo);
    guardarVozActiva(nuevo);
    if (!nuevo) callar();
  }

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
            {haySintesis && (
              <button className="pequeno" onClick={alternarVoz} aria-pressed={vozActiva}
                title={vozActiva ? "Silenciar las respuestas" : "Activar la voz de las respuestas"}>
                {vozActiva ? <IconoAltavoz /> : <IconoAltavozApagado />} {vozActiva ? "Voz activa" : "Voz apagada"}
              </button>
            )}
            <button className="pequeno" onClick={cerrar} aria-label="Cerrar">✕</button>
          </header>

          <div className="asistente-historial" aria-live="polite">
            {historial.length === 0 && (
              <div className="asistente-ayuda">
                <p>Pregunta por voz o escribiendo. Por ejemplo:</p>
                <ul>
                  <li>«¿Cuántas gaseosas quedan?»</li>
                  <li>«¿Cuánto se vendió hoy?»</li>
                  <li>«¿Qué producto está por agotarse?»</li>
                </ul>
                <p><Link to="/asistente" onClick={cerrar}>Ver cómo funciona y las métricas del modelo</Link></p>
              </div>
            )}
            {historial.map((x) => (
              <div key={x.id} className="asistente-turno">
                <div className="asistente-burbuja pregunta">{x.pregunta}</div>
                {x.esperando && <div className="asistente-burbuja respuesta subtitulo">Pensando…</div>}
                {x.error && <div className="asistente-burbuja respuesta error"><IconoAlerta /> {x.error}</div>}
                {x.resultado && (
                  <>
                    <div className="asistente-burbuja respuesta">{x.resultado.respuesta}</div>
                    <Deteccion resultado={x.resultado} />
                  </>
                )}
              </div>
            ))}
            <div ref={fin} />
          </div>

          <div className="asistente-pie">
            {errorVoz && <div className="alerta error"><IconoAlerta /><span>{errorVoz}</span></div>}
            {!hayReconocimiento && (
              <p className="subtitulo asistente-nota">
                Este navegador no reconoce la voz. Usa Chrome o Edge para hablar, o escribe tu pregunta.
              </p>
            )}
            {hayReconocimiento && (
              <div className="asistente-micro">
                <button className={`asistente-micro-boton ${escuchando ? "activo" : ""}`} onClick={alternarEscucha}
                  aria-pressed={escuchando} aria-label={escuchando ? "Dejar de escuchar" : "Pulsar para hablar"}>
                  <IconoMicrofono tamano="30" />
                </button>
                <div className="asistente-transcripcion">
                  {escuchando
                    ? <><b>Escuchando…</b><span>{parcial || "Habla ahora"}</span></>
                    : <span className="subtitulo">Pulsa el micrófono y haz tu pregunta.</span>}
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
