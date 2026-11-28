import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api.js";
import { useAvisos } from "../componentes/Avisos.jsx";
import {
  IconoAlerta, IconoBasura, IconoCheck, IconoGrabar, IconoPlay, IconoStop,
} from "../componentes/Iconos.jsx";
import { DURACION_MAXIMA_S, callar, grabacionDisponible, iniciarGrabacion, reproducirUrl } from "../voz.js";

// Dataset de voz propio: la persona lee en voz alta las frases del asistente y cada
// grabación se guarda en el servidor, asociada a su nombre (hablante). Sirve para medir
// el reconocimiento de voz (conjunto de prueba) o entrenar/ajustar (conjunto de entrenamiento).
// Atajos: Espacio graba/detiene, Enter guarda y pasa a la siguiente pendiente.

const CLAVE_HABLANTE = "grabaciones.hablante";
const CONJUNTOS = [
  { valor: "prueba", texto: "Prueba (evaluar el reconocimiento)" },
  { valor: "entrenamiento", texto: "Entrenamiento" },
];

// "María Pérez" → "maria-perez": solo letras minúsculas sin tilde, números, guion y guion bajo (máx. 30).
function aIdentificador(nombre) {
  return nombre
    .normalize("NFD").replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 30)
    .replace(/-+$/g, "");
}

const leerHablante = () => {
  try { return localStorage.getItem(CLAVE_HABLANTE) ?? ""; } catch { return ""; }
};
const guardarHablante = (v) => {
  try { localStorage.setItem(CLAVE_HABLANTE, v); } catch { /* almacenamiento bloqueado */ }
};

export default function Grabaciones() {
  const avisar = useAvisos();
  const [nombre, setNombre] = useState(leerHablante);
  const [conjunto, setConjunto] = useState("prueba");
  const [datos, setDatos] = useState(null); // { frases, total, grabadas }
  const [error, setError] = useState("");
  const [cargando, setCargando] = useState(false);
  const [actualId, setActualId] = useState(null);
  const [fase, setFase] = useState("libre"); // libre | iniciando | grabando | guardando
  const [toma, setToma] = useState(null); // grabación hecha, aún sin guardar: { blob, url, duracionS }
  const [nivel, setNivel] = useState(0);
  const [transcurrido, setTranscurrido] = useState(0);
  const [version, setVersion] = useState(0); // evita que el navegador reproduzca una versión vieja en caché
  const grabacion = useRef(null);

  const hablante = aIdentificador(nombre);
  const frases = datos?.frases ?? [];
  const indice = frases.findIndex((f) => f.id === actualId);
  const actual = indice >= 0 ? frases[indice] : null;
  const grabadas = useMemo(() => frases.filter((f) => f.grabada).length, [frases]);
  const total = datos?.total ?? frases.length;
  const completo = total > 0 && grabadas === total;

  // Carga las frases del hablante y el conjunto (con una pausa mientras se escribe el nombre).
  useEffect(() => {
    grabacion.current?.cancelar();
    setToma(null);
    callar();
    setError("");
    setDatos(null);
    setActualId(null);
    if (!hablante) { setCargando(false); return undefined; }
    let vigente = true;
    setCargando(true);
    const t = setTimeout(() => {
      api.frasesGrabacion(hablante, conjunto)
        .then((d) => {
          if (!vigente) return;
          setDatos(d);
          setActualId((d.frases.find((f) => !f.grabada) ?? d.frases[0])?.id ?? null);
        })
        .catch((e) => vigente && setError(e.message || "No se pudieron cargar las frases."))
        .finally(() => vigente && setCargando(false));
    }, 400);
    return () => { vigente = false; clearTimeout(t); };
  }, [hablante, conjunto]);

  // Cronómetro mientras se graba.
  useEffect(() => {
    if (fase !== "grabando") return undefined;
    const inicio = Date.now();
    setTranscurrido(0);
    const t = setInterval(() => setTranscurrido((Date.now() - inicio) / 1000), 200);
    return () => clearInterval(t);
  }, [fase]);

  // La dirección de la toma se libera al reemplazarla o al salir de la página.
  useEffect(() => (toma ? () => URL.revokeObjectURL(toma.url) : undefined), [toma]);
  useEffect(() => () => { grabacion.current?.cancelar(); callar(); }, []);

  function cambiarNombre(valor) {
    setNombre(valor);
    guardarHablante(valor);
  }

  function seleccionar(id) {
    if (fase === "grabando" || fase === "guardando" || id === actualId) return;
    callar();
    setToma(null);
    setActualId(id);
  }

  // Primera frase pendiente después de la actual (y, si no hay, desde el principio).
  function siguientePendiente(desdeId) {
    const desde = frases.findIndex((f) => f.id === desdeId);
    const orden = [...frases.slice(desde + 1), ...frases.slice(0, Math.max(desde, 0))];
    return orden.find((f) => !f.grabada) ?? null;
  }

  function irASiguiente() {
    const f = siguientePendiente(actualId);
    if (f) seleccionar(f.id);
  }

  function mover(paso) {
    const destino = frases[indice + paso];
    if (destino) seleccionar(destino.id);
  }

  async function alternarGrabacion() {
    if (fase === "grabando") { grabacion.current?.detener(); return; }
    if (fase !== "libre" || !actual) return;
    callar();
    setToma(null);
    setFase("iniciando");
    try {
      const g = await iniciarGrabacion({ alNivel: setNivel });
      grabacion.current = g;
      setFase("grabando");
      g.resultado.then((grabado) => {
        if (grabacion.current === g) grabacion.current = null;
        if (grabado) setToma({ ...grabado, url: URL.createObjectURL(grabado.blob) });
        setFase("libre");
      });
    } catch (e) {
      avisar(e.message, "error");
      setFase("libre");
    }
  }

  function cancelarGrabacion() {
    grabacion.current?.cancelar();
  }

  function reproducirToma() {
    if (toma) reproducirUrl(toma.url).catch((e) => avisar(e.message, "error"));
  }

  function reproducirFrase(f) {
    reproducirUrl(`${api.urlGrabacion(hablante, f.id)}?v=${version}`).catch((e) => avisar(e.message, "error"));
  }

  const marcar = (id, grabada) =>
    setDatos((d) => ({ ...d, frases: d.frases.map((f) => (f.id === id ? { ...f, grabada } : f)) }));

  async function guardar() {
    if (!toma || !actual || fase !== "libre") return;
    const frase = actual;
    setFase("guardando");
    try {
      await api.subirGrabacion(toma.blob, hablante, frase.id, conjunto);
      setVersion((v) => v + 1);
      marcar(frase.id, true);
      setToma(null);
      const siguiente = siguientePendiente(frase.id);
      if (siguiente) setActualId(siguiente.id);
      else avisar("Ya grabaste todas las frases de este conjunto.");
    } catch (e) {
      avisar(e.message || "No se pudo guardar la grabación.", "error");
    } finally {
      setFase("libre");
    }
  }

  async function borrar(f) {
    if (!confirm(`¿Borrar la grabación de «${f.texto}»?`)) return;
    try {
      await api.borrarGrabacion(hablante, f.id);
      marcar(f.id, false);
      setVersion((v) => v + 1);
    } catch (e) {
      avisar(e.message || "No se pudo borrar la grabación.", "error");
    }
  }

  // Atajos de teclado (se vuelve a registrar en cada dibujo para ver el estado actual).
  useEffect(() => {
    function alPresionar(e) {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
      if (!actual) return;
      const tecla = e.key.toLowerCase();
      if (tecla === " ") alternarGrabacion();
      else if (tecla === "enter") { if (toma) guardar(); else if (actual.grabada) irASiguiente(); }
      else if (tecla === "p") { if (toma) reproducirToma(); else if (actual.grabada) reproducirFrase(actual); }
      else if (tecla === "escape") { if (fase === "grabando") cancelarGrabacion(); }
      else if (tecla === "arrowdown" || tecla === "arrowright") mover(1);
      else if (tecla === "arrowup" || tecla === "arrowleft") mover(-1);
      else return;
      e.preventDefault();
    }
    // En algunos navegadores la barra espaciadora activa un botón al soltarla.
    const alSoltar = (e) => { if (e.key === " " && !["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) e.preventDefault(); };
    window.addEventListener("keydown", alPresionar);
    window.addEventListener("keyup", alSoltar);
    return () => {
      window.removeEventListener("keydown", alPresionar);
      window.removeEventListener("keyup", alSoltar);
    };
  });

  const grabando = fase === "grabando";
  const ocupado = fase === "iniciando" || fase === "guardando";
  const muyCorta = toma && toma.duracionS < 0.6;

  return (
    <>
      <div className="encabezado">
        <div>
          <h1>Grabar frases</h1>
          <p className="subtitulo">
            Lee en voz alta las frases del asistente para crear tu dataset de voz.{" "}
            <Link to="/asistente">Ver cómo se usa el reconocimiento</Link>
          </p>
        </div>
      </div>

      {!grabacionDisponible() && (
        <div className="alerta aviso">
          <IconoAlerta />
          <span>Este navegador o esta dirección no permite grabar audio. El micrófono necesita localhost o HTTPS.</span>
        </div>
      )}

      <section className="panel">
        <div className="fila" style={{ alignItems: "flex-end" }}>
          <label className="campo" style={{ flex: "1 1 220px" }}>
            Tu nombre
            <input value={nombre} onChange={(e) => cambiarNombre(e.target.value)} maxLength={60}
              placeholder="Por ejemplo: María Pérez" autoComplete="off" />
          </label>
          <label className="campo" style={{ flex: "1 1 220px" }}>
            Conjunto de frases
            <select value={conjunto} onChange={(e) => setConjunto(e.target.value)} disabled={grabando || fase === "guardando"}>
              {CONJUNTOS.map((c) => <option key={c.valor} value={c.valor}>{c.texto}</option>)}
            </select>
          </label>
        </div>
        <p className="subtitulo" style={{ margin: "8px 0 0" }}>
          {hablante
            ? <>Identificador del hablante: <code>{hablante}</code></>
            : nombre.trim()
              ? "Escribe un nombre con letras o números."
              : "Escribe tu nombre para empezar. Se guarda como identificador, sin tildes ni espacios."}
        </p>
      </section>

      {error && <div className="alerta error"><IconoAlerta /><span>{error}</span></div>}
      {cargando && <p className="subtitulo">Cargando frases…</p>}

      {datos && frases.length === 0 && (
        <div className="alerta info"><IconoAlerta /><span>No hay frases en este conjunto.</span></div>
      )}

      {datos && frases.length > 0 && (
        <>
          <section className="panel">
            <div className="panel-titulo">
              <h2>Progreso</h2>
              <span><b>{grabadas}</b> de {total} grabadas</span>
            </div>
            <div className="barra" role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={grabadas}>
              <div style={{ width: `${total ? (grabadas / total) * 100 : 0}%` }} />
            </div>
            {completo && (
              <p style={{ margin: "10px 0 0" }}><span className="etiqueta ok"><IconoCheck /> Conjunto completo</span></p>
            )}
          </section>

          <div className="dos-columnas">
            <section className="panel grabacion-actual">
              <h2 style={{ margin: 0 }}>
                Frase {indice + 1} de {total}{" "}
                {actual?.grabada
                  ? <span className="etiqueta ok">grabada</span>
                  : <span className="etiqueta aviso">pendiente</span>}
              </h2>
              <p className="frase-grande">«{actual?.texto}»</p>
              {actual?.intencion && <small className="subtitulo">Intención: {actual.intencion}</small>}

              <div className="grabacion-controles">
                <button className={`primario grande ${grabando ? "grabando" : ""}`} onClick={alternarGrabacion}
                  disabled={ocupado || !grabacionDisponible()}>
                  {grabando ? <><IconoStop /> Detener</> : <><IconoGrabar /> {actual?.grabada || toma ? "Grabar de nuevo" : "Grabar"}</>}
                </button>
                <button className="grande" onClick={toma ? reproducirToma : () => reproducirFrase(actual)}
                  disabled={grabando || ocupado || (!toma && !actual?.grabada)}>
                  <IconoPlay /> Escuchar
                </button>
                <button className="primario grande" onClick={guardar} disabled={!toma || grabando || ocupado}>
                  {fase === "guardando" ? "Guardando…" : "Guardar y siguiente"}
                </button>
              </div>

              {grabando && (
                <div>
                  <b>Grabando… {transcurrido.toFixed(0)} s / {DURACION_MAXIMA_S} s</b>
                  <div className="nivel" aria-hidden="true"><div style={{ width: `${Math.round(nivel * 100)}%` }} /></div>
                  <span className="subtitulo">Di la frase y pulsa Detener.</span>
                </div>
              )}
              {toma && !grabando && (
                <div className={`alerta ${muyCorta ? "aviso" : "info"}`} style={{ margin: 0 }}>
                  <IconoAlerta />
                  <span>
                    {muyCorta
                      ? "La grabación es muy corta. Grábala de nuevo."
                      : `Grabación lista (${toma.duracionS.toFixed(1)} s). Escúchala y guárdala, o grábala de nuevo.`}
                  </span>
                </div>
              )}
              {!toma && !grabando && actual && !actual.grabada && (
                <p className="subtitulo" style={{ margin: 0 }}>Pulsa Grabar y lee la frase tal como está escrita.</p>
              )}
              {!grabando && actual?.grabada && !toma && (
                <div className="fila">
                  <button className="pequeno peligro" onClick={() => borrar(actual)} disabled={ocupado}>
                    <IconoBasura /> Borrar esta grabación
                  </button>
                  <button className="pequeno" onClick={irASiguiente} disabled={!siguientePendiente(actualId)}>
                    Ir a la siguiente pendiente
                  </button>
                </div>
              )}
            </section>

            <div>
              <section className="panel atajos">
                <h2>Cómo grabar</h2>
                <ul style={{ margin: "0 0 8px", paddingLeft: 20 }}>
                  <li>Busca un lugar silencioso y acércate al micrófono.</li>
                  <li>Habla con tu voz normal, sin gritar ni susurrar.</li>
                  <li>Di la frase exactamente como está escrita.</li>
                </ul>
                <span><kbd>Espacio</kbd> graba y detiene.</span>
                <span><kbd>Enter</kbd> guarda y pasa a la siguiente pendiente.</span>
                <span><kbd>P</kbd> escucha · <kbd>Esc</kbd> cancela la grabación.</span>
                <span><kbd>↑</kbd> <kbd>↓</kbd> frase anterior / siguiente.</span>
              </section>
            </div>
          </div>

          <section className="panel">
            <h2>Frases</h2>
            <div className="lista-frases">
              {frases.map((f, i) => (
                <div key={f.id} className={`frase ${f.id === actualId ? "actual" : ""}`}
                  onClick={() => seleccionar(f.id)} aria-current={f.id === actualId}>
                  <div>
                    <div className="texto">{i + 1}. {f.texto}</div>
                    <small>{f.intencion}</small>
                  </div>
                  <div className="acciones">
                    <span className={`etiqueta ${f.grabada ? "ok" : ""}`}>{f.grabada ? "grabada" : "pendiente"}</span>
                    {f.grabada && (
                      <>
                        <button className="pequeno" aria-label={`Escuchar «${f.texto}»`} disabled={grabando || ocupado}
                          onClick={(e) => { e.stopPropagation(); reproducirFrase(f); }}><IconoPlay /></button>
                        <button className="pequeno peligro" aria-label={`Borrar «${f.texto}»`} disabled={grabando || ocupado}
                          onClick={(e) => { e.stopPropagation(); borrar(f); }}><IconoBasura /></button>
                      </>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </section>
        </>
      )}
    </>
  );
}
