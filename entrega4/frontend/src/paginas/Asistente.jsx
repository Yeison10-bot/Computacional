import { useEffect, useState } from "react";
import { api } from "../api.js";
import { IconoAlerta } from "../componentes/Iconos.jsx";
import { reconocimientoDisponible } from "../voz.js";

// Explica cómo funciona el asistente de voz y muestra las métricas del clasificador
// de intenciones (GET /api/asistente/modelo). El panel flotante está en componentes/Asistente.jsx.

const PASOS = ["Voz", "Texto", "Intención y entidades", "Consulta al inventario", "Respuesta", "Voz"];
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)} %`);

function TablaComparacion({ filas }) {
  return (
    <div className="tabla-scroll">
      <table>
        <thead><tr><th>Modelo</th><th className="num">Exactitud (validación cruzada)</th><th className="num">F1 macro (validación cruzada)</th></tr></thead>
        <tbody>
          {filas.map((f) => (
            <tr key={f.modelo}><td>{f.modelo}</td><td className="num">{pct(f.exactitud_cv)}</td><td className="num">{pct(f.f1_macro_cv)}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TablaPorClase({ filas }) {
  return (
    <div className="tabla-scroll">
      <table>
        <thead>
          <tr><th>Intención</th><th className="num">Precisión</th><th className="num">Exhaustividad</th><th className="num">F1</th><th className="num">Frases</th></tr>
        </thead>
        <tbody>
          {filas.map((f) => (
            <tr key={f.intencion}>
              <td>{f.intencion}</td><td className="num">{pct(f.precision)}</td><td className="num">{pct(f.recall)}</td>
              <td className="num">{pct(f.f1)}</td><td className="num">{f.soporte}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// Matriz de confusión: filas = intención real, columnas = intención predicha.
// La intensidad del color es proporcional al conteo de la celda.
function MatrizConfusion({ matriz }) {
  const { etiquetas, valores } = matriz;
  const maximo = Math.max(1, ...valores.flat());
  return (
    <div className="tabla-scroll">
      <table className="matriz">
        <thead>
          <tr><th />{etiquetas.map((e) => <th key={e} title={e}>{e}</th>)}</tr>
        </thead>
        <tbody>
          {valores.map((fila, i) => (
            <tr key={etiquetas[i]}>
              <th className="fila-etiqueta">{etiquetas[i]}</th>
              {fila.map((v, j) => {
                const intensidad = Math.round((v / maximo) * 85);
                const diagonal = i === j;
                return (
                  <td key={j} className="celda" title={`Real: ${etiquetas[i]} · Predicha: ${etiquetas[j]}`}
                    style={{
                      background: v ? `color-mix(in srgb, ${diagonal ? "var(--ok)" : "var(--peligro)"} ${Math.max(intensidad, 12)}%, transparent)` : "transparent",
                      color: v ? "var(--texto)" : "var(--texto-tenue)", fontWeight: v ? 600 : 400,
                    }}>
                    {v}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="subtitulo" style={{ fontSize: "0.82rem", marginTop: 8 }}>
        Filas: intención real. Columnas: intención predicha. En verde, los aciertos; en rojo, las confusiones.
      </p>
    </div>
  );
}

export default function Asistente() {
  const [datos, setDatos] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.modeloAsistente().then(setDatos).catch((e) => setError(e.message || "No se pudo leer el modelo del asistente."));
  }, []);

  const modelo = datos?.modelo;
  const metricas = datos?.metricas;

  return (
    <>
      <div className="encabezado">
        <div>
          <h1>Asistente de voz</h1>
          <p className="subtitulo">Pregunta por el inventario hablando: el sistema entiende la frase, consulta los datos y responde en voz alta.</p>
        </div>
      </div>

      <section className="panel">
        <h2>Cómo funciona</h2>
        <div className="pasos-asistente">
          {PASOS.map((p, i) => (
            <span key={i} className="fila" style={{ gap: 6 }}>
              <span className="paso">{p}</span>{i < PASOS.length - 1 && <span className="flecha">→</span>}
            </span>
          ))}
        </div>
        <p>
          El navegador convierte la voz en texto. Un clasificador entrenado con frases de ejemplo (TF-IDF) decide qué intención
          tiene la pregunta y se extraen el producto y el periodo mencionados. Con eso se consulta el inventario y se arma la
          respuesta, que el navegador lee en voz alta. Si la confianza es baja, el asistente responde que no entendió.
        </p>
        <p className="subtitulo">
          Pulsa el botón del micrófono, abajo a la derecha, para probarlo.
          {!reconocimientoDisponible() && " Este navegador no reconoce la voz: usa Chrome o Edge, o escribe la pregunta."}
        </p>
      </section>

      {error && <div className="alerta error"><IconoAlerta /><span>{error}</span></div>}
      {!datos && !error && <p>Cargando…</p>}

      {datos && (
        <>
          <section className="panel">
            <h2>Intenciones que entiende</h2>
            <div className="tabla-scroll">
              <table>
                <thead><tr><th>Intención</th><th>Qué hace</th><th>Ejemplos</th></tr></thead>
                <tbody>
                  {datos.intenciones.map((i) => (
                    <tr key={i.clave}>
                      <td><code>{i.clave}</code></td>
                      <td>{i.descripcion}</td>
                      <td>{i.ejemplos.map((e) => `«${e}»`).join(" · ")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <h2>Modelo</h2>
            <div className="metricas-vivo" style={{ marginTop: 0 }}>
              <span>Algoritmo: <b>{modelo.nombre}</b></span>
              <span>Frases de entrenamiento: <b>{modelo.frases_entrenamiento}</b></span>
              <span>Umbral de confianza: <b>{pct(modelo.umbral_confianza)}</b></span>
              {modelo.entrenado_en && <span>Entrenado: <b>{new Date(modelo.entrenado_en).toLocaleString("es-CO")}</b></span>}
            </div>
          </section>

          {!metricas ? (
            <div className="alerta info"><IconoAlerta /><span>Todavía no hay métricas de evaluación. Entrena y evalúa el clasificador para verlas aquí.</span></div>
          ) : (
            <>
              <section className="panel">
                <h2>Comparación de modelos</h2>
                <TablaComparacion filas={metricas.comparacion} />
              </section>

              <section className="panel">
                <h2>Resultado en el conjunto de prueba</h2>
                <div className="indicadores" style={{ marginBottom: 14 }}>
                  <div className="indicador"><div className="rotulo">Exactitud</div><div className="valor">{pct(metricas.prueba.exactitud)}</div></div>
                  <div className="indicador"><div className="rotulo">F1 macro</div><div className="valor">{pct(metricas.prueba.f1_macro)}</div></div>
                  <div className="indicador"><div className="rotulo">Frases de prueba</div><div className="valor">{metricas.prueba.frases}</div></div>
                </div>
                <h3 style={{ marginBottom: 6 }}>Métricas por intención</h3>
                <TablaPorClase filas={metricas.prueba.por_clase} />
              </section>

              <section className="panel">
                <h2>Matriz de confusión</h2>
                <MatrizConfusion matriz={metricas.prueba.matriz_confusion} />
              </section>
            </>
          )}
        </>
      )}
    </>
  );
}
