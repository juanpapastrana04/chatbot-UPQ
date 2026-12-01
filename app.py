"""
Asistente UPQ - interfaz de chat en Gradio (interfaz oficial de la entrega).

Este archivo SOLO:
  1. Carga el modelo ya entrenado (chatbot.py lee models/*.pkl).
  2. Recibe la pregunta del alumno.
  3. Aplica la lógica de respuesta con fallback: umbral de confianza y detección de
     preguntas fuera de tema ("no tengo esa información").
  4. Devuelve la respuesta en una ventana de chat.

El entrenamiento vive en notebooks/entrenamiento.ipynb. Todo corre local: no usa APIs externas.

Ejecutar:
    python app.py
y abrir http://localhost:7860
"""

import os
import sys
import time

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # sin telemetría: todo local

import gradio as gr  # noqa: E402

from chatbot import BASE_DIR, Chatbot  # noqa: E402

STATIC_DIR = BASE_DIR / "static"
AVATAR = (STATIC_DIR / "avatar_upq.svg").as_posix()

try:
    bot = Chatbot()
except FileNotFoundError as e:
    sys.exit(
        f"No se encontró un archivo necesario: {e.filename}\n"
        "Ejecuta primero notebooks/entrenamiento.ipynb para generar models/*.pkl."
    )

# --------------------------------------------------------------------------
# Formato de las respuestas
# --------------------------------------------------------------------------
# Respuestas sin información oficial: se dice claramente al pie
SIN_INFORMACION = ("fallback", "fuera_de_tema")

SUGERENCIAS = [
    "¿Qué carreras ofrece la UPQ?",
    "¿Cuánto cuesta la reinscripción?",
    "Reprobé una materia, ¿qué hago?",
    "¿A qué hora pasa la ruta de Pedro Escobedo?",
    "Perdí mi credencial, ¿qué hago?",
    "¿Cuándo son las vacaciones de invierno?",
]


def texto_respuesta(d: dict, detalles: bool) -> str:
    """Arma el Markdown de la respuesta: texto, citas, fuente (nota al pie) y detalles técnicos."""
    partes = []
    es_cortesia = d["tipo"] == "intencion" and d["intencion"] in ("saludo", "despedida", "mas_detalles")
    if d.get("uso_contexto"):
        partes.append("_Seguí con el tema anterior._")
    if d["tipo"] in ("busqueda", "detalles") and d.get("titulo"):
        partes.append(f"**{d['titulo']}**")
    partes.append(d["respuesta"])
    # Fragmentos muy parecidos a la pregunta: se muestran directo, como cita del documento
    for r in d["relacionados"]:
        if r.get("destacado"):
            partes.append(f"> **{r['titulo']}**\n>\n> {r['texto']}\n>\n> — [{r['fuente_titulo']}]({r['fuente_url']})")
    if d["tipo"] in SIN_INFORMACION:
        partes.append('<span class="upq-fuente upq-fuente--sin-info">Sin información oficial publicada sobre esto.</span>')
    elif not es_cortesia and d["fuentes"]:
        fuentes = " · ".join(
            f'<a href="{f["url"]}" target="_blank" rel="noopener">{f["titulo"]}</a>' for f in d["fuentes"]
        )
        partes.append(f'<span class="upq-fuente">Fuente: {fuentes}</span>')
    if d.get("restantes"):
        partes.append(f"_Escribe «más detalles» para ver más ({d['restantes']} disponibles)._")
    if detalles:
        tecnico = f"intención: {d['intencion']} · confianza: {d['confianza']:.0%}"
        if d.get("similitud") is not None:
            tecnico += f" · similitud: {d['similitud']:.2f}"
        if d.get("rechazo") is not None:
            tecnico += f" · fuera de tema: {d['rechazo']:.0%}"
        partes.append(f"`{tecnico}`")
    return "\n\n".join(partes)


def pie_folio(historial: list) -> str:
    """Pie de cada respuesta: número de folio y hora ("Folio 003 · 23:10")."""
    def es_respuesta(m) -> bool:
        rol = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else None)
        meta = getattr(m, "metadata", None) if not isinstance(m, dict) else m.get("metadata")
        return rol == "assistant" and not (meta or {}).get("title")
    numero = 1 + sum(es_respuesta(m) for m in historial)
    return f'\n\n<span class="upq-folio">Folio {numero:03d} · {time.strftime("%H:%M")}</span>'


def mensaje_relacionados(d: dict) -> gr.ChatMessage | None:
    """Fragmentos relacionados (no destacados) como sección desplegable, cerrada por defecto."""
    otros = [r for r in d["relacionados"] if not r.get("destacado")]
    if not otros:
        return None
    cuerpo = "\n\n".join(
        f"**{r['titulo']}**\n\n{r['texto']}\n\n[{r['fuente_titulo']}]({r['fuente_url']})"
        for r in otros
    )
    metadata = {"title": f"Más información de documentos oficiales ({len(otros)})", "status": "done"}
    return gr.ChatMessage(role="assistant", content=cuerpo, metadata=metadata)


# --------------------------------------------------------------------------
# Lógica del chat
# --------------------------------------------------------------------------
def responder(mensaje: str, historial: list, umbral: float, detalles: bool, contexto: dict | None):
    """Recibe la pregunta, consulta el modelo (con la memoria de la conversación)
    y va mostrando la respuesta palabra por palabra."""
    mensaje = (mensaje or "").strip()
    if not mensaje:
        yield historial, contexto
        return

    folio = pie_folio(historial)
    historial = historial + [gr.ChatMessage(role="user", content=mensaje)]
    d = bot.responder(mensaje[:500], umbral=umbral, contexto=contexto)
    contexto = d["contexto"]

    # Efecto de escritura: el texto aparece por partes; el folio, al terminar
    completo = texto_respuesta(d, detalles)
    palabras = completo.split(" ")
    paso = max(1, len(palabras) // 40)
    for i in range(paso, len(palabras) + paso, paso):
        parcial = " ".join(palabras[:i])
        yield historial + [gr.ChatMessage(role="assistant", content=parcial)], contexto
        time.sleep(0.015)

    historial = historial + [gr.ChatMessage(role="assistant", content=completo + folio)]
    extra = mensaje_relacionados(d)
    if extra:
        historial.append(extra)
    yield historial, contexto


def usar_sugerencia(evento: gr.SelectData):
    return evento.value["text"]


# --------------------------------------------------------------------------
# Apariencia (colores institucionales UPQ, fuentes del sistema: sin descargas)
# --------------------------------------------------------------------------
AZUL_UPQ = gr.themes.Color(
    name="upq",
    c50="#eef1fb", c100="#dde3f6", c200="#bcc7ee", c300="#94a6e3", c400="#6b82d4",
    c500="#4a63c2", c600="#3149a8", c700="#233a8a", c800="#1c2f70", c900="#172659", c950="#0f1a3d",
)

TEMA = gr.themes.Base(
    primary_hue=AZUL_UPQ,
    secondary_hue="red",
    neutral_hue="slate",
    radius_size="sm",
    font=["Segoe UI Variable Text", "Segoe UI", "system-ui", "-apple-system", "Roboto", "sans-serif"],
    font_mono=["Cascadia Code", "Consolas", "ui-monospace", "monospace"],
).set(
    body_background_fill="#ffffff",
    body_background_fill_dark="#0f1222",
    body_text_color="#141a2e",
    body_text_color_dark="#e8eaf4",
    body_text_color_subdued="#5f6781",
    body_text_color_subdued_dark="#969db6",
    input_placeholder_color="#5f6781",
    input_placeholder_color_dark="#969db6",
    block_background_fill="#ffffff",
    block_background_fill_dark="#0f1222",
    block_border_color="#dde2ec",
    block_border_color_dark="#272d48",
    border_color_primary="#dde2ec",
    border_color_primary_dark="#272d48",
    input_background_fill="#ffffff",
    input_background_fill_dark="#161a2e",
    input_border_color_focus="#233a8a",
    input_border_color_focus_dark="#93a6f2",
    button_primary_background_fill="#233a8a",
    button_primary_background_fill_hover="#1c2f72",
    button_primary_background_fill_dark="#93a6f2",
    button_primary_background_fill_hover_dark="#aebcf6",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#0d1020",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_dark="#161a2e",
    button_secondary_border_color="#c7cedd",
    button_secondary_border_color_dark="#363e5f",
    link_text_color="#233a8a",
    link_text_color_dark="#93a6f2",
    color_accent_soft="#e8ecf8",
    color_accent_soft_dark="#1d2648",
)

# Una página web normal: encabezado, texto que fluye y pie. Sin tarjetas ni cajas:
# las respuestas se leen como texto con su fuente al pie.
CSS = """
:root { --upq-display: "Bahnschrift", "Barlow Semi Condensed", "DIN Alternate", "Segoe UI", sans-serif;
  --upq-azul: #233a8a; --upq-rojo: #b3263a; --upq-tinta: #233a8a; --upq-linea: #e1e5ee;
  --upq-ease: cubic-bezier(.23, 1, .32, 1); }
.dark { --upq-tinta: #9fb1f4; --upq-rojo: #f2808f; --upq-linea: #262c45; }
.gradio-container { max-width: 820px !important; margin: 0 auto !important; padding-top: 0 !important;
  font-variant-numeric: tabular-nums; }
footer { display: none !important; }
::selection { background: rgba(35, 58, 138, .22); }

/* Encabezado del sitio: blanco, filete azul arriba, línea fina abajo */
#upq-header { display: flex; align-items: center; gap: 12px; padding: 14px 0; border-top: 3px solid #233a8a;
  border-bottom: 1px solid var(--upq-linea); }
#upq-header h1 { margin: 0; font-family: var(--upq-display); font-size: 1rem; font-weight: 600; line-height: 1.2; }
#upq-header p { margin: 1px 0 0; color: var(--body-text-color-subdued); font-size: .8rem; }
.upq-marca { display: grid; place-items: center; flex: none; width: 40px; height: 40px; border-radius: 4px;
  background: #233a8a; color: #fff; font-family: var(--upq-display); font-size: 13px; font-weight: 700;
  line-height: 1; letter-spacing: .05em; box-shadow: inset 0 -5px 0 #b3263a; }

/* La conversación no va en una caja: se integra a la página */
#upq-chat, #upq-chat > div, #upq-chat .bubble-wrap, #upq-chat .message-wrap { border: 0 !important;
  background: transparent !important; box-shadow: none !important; }
#upq-chat .message, #upq-chat .message-row { border: 0 !important; background: transparent !important;
  box-shadow: none !important; padding-left: 0 !important; padding-right: 0 !important; }
#upq-chat .message-row { animation: upq-entra 280ms var(--upq-ease) both; }

/* La pregunta del alumno es el encabezado de su respuesta */
#upq-chat .user-row { margin-top: 28px; padding-top: 28px !important; border-top: 1px solid var(--upq-linea) !important; }
#upq-chat .user-row .message, #upq-chat .user-row .message * { font-family: var(--upq-display) !important;
  font-size: 1.45rem !important; font-weight: 600 !important; line-height: 1.25 !important; color: var(--body-text-color) !important; }
#upq-chat .bot-row .message { font-size: 1.04rem; line-height: 1.7; }
#upq-chat .avatar-container { display: none !important; }
#upq-chat, #upq-chat .bubble-wrap, #upq-chat .panel-wrap, #upq-chat .wrapper { height: auto !important; max-height: none !important;
  overflow: visible !important; }
#upq-chat .scroll-down-button-container, #upq-chat .message-buttons, #upq-chat .message-buttons-left,
#upq-chat .message-buttons-right, #upq-chat .copy-button, #upq-chat .icon-button-wrapper.top-panel { display: none !important; }
#upq-chat .bot-row { margin-top: 0 !important; padding-top: 0 !important; }
#upq-chat .user-row .message { padding-bottom: 4px !important; }
#upq-chat .placeholder-content, #upq-chat .placeholder, #upq-chat .upq-welcome, #upq-chat .prose { padding-left: 0 !important;
  padding-right: 0 !important; margin-left: 0 !important; }
#upq-chat .thought-group { border: 0 !important; background: none !important; padding: 0 !important; }
#upq-chat .thought-group * { border-color: transparent !important; }
#upq-chat .icon-button-wrapper, #upq-chat .icon-button { border: 0 !important; box-shadow: none !important; background: none !important; }
#upq-chat .thought-group button, #upq-chat .thought-group [role=button] { color: var(--upq-tinta) !important; font-weight: 600; }
#upq-chat .bot blockquote { border-left: 0 !important; margin: 12px 0 !important; padding: 0 0 0 0 !important; color: var(--body-text-color-subdued); }

/* Fuente al pie y folio */
.upq-fuente { display: block !important; margin-top: 6px; padding-top: 10px; border-top: 1px solid var(--upq-linea);
  font-size: .88rem; color: var(--body-text-color-subdued); animation: upq-entra 300ms var(--upq-ease) both; }
.upq-fuente a { color: var(--upq-tinta) !important; font-weight: 600; }
.upq-fuente--sin-info { color: var(--upq-rojo); font-weight: 600; }
.upq-folio { display: block !important; font-family: var(--upq-display); font-size: .8rem; letter-spacing: .02em;
  color: var(--body-text-color-subdued); }

/* Presentación (una sola entrada al cargar) */
.upq-welcome { padding: 40px 0 8px; max-width: 760px; margin: 0; text-align: left; }
.upq-welcome h2 { margin: 0 0 14px; font-family: var(--upq-display); font-size: clamp(2.2rem, 6vw, 3.3rem);
  font-weight: 600; line-height: 1.05; letter-spacing: -.015em; animation: upq-titulo 620ms var(--upq-ease) both; }
.upq-welcome p { color: var(--body-text-color-subdued); margin: 0; font-size: 1.08rem; max-width: 60ch;
  animation: upq-entra 520ms var(--upq-ease) 90ms both; }
.upq-welcome .upq-welcome__frecuentes { margin-top: 34px; font-family: var(--upq-display); font-weight: 600;
  font-size: 1.15rem; color: var(--body-text-color); }

/* Preguntas frecuentes: lista de texto, sin cajas */
#upq-chat .examples { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
  gap: 0 40px !important; max-width: 760px; margin: 0 !important; }
#upq-chat .examples button, #upq-chat .examples .example { background: none !important; border: 0 !important;
  border-bottom: 1px solid var(--upq-linea) !important; border-radius: 0 !important; box-shadow: none !important;
  padding: 9px 0 !important; text-align: left !important; justify-content: flex-start !important; min-height: 0 !important;
  font-size: .98rem !important; }
@media (hover: hover) and (pointer: fine) {
  #upq-chat .examples button:hover { color: var(--upq-tinta) !important; text-decoration: underline; text-underline-offset: 4px; }
}

/* Campo de pregunta y botones */
.submit-button { background: var(--upq-azul) !important; color: #fff !important; border-radius: 4px !important;
  font-family: var(--upq-display); font-weight: 600; padding: 0 18px !important; }
.dark .submit-button { background: #9fb1f4 !important; color: #0f1222 !important; }
#upq-nueva { white-space: nowrap; background: none !important; border: 0 !important; box-shadow: none !important;
  color: var(--upq-tinta) !important; text-decoration: underline; text-underline-offset: 3px; }
button { transition: background-color 150ms ease, color 150ms ease, transform 160ms var(--upq-ease) !important; }
button:active { transform: scale(.97); }

/* Pie del sitio */
#upq-pie { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 14px 40px; margin-top: 40px;
  padding: 26px 24px 30px; background: #233a8a; color: #fff; border-radius: 0; font-size: .88rem; }
.dark #upq-pie { background: #161f4d; }
#upq-pie strong { font-family: var(--upq-display); font-weight: 600; }
#upq-pie p { margin: 6px 0 0; color: #c9d1f2; }
#upq-pie a { color: #fff !important; }
.upq-pie__nota { max-width: 340px; }

/* Panel de ajustes */
#upq-info { display: grid; grid-template-columns: 1fr 1fr; border-top: 1px solid var(--upq-linea); }
.upq-dato { display: grid; gap: 2px; padding: 10px 2px; border-bottom: 1px solid var(--upq-linea); }
.upq-dato span { font-size: .78rem; color: var(--body-text-color-subdued); }
.upq-dato strong { font-size: .95rem; }

@keyframes upq-titulo { from { opacity: 0; transform: translateY(16px); filter: blur(6px); } }
@keyframes upq-entra { from { opacity: 0; transform: translateY(8px); } }
@keyframes upq-fade { from { opacity: 0; } }
@media (prefers-reduced-motion: reduce) {
  #upq-chat .message-row, .upq-fuente, .upq-welcome h2, .upq-welcome p { animation: upq-fade 200ms ease both; }
  button:active { transform: none; }
}
@media (max-width: 640px) {
  #upq-chat .examples { grid-template-columns: 1fr !important; }
}
"""

# Barlow Semi Condensed (licencia OFL) servida localmente: voz DIN donde no hay Bahnschrift (Android, Linux)
def _font_face(peso: int) -> str:
    ruta = (STATIC_DIR / "fonts" / f"barlow-semi-condensed-{peso}.woff2").as_posix()
    return (f'@font-face {{ font-family: "Barlow Semi Condensed"; font-weight: {peso}; font-display: swap; '
            f'src: url("/gradio_api/file={ruta}") format("woff2"); }}')


FUENTES = "\n".join(_font_face(peso) for peso in (600, 700)) + "\n"
CSS = FUENTES + CSS

BIENVENIDA = """
<div class="upq-welcome">
  <h2>Pregúntale a la UPQ</h2>
  <p>Trámites, costos, reinscripción, qué hacer si repruebas, transporte, titulación y más.
     Las respuestas salen de documentos oficiales de upq.mx y llevan su fuente; si algo no está publicado, te lo digo.</p>
  <p class="upq-welcome__frecuentes">Preguntas frecuentes</p>
</div>
"""

ENCABEZADO = f"""
<header id="upq-header">
  <span class="upq-marca" aria-hidden="true">UPQ</span>
  <div class="upq-header__texto">
    <h1>Universidad Politécnica de Querétaro</h1>
    <p>Servicios Estudiantiles · Asistente</p>
  </div>
</header>
"""

PIE = """
<footer id="upq-pie">
  <div>
    <strong>Universidad Politécnica de Querétaro</strong>
    <p>Carretera Estatal 420 S/N, El Marqués, Querétaro, C.P. 76240<br>
      Teléfono <a href="tel:+524421019000">442 101 9000</a> · <a href="https://www.upq.mx" target="_blank" rel="noopener">upq.mx</a></p>
  </div>
  <p class="upq-pie__nota">El asistente puede equivocarse. Verifica la información importante en upq.mx.</p>
</footer>
"""

INFO_MODELO = "".join(
    f'<div class="upq-dato"><span>{k}</span><strong>{v}</strong></div>'
    for k, v in [
        ("Algoritmo", bot.algoritmo),
        ("Intenciones", len(bot.respuestas)),
        ("Fragmentos oficiales", len(bot.buscador["fragmentos"])),
        ("Umbral recomendado", f"{bot.umbral:.2f}"),
        ("Umbral de búsqueda", f"{bot.umbral_busqueda:.2f}"),
    ]
)

# --------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------
with gr.Blocks(title="Asistente UPQ", analytics_enabled=False, fill_height=False) as demo:
    gr.HTML(ENCABEZADO)
    memoria = gr.State(None)   # memoria de la conversación (tema anterior, fragmentos ya mostrados)
    pendiente = gr.State("")   # pregunta enviada que se está respondiendo

    with gr.Sidebar(label="Ajustes", open=False, position="right"):
        gr.Markdown("### Ajustes")
        umbral = gr.Slider(
            0.0, 1.0, value=bot.umbral, step=0.05, label="Umbral de confianza",
            info="Si el clasificador tiene menos confianza, se busca en documentos oficiales o se pide reformular.",
        )
        detalles = gr.Checkbox(False, label="Mostrar detalles técnicos",
                               info="Intención, confianza y similitud en cada respuesta.")
        gr.Markdown("### Modelo")
        gr.HTML(f'<div id="upq-info">{INFO_MODELO}</div>')

    chat = gr.Chatbot(
        elem_id="upq-chat",
        show_label=False,
        placeholder=BIENVENIDA,
        examples=[{"text": t} for t in SUGERENCIAS],
        buttons=[],                      # sin iconos sueltos: la pagina se lee como texto
        layout="panel",
        min_height=420,
    )

    with gr.Row(equal_height=False):
        entrada = gr.Textbox(
            placeholder="Ej.: ¿cuánto cuesta reinscribirme?",
            show_label=False, container=False, scale=8, max_lines=6, max_length=500,
            submit_btn="Preguntar", autofocus=True,
        )
        nueva = gr.Button("Empezar de nuevo", scale=0, min_width=150, variant="secondary", elem_id="upq-nueva")

    gr.HTML(PIE)

    # 1) Al enviar, la pregunta se guarda y la caja se vacía al instante (sin cola),
    #    así lo que el alumno escriba mientras llega la respuesta no se mezcla ni se borra.
    # 2) Después se genera la respuesta.
    entradas = [pendiente, chat, umbral, detalles, memoria]
    salidas = [chat, memoria]
    entrada.submit(lambda t: (t, ""), entrada, [pendiente, entrada], queue=False).then(responder, entradas, salidas)
    chat.example_select(usar_sugerencia, None, pendiente, queue=False).then(responder, entradas, salidas)
    nueva.click(lambda: ([], "", None), None, [chat, entrada, memoria])


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=TEMA,
        css=CSS,
        favicon_path=AVATAR,
        allowed_paths=[str(STATIC_DIR)],
        footer_links=[],
    )
