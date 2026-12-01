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
# Sello de cada respuesta: de dónde sale la información, o que no hay información oficial
SELLOS = {
    "intencion": ("azul", "Respuesta oficial"),
    "busqueda": ("azul", "Documento oficial"),
    "detalles": ("azul", "Documento oficial"),
    "fallback": ("rojo", "Sin información oficial"),
    "fuera_de_tema": ("rojo", "Sin información oficial"),
}

SUGERENCIAS = [
    "¿Qué carreras ofrece la UPQ?",
    "¿Cuánto cuesta la reinscripción?",
    "Reprobé una materia, ¿qué hago?",
    "¿A qué hora pasa la ruta de Pedro Escobedo?",
    "Perdí mi credencial, ¿qué hago?",
    "¿Cuándo son las vacaciones de invierno?",
]


def texto_respuesta(d: dict, detalles: bool) -> str:
    """Arma el Markdown de la respuesta: texto, citas, sello de la fuente y detalles técnicos."""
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
    if not es_cortesia:
        color, etiqueta = SELLOS[d["tipo"]]
        fuentes = "".join(
            f'<a href="{f["url"]}" target="_blank" rel="noopener">{f["titulo"]}</a>' for f in d["fuentes"]
        )
        partes.append(f'<span class="upq-sello upq-sello--{color}"><b>{etiqueta}</b>{fuentes}</span>')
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


def encabezado_folio(historial: list) -> str:
    """Cada respuesta es un folio numerado de la ventanilla: "Folio 003 · Servicios Estudiantiles · 23:10"."""
    def es_respuesta(m) -> bool:
        rol = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else None)
        meta = getattr(m, "metadata", None) if not isinstance(m, dict) else m.get("metadata")
        return rol == "assistant" and not (meta or {}).get("title")
    numero = 1 + sum(es_respuesta(m) for m in historial)
    return (f'<span class="upq-folio"><b>Folio {numero:03d}</b><span>Servicios Estudiantiles · UPQ</span>'
            f'<time>{time.strftime("%H:%M")}</time></span>\n\n')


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

    folio = encabezado_folio(historial)
    historial = historial + [gr.ChatMessage(role="user", content=mensaje)]
    d = bot.responder(mensaje[:500], umbral=umbral, contexto=contexto)
    contexto = d["contexto"]

    # Efecto de escritura: el folio aparece completo y el texto por partes
    completo = texto_respuesta(d, detalles)
    palabras = completo.split(" ")
    paso = max(1, len(palabras) // 40)
    for i in range(paso, len(palabras) + paso, paso):
        parcial = " ".join(palabras[:i])
        yield historial + [gr.ChatMessage(role="assistant", content=folio + parcial)], contexto
        time.sleep(0.015)

    historial = historial + [gr.ChatMessage(role="assistant", content=folio + completo)]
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
    body_background_fill="#f3f5f9",
    body_background_fill_dark="#0d1020",
    body_text_color="#141a2e",
    body_text_color_dark="#e8eaf4",
    block_background_fill="#ffffff",
    block_background_fill_dark="#161a2e",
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

# "Folio oficial": banda azul UPQ arriba; cada respuesta es una hoja con el sello de su fuente.
CSS = """
:root { --upq-display: "Bahnschrift", "DIN Alternate", "DIN 2014", "Roboto Condensed", "Segoe UI", sans-serif; --upq-azul: #233a8a; --upq-rojo: #b3263a; --upq-tinta: #233a8a; --upq-ease: cubic-bezier(.23, 1, .32, 1); }
.dark { --upq-tinta: #93a6f2; --upq-rojo: #f0788a; }
.gradio-container { max-width: 1000px !important; margin: 0 auto !important; font-variant-numeric: tabular-nums; }
footer { display: none !important; }
::selection { background: rgba(35, 58, 138, .22); }

/* Banda institucional */
#upq-header { display: flex; align-items: center; gap: 14px; padding: 16px 20px; border-radius: 8px;
  background: var(--upq-azul); color: #fff; }
.dark #upq-header { background: #18245a; }
#upq-header h1 { margin: 0; font-family: var(--upq-display); font-size: 1.35rem; font-weight: 600; color: #fff; }
#upq-header p { margin: 2px 0 0; color: #c4cdf0; font-size: .88rem; }
#upq-header .local { margin-left: auto; display: inline-flex; align-items: center; gap: 8px; font-size: .8rem;
  color: #c4cdf0; white-space: nowrap; }
#upq-header .local::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: #6fd6a2; }
.upq-marca { display: grid; place-items: center; flex: none; width: 42px; height: 42px; border-radius: 8px;
  background: #fff; color: #233a8a; font-size: 13px; font-weight: 800; line-height: 1; letter-spacing: .04em;
  box-shadow: inset 0 -5px 0 #b3263a; }

/* Hoja de la respuesta */
#upq-chat { border-radius: 8px !important; }
#upq-chat .bot { border: 1px solid var(--block-border-color) !important; border-radius: 3px !important;
  box-shadow: 0 1px 2px rgba(18, 26, 56, .05), 0 4px 14px rgba(18, 26, 56, .05) !important; }
/* La pregunta del alumno: nota con tinte azul, no burbuja de mensajería */
#upq-chat .user { border-radius: 6px !important; background: var(--color-accent-soft) !important;
  color: var(--body-text-color) !important; border: 0 !important; }
#upq-chat .user * { color: var(--body-text-color) !important; }

/* Encabezado de folio de cada respuesta */
.upq-folio { display: flex !important; align-items: baseline; gap: 10px; flex-wrap: wrap; padding-bottom: 8px;
  border-bottom: 1px solid var(--block-border-color); font-size: .8rem; color: var(--body-text-color-subdued); }
.upq-folio b { font-family: var(--upq-display); font-weight: 600; font-size: .9rem; color: var(--upq-tinta); letter-spacing: .02em; }
.upq-folio time { margin-left: auto; font-family: var(--upq-display); }

/* Índice de preguntas frecuentes (ejemplos del chat) como lista de documento */
#upq-chat .examples { display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
  gap: 0 32px !important; max-width: 680px; margin: 0 auto !important; border-top: 2px solid var(--upq-tinta); }
#upq-chat .examples button, #upq-chat .examples .example { background: none !important; border: 0 !important;
  border-bottom: 1px solid var(--block-border-color) !important; border-radius: 0 !important; box-shadow: none !important;
  padding: 10px 0 !important; text-align: left !important; justify-content: flex-start !important; min-height: 0 !important; }
@media (hover: hover) and (pointer: fine) {
  #upq-chat .examples button:hover { color: var(--upq-tinta) !important; text-decoration: underline; text-underline-offset: 3px; }
}
#upq-chat .bot blockquote { border-left: 0 !important; margin: 10px 0 !important; padding: 10px 14px !important;
  background: var(--color-accent-soft); border-radius: 4px; }

/* Sello de la fuente (firma visual): se estampa al aparecer */
.upq-sello { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; margin-top: 4px;
  padding: 5px 12px; border: 1.5px solid var(--upq-tinta); border-radius: 4px; color: var(--upq-tinta);
  transform: rotate(-1deg); transform-origin: left center; animation: upq-sello 220ms var(--upq-ease) both; }
.upq-sello--rojo { border-color: var(--upq-rojo); color: var(--upq-rojo); }
.upq-sello b { font-size: .72rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; }
.upq-sello a { color: inherit !important; font-size: .82rem; font-weight: 600; text-decoration: none; }
.upq-sello a + a::before { content: "· "; }
@media (hover: hover) and (pointer: fine) { .upq-sello a:hover { text-decoration: underline; } }
@keyframes upq-sello { from { opacity: 0; transform: rotate(-3deg) scale(1.06); } to { opacity: 1; transform: rotate(-1deg) scale(1); } }

/* Bienvenida */
.upq-welcome { padding: 8px 0 18px; max-width: 680px; margin: 0 auto; }
.upq-welcome h2 { margin: 0 0 10px; font-family: var(--upq-display); font-size: 1.85rem; font-weight: 600; line-height: 1.15; }
.upq-welcome p { color: var(--body-text-color-subdued); margin: 0; }
.upq-foot { text-align: center; font-size: .8rem; color: var(--body-text-color-subdued); }

/* Botones: respuesta al presionar */
button { transition: background-color 150ms ease, border-color 150ms ease, transform 160ms var(--upq-ease) !important; }
button:active { transform: scale(.97); }
#upq-nueva { white-space: nowrap; }
.submit-button { background: var(--upq-azul) !important; color: #fff !important; border-radius: 4px !important;
  font-family: var(--upq-display); font-weight: 600; padding: 0 16px !important; }
.dark .submit-button { background: #93a6f2 !important; color: #0d1020 !important; }

/* Panel de ajustes */
#upq-info { display: grid; grid-template-columns: 1fr 1fr; border-top: 1px solid var(--block-border-color); }
.upq-dato { display: grid; gap: 2px; padding: 10px 2px; border-bottom: 1px solid var(--block-border-color); }
.upq-dato span { font-size: .78rem; color: var(--body-text-color-subdued); }
.upq-dato strong { font-size: .95rem; }

@media (prefers-reduced-motion: reduce) {
  .upq-sello { animation: upq-fade 150ms ease both; }
  button:active { transform: none; }
}
@keyframes upq-fade { from { opacity: 0; } }
@media (max-width: 640px) {
  #upq-header { padding: 12px 14px; }
  #upq-header .local { display: none; }
}
"""

BIENVENIDA = f"""
<div class="upq-welcome">
  <h2>Ventanilla virtual de Servicios Estudiantiles</h2>
  <p>Escribe tu duda como se la dirías a alguien de la ventanilla. Cada respuesta sale con su número de folio
     y el sello del documento oficial que la respalda; si no hay información oficial, te lo digo.</p>
</div>
"""

ENCABEZADO = f"""
<div id="upq-header">
  <span class="upq-marca" aria-hidden="true">UPQ</span>
  <div>
    <h1>Asistente UPQ</h1>
    <p>Universidad Politécnica de Querétaro · Servicios estudiantiles</p>
  </div>
  <span class="local">Modelo local · {bot.algoritmo}</span>
</div>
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
with gr.Blocks(title="Asistente UPQ", analytics_enabled=False, fill_height=True) as demo:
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
        buttons=["copy"],
        layout="bubble",
        scale=1,
        min_height=420,
    )

    with gr.Row(equal_height=False):
        entrada = gr.Textbox(
            placeholder="Escribe tu pregunta sobre la UPQ…",
            show_label=False, container=False, scale=8, max_lines=6, max_length=500,
            submit_btn="Preguntar", autofocus=True,
        )
        nueva = gr.Button("Nueva conversación", scale=0, min_width=190, variant="secondary", elem_id="upq-nueva")

    gr.HTML(
        '<p class="upq-foot">El asistente puede equivocarse. Verifica la información importante en '
        '<a href="https://www.upq.mx" target="_blank" rel="noopener">upq.mx</a>.</p>'
    )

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
