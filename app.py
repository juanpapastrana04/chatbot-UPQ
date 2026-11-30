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
ETIQUETAS = {
    "intencion": ("oficial", "✓ Respuesta oficial"),
    "busqueda": ("doc", "🔎 Encontrado en documentos oficiales"),
    "fallback": ("fallback", "⚠ Sin información"),
    "fuera_de_tema": ("fallback", "🚫 Fuera de tema"),
    "detalles": ("doc", "📚 Más detalles del tema"),
}

SUGERENCIAS = [
    ("🎓", "¿Qué carreras ofrece la UPQ?"),
    ("🚌", "¿A qué hora pasa la ruta de Pedro Escobedo?"),
    ("💳", "¿Cuánto cuesta la reinscripción?"),
    ("📝", "Reprobé una materia, ¿qué hago?"),
    ("🪪", "Perdí mi credencial, ¿qué hago?"),
    ("📅", "¿Cuándo son las vacaciones de invierno?"),
]


def texto_respuesta(d: dict, detalles: bool) -> str:
    """Arma el Markdown principal de la respuesta: etiqueta, texto, fuente y detalles técnicos."""
    partes = []
    es_cortesia = d["tipo"] == "intencion" and d["intencion"] in ("saludo", "despedida", "mas_detalles")
    if not es_cortesia:
        clase, etiqueta = ETIQUETAS[d["tipo"]]
        partes.append(f'<span class="upq-badge upq-badge--{clase}">{etiqueta}</span>')
    if d.get("uso_contexto"):
        partes.append("_↪ Entendí que sigues hablando del tema anterior._")
    if d["tipo"] in ("busqueda", "detalles") and d.get("titulo"):
        partes.append(f"**{d['titulo']}**")
    partes.append(d["respuesta"])
    # Fragmentos muy parecidos a la pregunta: se muestran directo, como cita del documento
    for r in d["relacionados"]:
        if r.get("destacado"):
            partes.append(f"> **📍 {r['titulo']}**\n>\n> {r['texto']}\n>\n> — [{r['fuente_titulo']}]({r['fuente_url']})")
    if d["fuentes"]:
        fuentes = " · ".join(f"[{f['titulo']}]({f['url']})" for f in d["fuentes"])
        partes.append(f"📄 **Fuente:** {fuentes}")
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


def mensaje_relacionados(d: dict) -> gr.ChatMessage | None:
    """Fragmentos relacionados (no destacados) como sección desplegable, cerrada por defecto."""
    otros = [r for r in d["relacionados"] if not r.get("destacado")]
    if not otros:
        return None
    cuerpo = "\n\n".join(
        f"**{r['titulo']}**\n\n{r['texto']}\n\n[{r['fuente_titulo']}]({r['fuente_url']})"
        for r in otros
    )
    metadata = {"title": f"📚 Más información de documentos oficiales ({len(otros)})", "status": "done"}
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

    historial = historial + [gr.ChatMessage(role="user", content=mensaje)]
    d = bot.responder(mensaje[:500], umbral=umbral, contexto=contexto)
    contexto = d["contexto"]

    # Efecto de escritura: la respuesta aparece por partes
    completo = texto_respuesta(d, detalles)
    palabras = completo.split(" ")
    paso = max(1, len(palabras) // 40)
    for i in range(paso, len(palabras) + paso, paso):
        parcial = " ".join(palabras[:i])
        yield historial + [gr.ChatMessage(role="assistant", content=parcial)], contexto
        time.sleep(0.015)

    historial = historial + [gr.ChatMessage(role="assistant", content=completo)]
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

TEMA = gr.themes.Soft(
    primary_hue=AZUL_UPQ,
    secondary_hue="red",
    neutral_hue="slate",
    radius_size="lg",
    font=["Segoe UI", "system-ui", "-apple-system", "Roboto", "sans-serif"],
    font_mono=["Cascadia Code", "Consolas", "ui-monospace", "monospace"],
).set(
    body_background_fill="#f6f7fb",
    body_background_fill_dark="#0e1120",
    block_background_fill="#ffffff",
    block_background_fill_dark="#171b2f",
    button_primary_background_fill="*primary_700",
    button_primary_background_fill_hover="*primary_600",
    button_primary_background_fill_dark="*primary_400",
    button_primary_text_color_dark="#0e1120",
)

CSS = """
.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }
footer { display: none !important; }

/* Encabezado */
#upq-header { display: flex; align-items: center; gap: 14px; padding: 6px 4px 2px; }
#upq-header img { width: 46px; height: 46px; border-radius: 14px; box-shadow: 0 6px 18px rgba(35,58,138,.25); }
#upq-header h1 { margin: 0; font-size: 1.35rem; font-weight: 700; letter-spacing: -.01em; }
#upq-header p { margin: 2px 0 0; opacity: .7; font-size: .9rem; }
#upq-header .local { margin-left: auto; display: inline-flex; align-items: center; gap: 8px; font-size: .8rem;
  padding: 6px 12px; border-radius: 999px; background: rgba(31,122,77,.10); color: #1f7a4d; font-weight: 600; }
#upq-header .local::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
.dark #upq-header .local { color: #5ccf95; background: rgba(92,207,149,.12); }

/* Chat */
#upq-chat { border-radius: 20px !important; }
.upq-badge { display: inline-block; font-size: .78rem; font-weight: 600; padding: 2px 10px; border-radius: 999px; }
.upq-badge--oficial { background: #e9edf9; color: #233a8a; }
.upq-badge--doc { background: rgba(31,122,77,.12); color: #1f7a4d; }
.upq-badge--fallback { background: #fff4e2; color: #a15c07; }
.dark .upq-badge--oficial { background: #1f2747; color: #9aadf5; }
.dark .upq-badge--doc { background: rgba(92,207,149,.14); color: #5ccf95; }
.dark .upq-badge--fallback { background: #33270f; color: #f0b45a; }

/* Bienvenida */
.upq-welcome { text-align: center; padding: 8px 12px; }
.upq-welcome img { display: block; margin: 0 auto; width: 64px; height: 64px; border-radius: 20px; box-shadow: 0 12px 32px rgba(35,58,138,.28); }
.upq-foot { text-align: center; font-size: .8rem; opacity: .7; }
.upq-welcome h2 { margin: 16px 0 6px; font-size: 1.7rem; font-weight: 650; letter-spacing: -.02em; }
.upq-welcome h2 span { background: linear-gradient(90deg, #233a8a, #b3263a); -webkit-background-clip: text; background-clip: text; color: transparent; }
.dark .upq-welcome h2 span { background: linear-gradient(90deg, #7d95f0, #ef6b7e); -webkit-background-clip: text; background-clip: text; }
.upq-welcome p { opacity: .7; margin: 0 auto; max-width: 520px; }

/* Panel de ajustes */
#upq-info { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.upq-dato { display: grid; gap: 2px; padding: 10px 12px; border-radius: 12px; background: rgba(35,58,138,.06); }
.dark .upq-dato { background: rgba(125,149,240,.10); }
.upq-dato span { font-size: .7rem; text-transform: uppercase; letter-spacing: .05em; opacity: .65; font-weight: 600; }
.upq-dato strong { font-size: .95rem; }
"""

BIENVENIDA = f"""
<div class="upq-welcome">
  <img src="/gradio_api/file={AVATAR}" alt="">
  <h2><span>Hola</span>, ¿en qué te puedo ayudar?</h2>
  <p>Pregúntame sobre carreras, trámites, transporte, becas, titulación y más.
     Respondo con información oficial de upq.mx.</p>
</div>
"""

ENCABEZADO = f"""
<div id="upq-header">
  <img src="/gradio_api/file={AVATAR}" alt="Logo UPQ">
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
        gr.Markdown("### ⚙️ Ajustes")
        umbral = gr.Slider(
            0.0, 1.0, value=bot.umbral, step=0.05, label="Umbral de confianza",
            info="Si el clasificador tiene menos confianza, se busca en documentos oficiales o se pide reformular.",
        )
        detalles = gr.Checkbox(False, label="Mostrar detalles técnicos",
                               info="Intención, confianza y similitud en cada respuesta.")
        gr.Markdown("### 🧠 Modelo")
        gr.HTML(f'<div id="upq-info">{INFO_MODELO}</div>')

    chat = gr.Chatbot(
        elem_id="upq-chat",
        show_label=False,
        avatar_images=(None, AVATAR),
        placeholder=BIENVENIDA,
        examples=[{"text": t, "display_text": f"{icono}  {t}"} for icono, t in SUGERENCIAS],
        buttons=["copy"],
        layout="bubble",
        scale=1,
        min_height=420,
    )

    with gr.Row(equal_height=False):
        entrada = gr.Textbox(
            placeholder="Escribe tu pregunta sobre la UPQ…",
            show_label=False, container=False, scale=8, max_lines=6, max_length=500,
            submit_btn=True, autofocus=True,
        )
        nueva = gr.Button("🗑️ Nueva", scale=0, min_width=110, variant="secondary")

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
