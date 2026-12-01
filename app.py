"""
Asistente Virtual UPQ - interfaz en Streamlit.

Este archivo solo:
  1. Carga el modelo entrenado (models/*.pkl y models/umbrales.json).
  2. Recibe la pregunta del usuario.
  3. Aplica la lógica de confianza y fallback (utilidades.analizar):
       - confianza alta  -> respuesta oficial de la intención y su fuente;
       - confianza media o pregunta ambigua -> pide aclarar SOLO entre temas relacionados;
       - confianza baja, pregunta ajena o poco parecida -> "No cuento con información suficiente..."
         y guarda la pregunta en data/preguntas_pendientes.csv.
  4. Devuelve la respuesta en una ventana de chat.

El entrenamiento está en notebooks/entrenamiento.ipynb. Todo corre localmente.

Ejecutar:
    streamlit run app.py
"""

import base64
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from utilidades import (CONTROL, DATOS_PERSONALES, MENSAJE_LIMITE, MENSAJE_SIN_INFORMACION, MENSAJE_VERIFICAR, analizar,
                        cortesia, registrar_pendiente)

RAIZ = Path(__file__).resolve().parent
PENDIENTES = RAIZ / "data" / "preguntas_pendientes.csv"
LOGO = RAIZ / "static" / "logo_upq.svg"        # logotipo oficial, tomado de upq.mx sin modificar
PENDIENTE = "Pendiente de validación oficial:"

# Preguntas frecuentes de la pantalla de bienvenida, agrupadas por tema
FRECUENTES = {
    "Transporte escolar": ["¿Qué rutas de transporte tiene la UPQ?", "¿Cuánto cuesta el transporte escolar?"],
    "Grupos y horarios": ["¿Dónde puedo consultar los grupos disponibles?", "¿Cómo doy de alta mis materias?"],
    "Trámites y pagos": ["¿Cuánto cuesta la reinscripción?", "¿Cómo puedo solicitar una constancia de estudios?"],
    "Vida universitaria": ["¿Cómo puedo solicitar una beca?", "¿Qué carreras ofrece la UPQ?"],
}

st.set_page_config(page_title="Asistente Virtual UPQ", page_icon=str(LOGO) if LOGO.exists() else ":material/school:",
                   layout="centered", initial_sidebar_state="collapsed")


# --------------------------------------------------------------------------
# Identidad visual (colores institucionales verificados en upq.mx y en su logotipo: #002D72 y #BA0C2F)
# --------------------------------------------------------------------------
def logo_html(alto: int) -> str:
    if not LOGO.exists():
        return ""
    datos = base64.b64encode(LOGO.read_bytes()).decode()
    return f'<img src="data:image/svg+xml;base64,{datos}" alt="Logotipo de la Universidad Politécnica de Querétaro" style="height:{alto}px;width:auto">'


st.markdown("""
<style>
:root { --upq-azul: #002D72; --upq-azul-2: #0A2D74; --upq-rojo: #BA0C2F; --upq-fondo: #F4F6FA; --upq-linea: #DCE1EB;
        --upq-texto: #16203A; --upq-tenue: #5A6378; }
.block-container { padding-top: 3.4rem; padding-bottom: 6rem; max-width: 860px; }
header[data-testid="stHeader"] { background: transparent; }
::selection { background: rgba(0, 45, 114, .18); }

/* Encabezado institucional */
.upq-barra { display: flex; align-items: center; gap: 14px; padding: 14px 18px; border-radius: 14px;
             background: var(--upq-azul); color: #fff; box-shadow: 0 6px 20px rgba(0, 45, 114, .18); }
.upq-barra .upq-logo { background: #fff; border-radius: 10px; padding: 6px 8px; display: flex; line-height: 0; }
.upq-barra h1 { color: #fff; font-size: 1.35rem; margin: 0; padding: 0; font-weight: 700; letter-spacing: -.01em; }
.upq-barra p { margin: 2px 0 0; color: #C9D4EC; font-size: .86rem; }
.upq-barra .upq-estado { margin-left: auto; font-size: .76rem; color: #C9D4EC; display: flex; align-items: center; gap: 6px;
                         white-space: nowrap; }
.upq-barra .upq-estado::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: #4CC38A; }
.upq-franja { height: 4px; border-radius: 0 0 4px 4px; background: var(--upq-rojo); margin: -4px 14px 0; }

/* Bienvenida */
.upq-bienvenida { text-align: center; padding: 26px 8px 8px; }
.upq-bienvenida h2 { color: var(--upq-azul); font-size: 1.7rem; margin: 12px 0 6px; font-weight: 700; }
.upq-bienvenida p { color: var(--upq-tenue); max-width: 560px; margin: 0 auto; }
.upq-grupo { font-weight: 700; color: var(--upq-azul); font-size: .82rem; text-transform: uppercase; letter-spacing: .04em;
             margin: 16px 0 6px; padding-bottom: 4px; border-bottom: 2px solid var(--upq-rojo); width: fit-content; }

/* Mensajes: usuario a la derecha en azul; asistente a la izquierda en tarjeta blanca con borde azul */
[data-testid="stChatMessage"] { border-radius: 14px; padding: 12px 16px; margin-bottom: 10px; }
[data-testid="stChatMessage"]:has(.upq-rol-usuario) {
    flex-direction: row-reverse; background: var(--upq-azul); color: #fff;
    width: fit-content; max-width: 85%; margin-left: auto; box-sizing: border-box; }
[data-testid="stChatMessage"]:has(.upq-rol-usuario) p { color: #fff; text-align: right; }
[data-testid="stChatMessage"]:has(.upq-rol-asistente) {
    background: #fff; border: 1px solid var(--upq-linea); border-left: 4px solid var(--upq-azul);
    box-shadow: 0 2px 10px rgba(22, 32, 58, .06); max-width: 94%; box-sizing: border-box; }
[data-testid="stChatMessage"]:has(.upq-rol-asistente) [data-testid="stChatMessageAvatarCustom"] { background: var(--upq-azul); color: #fff; }
[data-testid="stChatMessage"]:has(.upq-rol-usuario) [data-testid="stChatMessageAvatarCustom"] { background: var(--upq-rojo); color: #fff; }
.upq-rol-usuario, .upq-rol-asistente { display: none; }
[data-testid="stElementContainer"]:has(.upq-rol-usuario:only-child),
[data-testid="stElementContainer"]:has(.upq-rol-asistente:only-child) { display: none; }
.upq-fuente { font-size: .82rem; color: var(--upq-tenue); border-top: 1px solid var(--upq-linea); margin-top: 8px; padding-top: 6px; }
.upq-fuente a { color: var(--upq-azul); font-weight: 600; }
.upq-pendiente { font-size: .82rem; background: #FFF6E5; border: 1px solid #F2D49B; color: #6B4A00; border-radius: 8px;
                 padding: 6px 10px; margin-top: 8px; }
.upq-sin-info { font-size: .82rem; color: var(--upq-rojo); font-weight: 600; margin-top: 6px; }

/* Indicador de procesamiento */
.upq-escribiendo { display: inline-flex; align-items: center; gap: 8px; color: var(--upq-tenue); font-size: .9rem; }
.upq-escribiendo span { width: 7px; height: 7px; border-radius: 50%; background: var(--upq-azul); opacity: .3;
                        animation: upq-punto 1s infinite ease-in-out; }
.upq-escribiendo span:nth-child(2) { animation-delay: .15s; } .upq-escribiendo span:nth-child(3) { animation-delay: .3s; }
@keyframes upq-punto { 0%, 80%, 100% { opacity: .3; transform: translateY(0); } 40% { opacity: 1; transform: translateY(-3px); } }

/* Cuadro de pregunta */
[data-testid="stChatInput"] { border: 1.5px solid var(--upq-azul); border-radius: 14px; }
[data-testid="stChatInputSubmitButton"] { background: var(--upq-azul) !important; color: #fff !important; border-radius: 10px; }

/* Botones (preguntas frecuentes y aclaraciones) */
.stButton button { border-radius: 10px; border: 1px solid var(--upq-linea); text-align: left; justify-content: flex-start;
                   transition: border-color .15s ease, background-color .15s ease, transform .12s ease; }
.stButton button:hover { border-color: var(--upq-azul); color: var(--upq-azul); background: #F1F4FB; }
.stButton button:active { transform: scale(.98); }
.stButton button[kind="primary"] { background: var(--upq-azul); border-color: var(--upq-azul); color: #fff; }

.upq-pie { text-align: center; color: var(--upq-tenue); font-size: .78rem; margin-top: 18px; }
@media (max-width: 640px) {
  .upq-barra { padding: 10px 12px; } .upq-barra h1 { font-size: 1.1rem; } .upq-barra p, .upq-barra .upq-estado { display: none; }
  [data-testid="stChatMessage"]:has(.upq-rol-usuario) { max-width: 92%; }
  [data-testid="stChatMessage"]:has(.upq-rol-asistente) { max-width: 100%; }
}
@media (prefers-reduced-motion: reduce) { .upq-escribiendo span { animation: none; opacity: .6; } }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Carga del modelo (una sola vez)
# --------------------------------------------------------------------------
@st.cache_resource
def cargar():
    modelos = RAIZ / "models"
    modelo = joblib.load(modelos / "modelo.pkl")
    vectorizador = joblib.load(modelos / "vectorizador.pkl")
    referencias = joblib.load(modelos / "referencias.pkl")
    umbrales = json.loads((modelos / "umbrales.json").read_text(encoding="utf-8"))
    corpus = pd.read_csv(RAIZ / "data" / "corpus_upq.csv")
    respuestas = corpus.groupby("intencion")["respuesta"].first().to_dict()   # una respuesta oficial por intención
    fuentes = pd.read_csv(RAIZ / "data" / "fuentes.csv").fillna("").set_index("intencion").to_dict("index")
    return modelo, vectorizador, referencias, umbrales, respuestas, fuentes


try:
    modelo, vectorizador, referencias, umbrales, respuestas, fuentes = cargar()
except FileNotFoundError as e:
    st.error(f"No se encontró {Path(e.filename).name}. Ejecuta primero notebooks/entrenamiento.ipynb.")
    st.stop()

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []          # historial: {"rol", "texto", "fuente", "detalle", "sin_info"}
    st.session_state.por_confirmar = None   # {"pregunta", "analisis", "opciones"} cuando hay que aclarar
    st.session_state.por_procesar = None    # pregunta recibida que falta responder (muestra el indicador)


# --------------------------------------------------------------------------
# Lógica de respuesta
# --------------------------------------------------------------------------
def detalle(a: dict) -> str:
    return f"intención: {a['intencion']} · confianza: {a['confianza']:.0%} · similitud: {a['similitud']:.2f} · {a['motivo']}"


def respuesta_oficial(intencion: str, a: dict, prefijo: str = "") -> dict:
    """La respuesta SIEMPRE se toma de la intención detectada (o elegida por el usuario), nunca de otra."""
    f = fuentes.get(intencion, {})
    texto = f"{prefijo}\n\n{respuestas[intencion]}" if prefijo else respuestas[intencion]
    return {"rol": "assistant", "texto": texto, "fuente": (f.get("fuente_titulo"), f.get("fuente_url")), "detalle": detalle(a)}


def sin_informacion(pregunta: str, a: dict) -> dict:
    registrar_pendiente(PENDIENTES, pregunta, a)
    return {"rol": "assistant", "texto": MENSAJE_SIN_INFORMACION, "sin_info": True,
            "detalle": detalle(a) if a.get("intencion") else None}


def procesar(pregunta: str) -> None:
    texto_cortesia = cortesia(pregunta)
    if texto_cortesia:
        st.session_state.mensajes.append({"rol": "assistant", "texto": texto_cortesia})
        return
    a = analizar(pregunta, modelo, vectorizador, referencias, umbrales)
    mensajes = st.session_state.mensajes
    if a["accion"] == "responder":
        mensajes.append(respuesta_oficial(a["intencion"], a))
    elif a["accion"] == "verificar":          # la pregunta afirma algo: no se acepta, se da lo oficial
        mensajes.append(respuesta_oficial(a["intencion"], a, prefijo=MENSAJE_VERIFICAR))
    elif a["accion"] == "multiple":           # dos dudas en una pregunta: se responden las dos
        for i in a["intenciones"]:
            mensajes.append(respuesta_oficial(i, a, prefijo=f"**Sobre {fuentes[i]['tema']}:**"))
    elif a["accion"] == "privado":            # datos personales o trámites: no hay acceso
        mensajes.append(respuesta_oficial(DATOS_PERSONALES, a))
    elif a["accion"] == "limite":             # intento de cambiar las reglas o pedir algo inventado/privado
        mensajes.append({"rol": "assistant", "texto": MENSAJE_LIMITE, "detalle": detalle(a) if a.get("intencion") else None})
        registrar_pendiente(PENDIENTES, pregunta, a)
    elif a["accion"] in ("confirmar", "aclarar"):
        st.session_state.por_confirmar = {"pregunta": pregunta, "analisis": a, "opciones": a["opciones"] or [a["intencion"]]}
    else:
        mensajes.append(sin_informacion(pregunta, a))


def recibir(pregunta: str) -> None:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    st.session_state.por_procesar = pregunta


def elegir(intencion: str | None) -> None:
    """Respuesta del usuario a la aclaración (intencion=None: ninguna de las opciones)."""
    pendiente = st.session_state.por_confirmar
    st.session_state.por_confirmar = None
    if intencion:
        st.session_state.mensajes.append({"rol": "user", "texto": f"Sobre {fuentes[intencion]['tema']}."})
        st.session_state.mensajes.append(respuesta_oficial(intencion, pendiente["analisis"]))
    else:
        st.session_state.mensajes.append({"rol": "user", "texto": "No, es sobre otra cosa."})
        registrar_pendiente(PENDIENTES, pendiente["pregunta"], {**pendiente["analisis"], "motivo": "el usuario no confirmó el tema"})
        st.session_state.mensajes.append({"rol": "assistant", "texto": "Entendido. ¿Puedes escribir tu pregunta de otra forma? "
                                          "También puedes llamar al 442 101 9000 o consultar upq.mx.", "sin_info": True})


def mostrar_mensaje(m: dict, ver_detalles: bool) -> None:
    avatar = ":material/person:" if m["rol"] == "user" else ":material/school:"
    with st.chat_message(m["rol"], avatar=avatar):
        st.markdown(f'<span class="upq-rol-{"usuario" if m["rol"] == "user" else "asistente"}"></span>', unsafe_allow_html=True)
        texto = m["texto"]
        pendiente = ""
        if PENDIENTE in texto:                  # lo no verificado se separa y se resalta
            texto, pendiente = texto.split(PENDIENTE, 1)
        st.markdown(texto.strip())
        if pendiente:
            st.markdown(f'<div class="upq-pendiente"><b>Pendiente de validación oficial:</b> {pendiente.strip()}</div>',
                        unsafe_allow_html=True)
        if m.get("fuente") and m["fuente"][1]:
            st.markdown(f'<div class="upq-fuente">Fuente oficial: <a href="{m["fuente"][1]}" target="_blank">{m["fuente"][0]}</a></div>',
                        unsafe_allow_html=True)
        if m.get("sin_info"):
            st.markdown('<div class="upq-sin-info">Sin información oficial para esta pregunta</div>', unsafe_allow_html=True)
        if ver_detalles and m.get("detalle"):
            st.caption(m["detalle"])


# --------------------------------------------------------------------------
# Barra lateral
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f'<div style="text-align:center">{logo_html(70)}</div>', unsafe_allow_html=True)
    st.subheader("Asistente Virtual UPQ")
    if st.button("Nueva conversación", icon=":material/refresh:", use_container_width=True):
        st.session_state.mensajes, st.session_state.por_confirmar, st.session_state.por_procesar = [], None, None
        st.rerun()
    ver_detalles = st.toggle("Mostrar detalles técnicos", help="Intención detectada, confianza y similitud de cada respuesta.")
    st.divider()
    st.markdown("**Temas que conozco**")
    st.caption(" · ".join(sorted(v["tema"] for k, v in fuentes.items() if k not in CONTROL)))
    st.divider()
    st.markdown("**Modelo**")
    st.caption(
        f"{umbrales['algoritmo']} con TF-IDF · {umbrales['intenciones']} temas · {umbrales['preguntas']} preguntas  \n"
        f"F1 macro: {umbrales['f1_cv']:.2f} (validación cruzada) · {umbrales['f1_prueba']:.2f} (prueba)  \n"
        f"Responde desde {umbrales['responder']:.0%} de confianza · aclara desde {umbrales['confirmar']:.0%}"
    )
    n_pendientes = max(0, sum(1 for _ in open(PENDIENTES, encoding="utf-8")) - 1) if PENDIENTES.exists() else 0
    st.caption(f"Preguntas sin respuesta guardadas: {n_pendientes}")


# --------------------------------------------------------------------------
# Encabezado
# --------------------------------------------------------------------------
st.markdown(f"""
<div class="upq-barra">
  <div class="upq-logo">{logo_html(44)}</div>
  <div><h1>Asistente Virtual UPQ</h1><p>Universidad Politécnica de Querétaro · Servicios Estudiantiles</p></div>
  <div class="upq-estado">Modelo local</div>
</div>
<div class="upq-franja"></div>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Pantalla de bienvenida
# --------------------------------------------------------------------------
if not st.session_state.mensajes and not st.session_state.por_confirmar:
    st.markdown(f"""
    <div class="upq-bienvenida">
      {logo_html(96)}
      <h2>¿En qué te puedo ayudar?</h2>
      <p>Respondo dudas de estudiantes y aspirantes con información oficial de la UPQ. Si un dato no está publicado,
         te lo digo y te indico a dónde acudir.</p>
    </div>
    """, unsafe_allow_html=True)
    columnas = st.columns(2)
    for n, (grupo, preguntas) in enumerate(FRECUENTES.items()):
        with columnas[n % 2]:
            st.markdown(f'<div class="upq-grupo">{grupo}</div>', unsafe_allow_html=True)
            for i, p in enumerate(preguntas):
                if st.button(p, key=f"frecuente_{n}_{i}", use_container_width=True):
                    recibir(p)
                    st.rerun()

# --------------------------------------------------------------------------
# Conversación
# --------------------------------------------------------------------------
for m in st.session_state.mensajes:
    mostrar_mensaje(m, ver_detalles)

if st.session_state.por_procesar:              # indicador de procesamiento y respuesta
    with st.chat_message("assistant", avatar=":material/school:"):
        st.markdown('<span class="upq-rol-asistente"></span><div class="upq-escribiendo"><span></span><span></span><span></span> '
                    'Buscando en la información oficial…</div>', unsafe_allow_html=True)
        time.sleep(0.5)
    pregunta = st.session_state.por_procesar
    st.session_state.por_procesar = None
    procesar(pregunta)
    st.rerun()

if st.session_state.por_confirmar:
    a = st.session_state.por_confirmar["analisis"]
    opciones = st.session_state.por_confirmar["opciones"]
    with st.chat_message("assistant", avatar=":material/school:"):
        st.markdown('<span class="upq-rol-asistente"></span>', unsafe_allow_html=True)
        if len(opciones) == 1:
            st.markdown(f"No estoy completamente seguro. ¿Tu pregunta es sobre **{fuentes[opciones[0]]['tema']}**?")
        else:
            temas = " o sobre ".join(f"**{fuentes[o]['tema']}**" for o in opciones)
            st.markdown(f"Tu pregunta puede referirse a más de un tema. ¿Es sobre {temas}?")
        if ver_detalles:
            st.caption(detalle(a))
        etiquetas = ["Sí"] if len(opciones) == 1 else [fuentes[o]["tema"].capitalize() for o in opciones]
        columnas = st.columns(len(opciones) + 1)
        for i, (o, etiqueta) in enumerate(zip(opciones, etiquetas)):
            if columnas[i].button(etiqueta, key=f"opcion{i}", type="primary", use_container_width=True):
                elegir(o)
                st.rerun()
        if columnas[-1].button("No" if len(opciones) == 1 else "Ninguno", key="ninguna", use_container_width=True):
            elegir(None)
            st.rerun()

pregunta = st.chat_input("Escribe tu pregunta sobre la UPQ…", disabled=bool(st.session_state.por_confirmar), max_chars=500)
if pregunta:
    recibir(pregunta)
    st.rerun()

st.markdown('<div class="upq-pie">El asistente puede equivocarse. Verifica la información importante en '
            '<a href="https://www.upq.mx" target="_blank">upq.mx</a> o al 442 101 9000. Todo se ejecuta localmente.</div>',
            unsafe_allow_html=True)
