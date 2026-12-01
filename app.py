"""
Asistente UPQ - interfaz en Streamlit.

Este archivo solo:
  1. Carga el modelo entrenado (models/*.pkl y models/umbrales.json).
  2. Recibe la pregunta del usuario.
  3. Aplica la lógica de confianza y fallback:
       - confianza alta  -> responde con la respuesta oficial y su fuente;
       - confianza media -> pregunta "¿Tu pregunta es sobre ...?" (Sí / No);
       - confianza baja o pregunta poco parecida -> "No cuento con información suficiente..."
         y guarda la pregunta en data/preguntas_pendientes.csv.
  4. Devuelve la respuesta en una ventana de chat.

El entrenamiento está en notebooks/entrenamiento.ipynb. Todo corre localmente.

Ejecutar:
    streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from utilidades import MENSAJE_SIN_INFORMACION, analizar, cortesia, registrar_pendiente

RAIZ = Path(__file__).resolve().parent
PENDIENTES = RAIZ / "data" / "preguntas_pendientes.csv"

st.set_page_config(page_title="Asistente UPQ", page_icon=":material/school:", layout="centered")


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
    respuestas = corpus.groupby("intencion")["respuesta"].first().to_dict()
    fuentes = pd.read_csv(RAIZ / "data" / "fuentes.csv").set_index("intencion").to_dict("index")
    return modelo, vectorizador, referencias, umbrales, respuestas, fuentes


try:
    modelo, vectorizador, referencias, umbrales, respuestas, fuentes = cargar()
except FileNotFoundError as e:
    st.error(f"No se encontró {Path(e.filename).name}. Ejecuta primero notebooks/entrenamiento.ipynb.")
    st.stop()

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []          # historial: {"rol", "texto", "fuente", "detalle"}
    st.session_state.por_confirmar = None   # {"pregunta", "analisis"} cuando la confianza es media


# --------------------------------------------------------------------------
# Lógica de respuesta
# --------------------------------------------------------------------------
def detalle(a: dict) -> str:
    return f"intención: {a['intencion']} · confianza: {a['confianza']:.0%} · similitud: {a['similitud']:.2f} · {a['motivo']}"


def respuesta_oficial(a: dict) -> dict:
    f = fuentes.get(a["intencion"], {})
    return {"rol": "assistant", "texto": respuestas[a["intencion"]],
            "fuente": (f.get("fuente_titulo"), f.get("fuente_url")), "detalle": detalle(a)}


def sin_informacion(pregunta: str, a: dict) -> dict:
    registrar_pendiente(PENDIENTES, pregunta, a)
    return {"rol": "assistant", "texto": MENSAJE_SIN_INFORMACION, "detalle": detalle(a) if a.get("intencion") else None}


def procesar(pregunta: str) -> None:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    texto_cortesia = cortesia(pregunta)
    if texto_cortesia:
        st.session_state.mensajes.append({"rol": "assistant", "texto": texto_cortesia})
        return
    a = analizar(pregunta, modelo, vectorizador, referencias, umbrales)
    if a["accion"] == "responder":
        st.session_state.mensajes.append(respuesta_oficial(a))
    elif a["accion"] == "confirmar":
        st.session_state.por_confirmar = {"pregunta": pregunta, "analisis": a}
    else:
        st.session_state.mensajes.append(sin_informacion(pregunta, a))


def confirmar(si: bool) -> None:
    pendiente = st.session_state.por_confirmar
    st.session_state.por_confirmar = None
    tema = fuentes[pendiente["analisis"]["intencion"]]["tema"]
    st.session_state.mensajes.append({"rol": "user", "texto": f"Sí, sobre {tema}." if si else "No, es sobre otra cosa."})
    if si:
        st.session_state.mensajes.append(respuesta_oficial(pendiente["analisis"]))
    else:
        registrar_pendiente(PENDIENTES, pendiente["pregunta"], {**pendiente["analisis"], "motivo": "el usuario no confirmó el tema"})
        st.session_state.mensajes.append({"rol": "assistant", "texto": "Entendido. ¿Puedes escribir tu pregunta de otra forma? "
                                          "También puedes llamar al 442 101 9000 o consultar upq.mx."})


# --------------------------------------------------------------------------
# Barra lateral
# --------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Asistente UPQ")
    st.caption("Universidad Politécnica de Querétaro")
    if st.button("Nueva conversación", icon=":material/refresh:", use_container_width=True):
        st.session_state.mensajes, st.session_state.por_confirmar = [], None
        st.rerun()
    ver_detalles = st.toggle("Mostrar detalles técnicos", help="Intención detectada, confianza y similitud de cada respuesta.")

    st.divider()
    st.markdown("**Temas que conozco**")
    st.caption(" · ".join(sorted(v["tema"] for v in fuentes.values())))

    st.divider()
    st.markdown("**Modelo**")
    st.caption(
        f"{umbrales['algoritmo']} con TF-IDF · {umbrales['intenciones']} intenciones · {umbrales['preguntas']} preguntas  \n"
        f"F1 macro: {umbrales['f1_cv']:.2f} (validación cruzada) · {umbrales['f1_prueba']:.2f} (prueba)  \n"
        f"Responde desde {umbrales['responder']:.0%} de confianza · confirma desde {umbrales['confirmar']:.0%} · "
        f"similitud mínima {umbrales['similitud']:.2f}"
    )
    n_pendientes = max(0, sum(1 for _ in open(PENDIENTES, encoding="utf-8")) - 1) if PENDIENTES.exists() else 0
    st.caption(f"Preguntas sin respuesta guardadas: {n_pendientes}")
    st.caption("Todo se ejecuta en esta computadora, sin servicios en la nube.")


# --------------------------------------------------------------------------
# Ventana de chat
# --------------------------------------------------------------------------
st.title("Asistente UPQ")
st.caption("Responde con información oficial de la Universidad Politécnica de Querétaro. Si no tiene un dato confirmado, te lo dice.")

if not st.session_state.mensajes and not st.session_state.por_confirmar:
    st.markdown("**Prueba con alguna de estas preguntas:**")
    ejemplos = ["¿Qué carreras ofrece la UPQ?", "¿Dónde puedo consultar mis calificaciones?",
                "¿Cómo puedo solicitar una beca?", "¿Cuánto cuesta la reinscripción?"]
    columnas = st.columns(2)
    for i, ejemplo in enumerate(ejemplos):
        if columnas[i % 2].button(ejemplo, use_container_width=True, key=f"ejemplo{i}"):
            procesar(ejemplo)
            st.rerun()

for m in st.session_state.mensajes:
    with st.chat_message(m["rol"]):
        st.markdown(m["texto"])
        if m.get("fuente") and m["fuente"][1]:
            st.caption(f"Fuente oficial: [{m['fuente'][0]}]({m['fuente'][1]})")
        if ver_detalles and m.get("detalle"):
            st.caption(m["detalle"])

if st.session_state.por_confirmar:
    a = st.session_state.por_confirmar["analisis"]
    with st.chat_message("assistant"):
        st.markdown(f"No estoy completamente seguro. ¿Tu pregunta es sobre **{fuentes[a['intencion']]['tema']}**?")
        if ver_detalles:
            st.caption(detalle(a))
        si, no, _ = st.columns([1, 1, 4])
        if si.button("Sí", type="primary", use_container_width=True):
            confirmar(True)
            st.rerun()
        if no.button("No", use_container_width=True):
            confirmar(False)
            st.rerun()

pregunta = st.chat_input("Escribe tu pregunta sobre la UPQ", disabled=bool(st.session_state.por_confirmar), max_chars=500)
if pregunta:
    procesar(pregunta)
    st.rerun()
