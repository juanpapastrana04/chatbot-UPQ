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

from utilidades import (CONTROL, DATOS_PERSONALES, MENSAJE_LIMITE, MENSAJE_SIN_INFORMACION, MENSAJE_VERIFICAR, analizar, cortesia,
                        registrar_pendiente)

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


def respuesta_oficial(intencion: str, a: dict, prefijo: str = "") -> dict:
    f = fuentes.get(intencion, {})
    texto = f"{prefijo}\n\n{respuestas[intencion]}" if prefijo else respuestas[intencion]
    return {"rol": "assistant", "texto": texto, "fuente": (f.get("fuente_titulo"), f.get("fuente_url")), "detalle": detalle(a)}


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


def elegir(intencion: str | None) -> None:
    """Respuesta del usuario a "¿Tu pregunta es sobre ...?" (intencion=None: ninguna de las opciones)."""
    pendiente = st.session_state.por_confirmar
    st.session_state.por_confirmar = None
    if intencion:
        st.session_state.mensajes.append({"rol": "user", "texto": f"Sobre {fuentes[intencion]['tema']}."})
        st.session_state.mensajes.append(respuesta_oficial(intencion, pendiente["analisis"]))
    else:
        st.session_state.mensajes.append({"rol": "user", "texto": "No, es sobre otra cosa."})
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
    st.caption(" · ".join(sorted(v["tema"] for k, v in fuentes.items() if k not in CONTROL)))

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
    opciones = st.session_state.por_confirmar["opciones"]
    with st.chat_message("assistant"):
        if len(opciones) == 1:
            st.markdown(f"No estoy completamente seguro. ¿Tu pregunta es sobre **{fuentes[opciones[0]]['tema']}**?")
        else:
            temas = " o a ".join(f"**{fuentes[o]['tema']}**" for o in opciones)
            st.markdown(f"Tu pregunta puede referirse a varias cosas. ¿Te refieres a {temas}?")
        if ver_detalles:
            st.caption(detalle(a))
        if len(opciones) == 1:
            si, no, _ = st.columns([1, 1, 4])
            if si.button("Sí", type="primary", use_container_width=True):
                elegir(opciones[0])
                st.rerun()
            if no.button("No", use_container_width=True):
                elegir(None)
                st.rerun()
        else:
            for i, o in enumerate(opciones):
                if st.button(fuentes[o]["tema"].capitalize(), key=f"opcion{i}", type="primary" if i == 0 else "secondary"):
                    elegir(o)
                    st.rerun()
            if st.button("Ninguna de las dos", key="ninguna"):
                elegir(None)
                st.rerun()

pregunta = st.chat_input("Escribe tu pregunta sobre la UPQ", disabled=bool(st.session_state.por_confirmar), max_chars=500)
if pregunta:
    procesar(pregunta)
    st.rerun()
