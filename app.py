"""
Chatbot UPQ - Interfaz de chat para alumnos.

Este archivo SOLO hace tres cosas:
  1. Carga el modelo y el vectorizador ya entrenados (models/*.pkl).
  2. Predice la intencion de la pregunta del alumno.
  3. Si la confianza es baja, responde con un mensaje de respaldo (fallback).

El entrenamiento vive en notebooks/entrenamiento.ipynb.

Ejecutar:
    streamlit run app.py
"""

import os
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Configuracion
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("UPQ_MODELS_DIR", BASE_DIR / "models"))
DATA_DIR = Path(os.environ.get("UPQ_DATA_DIR", BASE_DIR / "data"))

RUTA_MODELO = MODELS_DIR / "modelo.pkl"
RUTA_VECTORIZADOR = MODELS_DIR / "vectorizador.pkl"
RUTA_CORPUS = DATA_DIR / "corpus_upq.csv"

UMBRAL_POR_DEFECTO = 0.30  # solo si el modelo no trae umbral_recomendado_

MENSAJE_FALLBACK = (
    "Perdón, no estoy seguro de haber entendido tu pregunta. "
    "Puedo ayudarte con temas como **carreras, admisión, costos, becas, "
    "ubicación, contacto, horarios, calendario escolar, servicio social, "
    "estadías, titulación y trámites/constancias**. "
    "¿Podrías reformularla? También puedes consultar https://www.upq.mx"
)

SUGERENCIAS = [
    ("🎓", "¿Qué carreras ofrece la UPQ?"),
    ("📝", "¿Cómo es el proceso de admisión?"),
    ("💰", "¿Cuánto cuesta la inscripción?"),
    ("📍", "¿Dónde está la universidad?"),
]


# --------------------------------------------------------------------------
# Limpieza de texto (DEBE ser identica a la usada en el notebook)
# --------------------------------------------------------------------------
def limpiar_texto(texto: str) -> str:
    """Minusculas, sin acentos, sin puntuacion y espacios normalizados."""
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = re.sub(r"[^a-z0-9ñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


# --------------------------------------------------------------------------
# Carga de artefactos (se cachea para no recargar en cada mensaje)
# --------------------------------------------------------------------------
@st.cache_resource
def cargar_artefactos():
    faltantes = [p for p in (RUTA_MODELO, RUTA_VECTORIZADOR, RUTA_CORPUS) if not p.exists()]
    if faltantes:
        return None, None, None, faltantes

    modelo = joblib.load(RUTA_MODELO)
    vectorizador = joblib.load(RUTA_VECTORIZADOR)
    corpus = pd.read_csv(RUTA_CORPUS)
    # Una respuesta oficial por intencion
    respuestas = (
        corpus.dropna(subset=["respuesta"])
        .groupby("intencion")["respuesta"]
        .first()
        .to_dict()
    )
    return modelo, vectorizador, respuestas, []


def predecir(texto: str, modelo, vectorizador):
    """Devuelve (intencion, confianza) para un texto."""
    x = vectorizador.transform([limpiar_texto(texto)])

    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(x)[0]
    else:
        # LinearSVC no tiene predict_proba: convertimos los puntajes con softmax
        puntajes = np.atleast_1d(modelo.decision_function(x)[0])
        if puntajes.size == 1:  # caso binario
            puntajes = np.array([-puntajes[0], puntajes[0]])
        e = np.exp(puntajes - puntajes.max())
        probs = e / e.sum()

    idx = int(np.argmax(probs))
    return modelo.classes_[idx], float(probs[idx])


def responder(texto: str, modelo, vectorizador, respuestas, umbral: float):
    intencion, confianza = predecir(texto, modelo, vectorizador)
    if confianza < umbral or intencion not in respuestas:
        return MENSAJE_FALLBACK, intencion, confianza, True
    return respuestas[intencion], intencion, confianza, False


# --------------------------------------------------------------------------
# Estilos (look tipo asistente conversacional)
# --------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:wght@400;500&display=swap');

:root {
    --fondo: #F7F6F2;
    --panel: #FFFFFF;
    --borde: #E4E1D8;
    --texto: #2B2A27;
    --tenue: #75736C;
    --acento: #233A8A;        /* azul institucional UPQ */
    --acento-suave: #E8ECF7;
    --rojo-upq: #B3263A;      /* rojo institucional UPQ */
    --burbuja-usuario: #ECE9E1;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background: var(--fondo) !important;
    color: var(--texto);
    font-family: 'Inter', system-ui, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
    background: #EFEDE6 !important;
    border-right: 1px solid var(--borde);
}

/* Columna central angosta, como un chat */
.block-container {
    max-width: 760px !important;
    padding-top: 2.5rem !important;
    padding-bottom: 7rem !important;
}

/* Saludo inicial */
.saludo {
    text-align: center;
    margin: 12vh 0 1.5rem 0;
}
.saludo .logo {
    display: inline-flex; align-items: center; justify-content: center;
    width: 52px; height: 52px; border-radius: 14px;
    background: var(--acento); color: #fff;
    border-bottom: 4px solid var(--rojo-upq);
    font-weight: 600; font-size: 1.05rem; letter-spacing: .5px;
    margin-bottom: 1rem;
}
.saludo h1 {
    font-family: 'Source Serif 4', Georgia, serif;
    font-weight: 400; font-size: 2.2rem; color: var(--texto);
    margin: 0;
}
.saludo p { color: var(--tenue); margin-top: .4rem; }

/* Botones de sugerencia */
div[data-testid="stHorizontalBlock"] .stButton > button {
    width: 100%;
    background: var(--panel);
    border: 1px solid var(--borde);
    border-radius: 12px;
    color: var(--texto);
    text-align: left;
    padding: .75rem 1rem;
    font-size: .92rem;
    transition: border-color .15s, background .15s;
}
div[data-testid="stHorizontalBlock"] .stButton > button:hover {
    border-color: var(--acento);
    background: var(--acento-suave);
    color: var(--texto);
}

/* Mensajes */
[data-testid="stChatMessage"] {
    background: transparent !important;
    padding: .4rem 0 !important;
    gap: .75rem;
}
/* Mensaje del alumno: burbuja a la derecha */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: var(--burbuja-usuario);
    border-radius: 18px;
    padding: .6rem 1rem;
    max-width: 80%;
    margin-left: auto;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] {
    display: none;
}
[data-testid="stChatMessageContent"] p { line-height: 1.6; font-size: 1rem; }

/* Avatar del asistente */
[data-testid="stChatMessageAvatarAssistant"] {
    background: var(--acento) !important;
    color: #fff !important;
    border-radius: 8px !important;
}

/* Etiqueta de depuracion */
.meta {
    display: inline-block;
    font-size: .75rem; color: var(--tenue);
    background: var(--panel); border: 1px solid var(--borde);
    border-radius: 999px; padding: .1rem .6rem; margin-top: .3rem;
}
.meta.fallback { color: #9A4B00; border-color: #F0D2B0; background: #FFF6EC; }

/* Caja de entrada fija abajo */
[data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {
    background: var(--fondo) !important;
}
[data-testid="stChatInput"] {
    background: var(--panel) !important;
    border: 1px solid var(--borde) !important;
    border-radius: 18px !important;
    box-shadow: 0 2px 12px rgba(0,0,0,.05);
}
[data-testid="stChatInput"]:focus-within { border-color: var(--acento) !important; }
[data-testid="stChatInput"] textarea { font-size: 1rem !important; color: var(--texto) !important; }
[data-testid="stChatInputSubmitButton"] {
    background: var(--acento) !important; border-radius: 10px !important; color: #fff !important;
}

.aviso-pie {
    text-align: center; color: var(--tenue); font-size: .75rem; margin-top: .5rem;
}
</style>
"""


# --------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Asistente UPQ", page_icon="🎓", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)

    modelo, vectorizador, respuestas, faltantes = cargar_artefactos()

    if "mensajes" not in st.session_state:
        st.session_state.mensajes = []

    # ---- Barra lateral ----
    with st.sidebar:
        st.markdown("### 🎓 Asistente UPQ")
        if st.button("＋  Nueva conversación", use_container_width=True):
            st.session_state.mensajes = []
            st.rerun()

        st.divider()
        # El notebook guarda el umbral recomendado dentro del modelo
        umbral_inicial = float(getattr(modelo, "umbral_recomendado_", UMBRAL_POR_DEFECTO))
        umbral = st.slider(
            "Umbral de confianza",
            min_value=0.0, max_value=1.0, value=umbral_inicial, step=0.05,
            help="Si la confianza del modelo es menor a este valor, se responde con el mensaje de respaldo.",
        )
        modo_debug = st.toggle("Mostrar intención y confianza", value=False)

        st.divider()
        algoritmo = getattr(modelo, "nombre_algoritmo_", "scikit-learn")
        st.caption(
            f"Modelo local: TF-IDF + {algoritmo}. "
            "Sin APIs externas. Información oficial: upq.mx"
        )

    # ---- Si faltan archivos, avisar y salir ----
    if faltantes:
        st.markdown(
            '<div class="saludo"><div class="logo">UPQ</div>'
            "<h1>Asistente UPQ</h1></div>",
            unsafe_allow_html=True,
        )
        st.warning(
            "Aún no se encuentra el modelo entrenado. Faltan estos archivos:\n\n"
            + "\n".join(f"- `{p.relative_to(BASE_DIR) if p.is_relative_to(BASE_DIR) else p}`" for p in faltantes)
            + "\n\nEjecuta `notebooks/entrenamiento.ipynb` para generarlos."
        )
        return

    # ---- Pantalla de bienvenida (sin mensajes aún) ----
    pregunta_sugerida = None
    if not st.session_state.mensajes:
        st.markdown(
            '<div class="saludo"><div class="logo">UPQ</div>'
            "<h1>¿En qué te puedo ayudar?</h1>"
            "<p>Pregúntame sobre carreras, admisión, becas, trámites y más.</p></div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(2)
        for i, (icono, texto) in enumerate(SUGERENCIAS):
            if cols[i % 2].button(f"{icono}  {texto}", key=f"sug_{i}"):
                pregunta_sugerida = texto

    # ---- Historial ----
    for m in st.session_state.mensajes:
        with st.chat_message(m["rol"], avatar="🎓" if m["rol"] == "assistant" else None):
            st.markdown(m["contenido"])
            if modo_debug and m.get("intencion"):
                clase = "meta fallback" if m["fallback"] else "meta"
                etiqueta = "fallback · " if m["fallback"] else ""
                st.markdown(
                    f'<span class="{clase}">{etiqueta}{m["intencion"]} · {m["confianza"]:.0%}</span>',
                    unsafe_allow_html=True,
                )

    # ---- Entrada ----
    pregunta = st.chat_input("Escribe tu pregunta...") or pregunta_sugerida
    st.markdown(
        '<div class="aviso-pie">Las respuestas pueden contener errores. '
        "Verifica la información en upq.mx</div>",
        unsafe_allow_html=True,
    )

    if pregunta:
        st.session_state.mensajes.append({"rol": "user", "contenido": pregunta})
        respuesta, intencion, confianza, es_fallback = responder(
            pregunta, modelo, vectorizador, respuestas, umbral
        )
        st.session_state.mensajes.append({
            "rol": "assistant",
            "contenido": respuesta,
            "intencion": intencion,
            "confianza": confianza,
            "fallback": es_fallback,
        })
        st.rerun()


if __name__ == "__main__":
    main()
