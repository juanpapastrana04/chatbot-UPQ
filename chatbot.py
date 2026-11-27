"""
Logica del Chatbot UPQ (compartida por app.py y el notebook).

Flujo de respuesta:
  1. Clasificador de intenciones (TF-IDF + modelo elegido en el notebook).
     Si la confianza >= umbral -> respuesta oficial de esa intencion.
  2. Si no, busqueda en la base de conocimiento (fragmentos de documentos
     oficiales de upq.mx) con un clasificador KNN (k vecinos, distancia coseno)
     sobre vectores TF-IDF: cada fragmento es una clase.
     Si la similitud >= umbral de busqueda -> se muestra el fragmento.
  3. Si tampoco, mensaje de respaldo (fallback).

Aqui NO se entrena nada: solo se cargan los .pkl generados por el notebook.
"""

import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

UMBRAL_POR_DEFECTO = 0.40          # solo si el modelo no trae umbral_recomendado_
UMBRAL_BUSQUEDA_POR_DEFECTO = 0.20  # solo si el buscador no trae su umbral

# Si el clasificador "duda" (confianza menor a esto) y hay un fragmento muy parecido
# (similitud >= FACTOR_FRAGMENTO_FUERTE x umbral de busqueda), gana el fragmento.
CONFIANZA_DUDOSA = 0.60
FACTOR_FRAGMENTO_FUERTE = 2.0

MENSAJE_FALLBACK = (
    "Perdón, no encontré información sobre eso. Puedo ayudarte con **carreras, admisión, costos, becas, "
    "ubicación, contacto, horarios, calendario escolar, transporte, servicio social, estadías, titulación, "
    "trámites y facturación**. ¿Podrías reformular tu pregunta? También puedes consultar https://www.upq.mx "
    "o llamar al 442 101 9000."
)


# --------------------------------------------------------------------------
# Limpieza de texto (la misma para entrenar y para predecir)
# --------------------------------------------------------------------------
def limpiar_texto(texto: str) -> str:
    """Minusculas, sin acentos, sin puntuacion y espacios normalizados."""
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


# --------------------------------------------------------------------------
# Clasificador de intenciones
# --------------------------------------------------------------------------
def predecir(texto: str, modelo, vectorizador):
    """Devuelve (intencion, confianza) para un texto."""
    x = vectorizador.transform([limpiar_texto(texto)])

    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(x)[0]
    else:
        # Modelos sin predict_proba: softmax sobre los puntajes de decision
        puntajes = np.atleast_1d(modelo.decision_function(x)[0])
        if puntajes.size == 1:
            puntajes = np.array([-puntajes[0], puntajes[0]])
        e = np.exp(puntajes - puntajes.max())
        probs = e / e.sum()

    idx = int(np.argmax(probs))
    return str(modelo.classes_[idx]), float(probs[idx])


# --------------------------------------------------------------------------
# Busqueda en la base de conocimiento
# --------------------------------------------------------------------------
def buscar(texto: str, buscador: dict, k: int = 3):
    """Devuelve los k fragmentos mas parecidos como lista de dicts con 'similitud'.

    buscador["knn"] es un KNeighborsClassifier (metric="cosine") entrenado con un
    vector TF-IDF por fragmento y la etiqueta = posicion del fragmento. Sus k vecinos
    mas cercanos son los fragmentos mas parecidos; similitud = 1 - distancia coseno.
    """
    q = buscador["vectorizador"].transform([limpiar_texto(texto)])
    distancias, filas = buscador["knn"].kneighbors(q, n_neighbors=k)
    # filas -> filas de entrenamiento; etiquetas[fila] -> fragmento al que pertenece
    etiquetas = buscador["etiquetas"]
    return [
        {**buscador["fragmentos"][etiquetas[f]], "similitud": float(1.0 - d)}
        for d, f in zip(distancias[0], filas[0])
    ]


# --------------------------------------------------------------------------
# Chatbot completo
# --------------------------------------------------------------------------
class Chatbot:
    """Carga los artefactos entrenados y responde preguntas."""

    def __init__(self, models_dir: Path = MODELS_DIR, data_dir: Path = DATA_DIR):
        self.modelo = joblib.load(models_dir / "modelo.pkl")
        self.vectorizador = joblib.load(models_dir / "vectorizador.pkl")
        self.buscador = joblib.load(models_dir / "buscador.pkl")

        corpus = pd.read_csv(data_dir / "corpus_upq.csv")
        self.respuestas = corpus.groupby("intencion")["respuesta"].first().to_dict()

        fuentes = pd.read_csv(data_dir / "fuentes_intenciones.csv").fillna("")
        self.fuentes = {
            f.intencion: {"titulo": f.fuente_titulo, "url": f.fuente_url}
            for f in fuentes.itertuples() if f.fuente_url
        }

        self.umbral = float(getattr(self.modelo, "umbral_recomendado_", UMBRAL_POR_DEFECTO))
        self.umbral_busqueda = float(self.buscador.get("umbral", UMBRAL_BUSQUEDA_POR_DEFECTO))
        self.algoritmo = getattr(self.modelo, "nombre_algoritmo_", type(self.modelo).__name__)

    def responder(self, texto: str, umbral: float | None = None) -> dict:
        umbral = self.umbral if umbral is None else umbral
        intencion, confianza = predecir(texto, self.modelo, self.vectorizador)
        resultados = buscar(texto, self.buscador, k=3)
        relevantes = [r for r in resultados if r["similitud"] >= self.umbral_busqueda]

        base = {"intencion": intencion, "confianza": round(confianza, 4)}

        fragmento_fuerte = bool(relevantes) and (
            relevantes[0]["similitud"] >= FACTOR_FRAGMENTO_FUERTE * self.umbral_busqueda
        )
        clasificador_duda = confianza < CONFIANZA_DUDOSA

        # 1) Intencion con confianza suficiente (salvo que dude y haya un fragmento muy especifico)
        if confianza >= umbral and intencion in self.respuestas and not (clasificador_duda and fragmento_fuerte):
            fuente = self.fuentes.get(intencion)
            # Saludos y despedidas no llevan documentos
            relacionados = [] if intencion in ("saludo", "despedida") else [_publico(r) for r in relevantes[:2]]
            # Si un fragmento es muy parecido a la pregunta, la interfaz lo muestra abierto
            for r in relacionados:
                r["destacado"] = r["similitud"] >= FACTOR_FRAGMENTO_FUERTE * self.umbral_busqueda
            return {
                **base,
                "tipo": "intencion",
                "respuesta": self.respuestas[intencion],
                "fuentes": [fuente] if fuente else [],
                "relacionados": relacionados,
            }

        # 2) Busqueda en documentos oficiales
        if relevantes:
            mejor = relevantes[0]
            return {
                **base,
                "tipo": "busqueda",
                "respuesta": mejor["texto"],
                "titulo": mejor["titulo"],
                "similitud": round(mejor["similitud"], 4),
                "fuentes": [{"titulo": mejor["fuente_titulo"], "url": mejor["fuente_url"]}],
                "relacionados": [_publico(r) for r in relevantes[1:]],
            }

        # 3) Fallback
        return {**base, "tipo": "fallback", "respuesta": MENSAJE_FALLBACK, "fuentes": [], "relacionados": []}


def _publico(fragmento: dict) -> dict:
    """Campos de un fragmento que se envian a la interfaz."""
    return {
        "titulo": fragmento["titulo"],
        "texto": fragmento["texto"],
        "fuente_titulo": fragmento["fuente_titulo"],
        "fuente_url": fragmento["fuente_url"],
        "similitud": round(fragmento["similitud"], 4),
    }
