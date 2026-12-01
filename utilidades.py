"""
Funciones compartidas por el notebook de entrenamiento y por app.py.

Así la pregunta se procesa EXACTAMENTE igual al entrenar y al responder:
    1. limpiar_texto(): minúsculas, sin acentos, sin signos y abreviaturas normalizadas.
    2. analizar():      TF-IDF -> modelo (probabilidad de cada intención) -> similitud
                        con los ejemplos de esa intención -> acción a tomar.

Acciones posibles (según los umbrales elegidos en el notebook):
    - "responder":     confianza alta y pregunta parecida a los ejemplos de la intención.
    - "confirmar":     confianza media: se pregunta al usuario "¿Tu pregunta es sobre ...?".
    - "no_responder":  confianza baja o pregunta poco parecida: mensaje de que no hay información.
"""

import csv
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

# Abreviaturas frecuentes al escribir -> forma estándar (normalización)
ABREVIATURAS = {
    "q": "que", "k": "que", "ke": "que", "xq": "porque", "pq": "porque", "porq": "porque",
    "x": "por", "d": "de", "tmb": "tambien", "porfa": "por favor", "cuatri": "cuatrimestre",
    "uni": "universidad", "info": "informacion", "pa": "para", "calif": "calificacion",
    "califs": "calificaciones", "tel": "telefono", "ing": "ingenieria", "lic": "licenciatura",
}

MENSAJE_SIN_INFORMACION = (
    "No cuento con información suficiente para responder esa pregunta. Te recomiendo comunicarte con el "
    "departamento correspondiente de la universidad para obtener información oficial: 442 101 9000 o upq.mx."
)

# Otras instituciones: el chatbot solo tiene información oficial de la UPQ
OTRAS_INSTITUCIONES = re.compile(
    r"\b(unam|ipn|politecnico nacional|tec de monterrey|tecnologico de monterrey|itesm|uaq|autonoma de queretaro|"
    r"uteq|tecnologica de queretaro|itq|anahuac|ibero|uvm|unitec|marista|cuauhtemoc|udg|buap|uam)\b"
)

SALUDOS = re.compile(r"^(hola|holi|buenas|buenos dias|buenas tardes|buenas noches|que tal|hey)\b")
DESPEDIDAS = re.compile(r"^(gracias|muchas gracias|adios|bye|hasta luego|nos vemos|ok gracias)\b")


def limpiar_texto(texto: str) -> str:
    """Minúsculas, sin acentos, sin signos de puntuación, espacios normalizados y abreviaturas expandidas."""
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")   # quita acentos
    texto = re.sub(r"[^a-z0-9ñ\s]", " ", texto)                            # quita signos
    palabras = [ABREVIATURAS.get(p, p) for p in texto.split()]
    return " ".join(palabras)


def cortesia(texto: str) -> str | None:
    """Respuesta a un saludo o despedida corta (no es una pregunta sobre la UPQ)."""
    limpio = limpiar_texto(texto)
    if len(limpio.split()) > 4:
        return None
    if SALUDOS.match(limpio):
        return "¡Hola! Soy el asistente de la UPQ. Pregúntame sobre carreras, admisión, inscripción, becas, trámites, costos, titulación y más."
    if DESPEDIDAS.match(limpio):
        return "¡Con gusto! Si tienes otra duda, aquí estaré. La información oficial siempre está en upq.mx."
    return None


def analizar(pregunta: str, modelo, vectorizador, referencias: dict, umbrales: dict) -> dict:
    """Clasifica la pregunta y decide qué hacer con ella.

    referencias: {"X": matriz TF-IDF de las preguntas de entrenamiento, "y": sus intenciones}
    umbrales:    {"responder": float, "confirmar": float, "similitud": float}
    """
    limpio = limpiar_texto(pregunta)
    if not limpio:
        return {"accion": "no_responder", "intencion": None, "confianza": 0.0, "similitud": 0.0,
                "motivo": "pregunta vacía"}

    x = vectorizador.transform([limpio])
    probs = modelo.predict_proba(x)[0]
    i = int(np.argmax(probs))
    intencion = str(modelo.classes_[i])
    confianza = float(probs[i])

    # Segunda validación: ¿la pregunta se parece a los ejemplos de ESA intención?
    # Los vectores TF-IDF están normalizados, así que el producto punto es la similitud coseno.
    ejemplos = referencias["X"][np.asarray(referencias["y"]) == intencion]
    similitud = float((ejemplos @ x.T).toarray().max()) if ejemplos.shape[0] else 0.0

    if OTRAS_INSTITUCIONES.search(limpio):
        accion, motivo = "no_responder", "pregunta sobre otra institución"
    elif confianza < umbrales["confirmar"]:
        accion, motivo = "no_responder", "confianza baja"
    elif similitud < umbrales["similitud"]:
        accion, motivo = "no_responder", "poco parecida a las preguntas de esa intención"
    elif confianza >= umbrales["responder"]:
        accion, motivo = "responder", "confianza alta"
    else:
        accion, motivo = "confirmar", "confianza media"
    return {"accion": accion, "intencion": intencion, "confianza": confianza, "similitud": similitud, "motivo": motivo}


def registrar_pendiente(ruta: Path, pregunta: str, analisis: dict) -> None:
    """Guarda en un CSV la pregunta que el chatbot no pudo contestar, para revisarla y reentrenar después."""
    nuevo = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["fecha", "pregunta", "intencion_probable", "confianza", "similitud", "motivo"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), pregunta, analisis.get("intencion") or "",
                    f"{analisis.get('confianza', 0):.3f}", f"{analisis.get('similitud', 0):.3f}", analisis.get("motivo", "")])
