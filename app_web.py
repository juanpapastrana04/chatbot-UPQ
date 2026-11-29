"""
Asistente UPQ - versión web extendida (Flask + HTML/CSS/JS propios).

La interfaz oficial de la entrega es app.py (Gradio). Esta versión es un extra con
historial, modo oscuro y diseño propio; usa exactamente el mismo chatbot.py.

Este archivo SOLO:
  1. Carga el chatbot ya entrenado (chatbot.py lee los .pkl de models/).
  2. Sirve la interfaz web (static/).
  3. Expone la API que usa la interfaz:
       GET  /api/info  -> datos del modelo para la interfaz
       POST /api/chat  -> {"mensaje": "...", "umbral": 0.3, "contexto": {...}} -> respuesta del chatbot
                          (el "contexto" es la memoria de la conversación que devolvió la respuesta anterior)

El entrenamiento vive en notebooks/entrenamiento.ipynb. Todo corre local: no usa APIs externas.

Ejecutar:
    python app_web.py
y abrir http://localhost:5000
"""

import sys

from flask import Flask, jsonify, request, send_from_directory

from chatbot import BASE_DIR, Chatbot

MAX_CARACTERES = 500
STATIC_DIR = BASE_DIR / "static"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

try:
    bot = Chatbot()
except FileNotFoundError as e:
    sys.exit(
        f"No se encontró un archivo necesario: {e.filename}\n"
        "Ejecuta primero notebooks/entrenamiento.ipynb para generar models/*.pkl."
    )


@app.get("/")
def inicio():
    return send_from_directory(STATIC_DIR, "index.html")


@app.get("/api/info")
def info():
    return jsonify({
        "algoritmo": bot.algoritmo,
        "umbral": bot.umbral,
        "umbral_busqueda": bot.umbral_busqueda,
        "intenciones": sorted(bot.respuestas),
        "fragmentos": len(bot.buscador["fragmentos"]),
    })


@app.post("/api/chat")
def chat():
    datos = request.get_json(silent=True) or {}
    mensaje = str(datos.get("mensaje", "")).strip()
    if not mensaje:
        return jsonify({"error": "El mensaje está vacío."}), 400
    if len(mensaje) > MAX_CARACTERES:
        return jsonify({"error": f"El mensaje no puede pasar de {MAX_CARACTERES} caracteres."}), 400

    umbral = datos.get("umbral")
    try:
        umbral = None if umbral is None else min(max(float(umbral), 0.0), 1.0)
    except (TypeError, ValueError):
        umbral = None

    return jsonify(bot.responder(mensaje, umbral=umbral, contexto=datos.get("contexto")))


if __name__ == "__main__":
    print(f"Asistente UPQ listo ({bot.algoritmo}). Abre http://localhost:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
