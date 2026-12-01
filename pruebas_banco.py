"""
Pruebas del chatbot con todo el corpus (etapa 7 de la metodología: detectar confusiones).

Usa los archivos ya entrenados (models/) y la misma función que app.py:
  - Preguntas de los 20 temas: qué acción toma el chatbot y si acierta la intención.
  - Preguntas de control: fuera_de_tema debe terminar en "no responder" y datos_personales en "privado".
  - Preguntas ajenas de evaluación (data/preguntas_fuera_de_tema.csv): deben terminar en "no responder".
  - Lista las preguntas de los temas que el modelo final confunde.

Ejecutar:
    python pruebas_banco.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from utilidades import CONTROL, analizar

RAIZ = Path(__file__).resolve().parent


def main():
    modelo = joblib.load(RAIZ / "models" / "modelo.pkl")
    vectorizador = joblib.load(RAIZ / "models" / "vectorizador.pkl")
    referencias = joblib.load(RAIZ / "models" / "referencias.pkl")
    umbrales = json.loads((RAIZ / "models" / "umbrales.json").read_text(encoding="utf-8"))

    corpus = pd.read_csv(RAIZ / "data" / "corpus_upq.csv")
    filas = []
    for i, (p, real) in enumerate(zip(corpus["pregunta"], corpus["intencion"])):
        a = analizar(p, modelo, vectorizador, referencias, umbrales)
        if real == "fuera_de_tema":
            ok = a["accion"] in ("no_responder", "limite")
        elif real == "datos_personales":
            ok = a["accion"] == "privado"
        elif a["accion"] in ("responder", "verificar", "confirmar"):
            ok = a["intencion"] == real
        elif a["accion"] == "aclarar":
            ok = real in a["opciones"]
        elif a["accion"] == "multiple":
            ok = real in a["intenciones"]
        else:
            ok = False
        filas.append({"pregunta": p, "real": real, "predicha": a["intencion"], "accion": a["accion"],
                      "confianza": round(a["confianza"], 2), "ok": ok, "banco_original": i < 500})
    r = pd.DataFrame(filas)
    temas = r[~r["real"].isin(CONTROL)]

    print(f"Preguntas de los 20 temas ({len(temas)}; {int(temas['banco_original'].sum())} del banco original):")
    for accion, grupo in temas.groupby("accion"):
        print(f"  {accion:13} {len(grupo):4} ({len(grupo) / len(temas):.0%})  ·  correcta en {grupo['ok'].mean():.0%}")
    print(f"  Respuestas directas equivocadas: {int(((temas['accion'] == 'responder') & ~temas['ok']).sum())}")
    for control in sorted(CONTROL):
        g = r[r["real"] == control]
        print(f"Control {control}: {int(g['ok'].sum())} de {len(g)} correctas")

    fuera = pd.read_csv(RAIZ / "data" / "preguntas_fuera_de_tema.csv")["pregunta"]
    acciones = [analizar(p, modelo, vectorizador, referencias, umbrales)["accion"] for p in fuera]
    print(f"\nPreguntas ajenas de evaluación ({len(fuera)}): no responde {acciones.count('no_responder') + acciones.count('limite')}, "
          f"pide aclarar o confirmar {acciones.count('confirmar') + acciones.count('aclarar')}, responde {acciones.count('responder')}")

    confusas = temas[~temas["ok"]].sort_values("confianza", ascending=False)
    print(f"\nPreguntas de los temas que el modelo final no resuelve bien ({len(confusas)}):")
    for f in confusas.itertuples():
        print(f"  [{f.accion:12}] {f.pregunta[:60]:60} real={f.real} -> {f.predicha} ({f.confianza:.2f})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
