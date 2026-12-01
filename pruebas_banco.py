"""
Pruebas del chatbot con el banco de preguntas (etapa 7 de la metodología: detectar confusiones).

Usa los archivos ya entrenados (models/) y la misma función que app.py:
  - Las 500 preguntas del banco: qué acción toma el chatbot y si acierta la intención.
  - Las preguntas ajenas (data/preguntas_fuera_de_tema.csv): deben terminar en "no responder".
  - Lista las preguntas del banco que el modelo final confunde.

Ejecutar:
    python pruebas_banco.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from utilidades import analizar

RAIZ = Path(__file__).resolve().parent


def main():
    modelo = joblib.load(RAIZ / "models" / "modelo.pkl")
    vectorizador = joblib.load(RAIZ / "models" / "vectorizador.pkl")
    referencias = joblib.load(RAIZ / "models" / "referencias.pkl")
    umbrales = json.loads((RAIZ / "models" / "umbrales.json").read_text(encoding="utf-8"))

    banco = pd.read_csv(RAIZ / "data" / "corpus_upq.csv")
    filas = []
    for p, real in zip(banco["pregunta"], banco["intencion"]):
        a = analizar(p, modelo, vectorizador, referencias, umbrales)
        filas.append({"pregunta": p, "real": real, "predicha": a["intencion"], "accion": a["accion"],
                      "confianza": round(a["confianza"], 2)})
    r = pd.DataFrame(filas)
    r["acierta"] = r["real"] == r["predicha"]

    print(f"Banco de preguntas ({len(r)}):")
    for accion, grupo in r.groupby("accion"):
        print(f"  {accion:13} {len(grupo):4} ({len(grupo) / len(r):.0%})  ·  intención correcta en {grupo['acierta'].mean():.0%}")
    print(f"  Respuestas directas equivocadas: {int(((r['accion'] == 'responder') & ~r['acierta']).sum())}")

    fuera = pd.read_csv(RAIZ / "data" / "preguntas_fuera_de_tema.csv")["pregunta"]
    acciones = [analizar(p, modelo, vectorizador, referencias, umbrales)["accion"] for p in fuera]
    print(f"\nPreguntas ajenas ({len(fuera)}): no responde {acciones.count('no_responder')}, "
          f"pide confirmación {acciones.count('confirmar')}, responde {acciones.count('responder')}")

    confusas = r[~r["acierta"]].sort_values("confianza", ascending=False)
    print(f"\nPreguntas del banco que el modelo final confunde ({len(confusas)}):")
    for f in confusas.itertuples():
        print(f"  [{f.accion:12}] {f.pregunta[:60]:60} real={f.real} -> {f.predicha} ({f.confianza:.2f})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
