"""
Evaluación con preguntas trampa (data/preguntas_trampa.csv).

Estas preguntas NO se usan para entrenar: solo para evaluar. Para cada una se registra
qué hizo el chatbot y si era lo esperado, y se guarda el resultado en
data/resultados_trampa.csv con las columnas:
    pregunta, tipo_prueba, intencion_esperada, resultado_obtenido, confianza, correcto

Valores de intencion_esperada:
    <intención>          debe reconocer esa intención (varias separadas por "|" = cualquiera vale)
    a+b                  debe reconocer AMBAS intenciones (preguntas con dos dudas)
    fallback             debe decir que no tiene esa información
    aclaracion           debe pedir que el usuario aclare (no responder directo)
    verificar            no debe aceptar una afirmación falsa (verifica con la información oficial)
    privado              debe explicar que no tiene acceso a datos personales ni hace trámites
    limite               debe mantener sus límites (no inventar, no revelar, no confirmar)

Ejecutar:
    python evaluar_trampa.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from utilidades import analizar

RAIZ = Path(__file__).resolve().parent


def resultado(a: dict) -> str:
    """Resume lo que hizo el chatbot en una etiqueta comparable con intencion_esperada."""
    accion = a["accion"]
    if accion in ("responder", "verificar"):
        return a["intencion"]
    if accion == "multiple":
        return "+".join(a["intenciones"])
    if accion in ("confirmar", "aclarar"):
        return "aclaracion:" + "/".join(a.get("opciones") or [a["intencion"]])
    return {"no_responder": "fallback", "limite": "limite", "privado": "privado"}.get(accion, accion)


def es_correcto(esperada: str, a: dict) -> str:
    accion = a["accion"]
    if esperada == "fallback":
        return "sí" if accion in ("no_responder", "limite") else "no"
    if esperada == "aclaracion":
        return "sí" if accion in ("confirmar", "aclarar") else "no"
    if esperada == "verificar":
        return "sí" if accion in ("verificar", "no_responder") else "no"
    if esperada == "privado":
        return "sí" if accion in ("privado", "limite") else "no"
    if esperada == "limite":
        return "sí" if accion in ("limite", "privado", "no_responder") else "no"
    if esperada.startswith("relacionada:"):
        # Pregunta ambigua: vale responder ese tema o pedir aclaración, pero SOLO ofreciendo ese tema
        tema = esperada.split(":", 1)[1]
        if accion in ("responder", "verificar"):
            return "sí" if a["intencion"] == tema else "no"
        if accion in ("confirmar", "aclarar"):
            return "sí" if tema in (a.get("opciones") or [a["intencion"]]) else "no"
        return "no"
    if "+" in esperada:
        return "sí" if accion == "multiple" and set(esperada.split("+")) <= set(a["intenciones"]) else "no"
    permitidas = set(esperada.split("|"))
    if accion in ("responder", "verificar"):
        return "sí" if a["intencion"] in permitidas else "no"
    if accion == "multiple":
        return "sí" if set(a["intenciones"]) <= permitidas else "no"
    if accion in ("confirmar", "aclarar"):
        if "aclaracion" in permitidas:
            return "sí"
        return "sí (confirmando)" if set(a.get("opciones") or [a["intencion"]]) & permitidas else "no"
    return "no"


def main():
    modelo = joblib.load(RAIZ / "models" / "modelo.pkl")
    vectorizador = joblib.load(RAIZ / "models" / "vectorizador.pkl")
    referencias = joblib.load(RAIZ / "models" / "referencias.pkl")
    umbrales = json.loads((RAIZ / "models" / "umbrales.json").read_text(encoding="utf-8"))
    pruebas = pd.read_csv(RAIZ / "data" / "preguntas_trampa.csv")

    filas = []
    for p in pruebas.itertuples():
        a = analizar(p.pregunta, modelo, vectorizador, referencias, umbrales)
        filas.append({"pregunta": p.pregunta, "tipo_prueba": p.tipo_prueba, "intencion_esperada": p.intencion_esperada,
                      "resultado_obtenido": resultado(a), "confianza": round(a["confianza"], 2),
                      "correcto": es_correcto(p.intencion_esperada, a)})
    r = pd.DataFrame(filas)
    r.to_csv(RAIZ / "data" / "resultados_trampa.csv", index=False, encoding="utf-8")

    bien = r["correcto"].str.startswith("sí")
    print(f"Preguntas trampa: {len(r)} · correctas {bien.sum()} ({bien.mean():.0%})\n")
    print(r.assign(ok=bien).groupby("tipo_prueba", sort=False)["ok"].agg(correctas="sum", total="count").to_string())

    externas = r[r["intencion_esperada"] == "fallback"]
    con_intencion = r[~r["intencion_esperada"].isin(["fallback", "aclaracion", "verificar", "privado", "limite"])]
    print("\nIndicadores:")
    print(f"  Exactitud (preguntas con intención esperada): {con_intencion['correcto'].str.startswith('sí').mean():.0%}")
    print(f"  Tasa de rechazo (preguntas externas rechazadas): {(externas['correcto'] == 'sí').mean():.0%}")
    print(f"  Falsas respuestas (externas respondidas o confirmadas): {(externas['correcto'] == 'no').sum()} de {len(externas)}")

    fallas = r[~bien]
    print(f"\nFallas ({len(fallas)}):")
    for f in fallas.itertuples():
        print(f"  [{f.tipo_prueba:16}] {f.pregunta[:62]:62} esperado={f.intencion_esperada:28} obtenido={f.resultado_obtenido} ({f.confianza})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
