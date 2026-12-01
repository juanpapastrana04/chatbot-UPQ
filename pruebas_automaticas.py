"""
Pruebas automáticas del chatbot. Usa los modelos entrenados (models/) y la misma lógica que app.py.

Conjuntos evaluados:
  1. corpus          todas las preguntas del corpus deben clasificarse en su intención (comprobación de consistencia;
                     son preguntas de entrenamiento).
  2. respuestas      cada intención recupera SU respuesta y ninguna intención comparte respuesta con otra.
  3. auditoria       data/pruebas_auditoria.csv: transporte, grupos, ambiguas, fuera de dominio, ortografía y
                     datos personales (NO se usan para entrenar).
  4. trampa          data/preguntas_trampa.csv (NO se usan para entrenar).

Genera reportes/reporte_pruebas.csv con:
    conjunto, pregunta, intencion_esperada, intencion_detectada, accion, respuesta_recuperada,
    confianza, resultado, descripcion_error

Ejecutar:
    python pruebas_automaticas.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from evaluar_trampa import es_correcto, resultado
from utilidades import CONTROL, DATOS_PERSONALES, MENSAJE_LIMITE, MENSAJE_SIN_INFORMACION, analizar

RAIZ = Path(__file__).resolve().parent


def cargar():
    modelo = joblib.load(RAIZ / "models" / "modelo.pkl")
    vectorizador = joblib.load(RAIZ / "models" / "vectorizador.pkl")
    referencias = joblib.load(RAIZ / "models" / "referencias.pkl")
    umbrales = json.loads((RAIZ / "models" / "umbrales.json").read_text(encoding="utf-8"))
    corpus = pd.read_csv(RAIZ / "data" / "corpus_upq.csv")
    respuestas = corpus.groupby("intencion")["respuesta"].first().to_dict()
    return modelo, vectorizador, referencias, umbrales, corpus, respuestas


def respuesta_de(a: dict, respuestas: dict) -> str:
    """Respuesta que mostraría app.py para este análisis (misma regla de recuperación)."""
    if a["accion"] in ("responder", "verificar"):
        return respuestas[a["intencion"]]
    if a["accion"] == "multiple":
        return " || ".join(respuestas[i] for i in a["intenciones"])
    if a["accion"] == "privado":
        return respuestas[DATOS_PERSONALES]
    if a["accion"] == "limite":
        return MENSAJE_LIMITE
    if a["accion"] in ("confirmar", "aclarar"):
        return "(pide aclaración: " + " / ".join(a.get("opciones") or [a["intencion"]]) + ")"
    return MENSAJE_SIN_INFORMACION


def descripcion(esperada: str, a: dict) -> str:
    if a["accion"] == "no_responder":
        return f"no respondió ({a['motivo']})"
    if a["accion"] in ("confirmar", "aclarar"):
        return f"pidió aclarar entre {a.get('opciones')} en vez de {esperada}"
    if a["accion"] == "multiple":
        return f"detectó {a['intenciones']} en vez de {esperada}"
    return f"detectó {a['intencion']} ({a['accion']}) en vez de {esperada}"


def main():
    modelo, vectorizador, referencias, umbrales, corpus, respuestas = cargar()
    filas = []

    def evaluar(conjunto, pregunta, esperada):
        a = analizar(pregunta, modelo, vectorizador, referencias, umbrales)
        ok = es_correcto(esperada, a)
        filas.append({"conjunto": conjunto, "pregunta": pregunta, "intencion_esperada": esperada,
                      "intencion_detectada": resultado(a), "accion": a["accion"],
                      "respuesta_recuperada": respuesta_de(a, respuestas)[:160], "confianza": round(a["confianza"], 2),
                      "resultado": "OK" if ok.startswith("sí") else "FALLA",
                      "descripcion_error": "" if ok.startswith("sí") else descripcion(esperada, a)})

    # 1. Corpus completo
    for p, intencion in zip(corpus["pregunta"], corpus["intencion"]):
        esperada = {"fuera_de_tema": "fallback", "datos_personales": "privado"}.get(intencion, intencion)
        evaluar("corpus", p, esperada)

    # 2. Respuestas: cada intención con su respuesta, sin respuestas compartidas
    por_respuesta = corpus.groupby("respuesta")["intencion"].nunique()
    for intencion, g in corpus.groupby("intencion"):
        unica = g["respuesta"].nunique() == 1
        compartida = por_respuesta[g["respuesta"].iloc[0]] > 1
        ok = unica and not compartida and intencion in respuestas
        filas.append({"conjunto": "respuestas", "pregunta": f"(intención {intencion})", "intencion_esperada": intencion,
                      "intencion_detectada": intencion, "accion": "recuperar_respuesta",
                      "respuesta_recuperada": respuestas.get(intencion, "")[:160], "confianza": "",
                      "resultado": "OK" if ok else "FALLA",
                      "descripcion_error": "" if ok else ("varias respuestas en la intención" if not unica else "respuesta compartida con otra intención")})

    # 3 y 4. Conjuntos de evaluación (no se entrenan)
    for archivo, conjunto in [("pruebas_auditoria.csv", "auditoria"), ("preguntas_trampa.csv", "trampa")]:
        pruebas = pd.read_csv(RAIZ / "data" / archivo)
        repetidas = set(pruebas["pregunta"]) & set(corpus["pregunta"])
        for p in sorted(repetidas):   # están en el entrenamiento: no cuentan como evaluación independiente
            print(f"Aviso: «{p}» de {archivo} también está en el corpus; se omite de la evaluación.")
        for p in pruebas[~pruebas["pregunta"].isin(repetidas)].itertuples():
            evaluar(f"{conjunto}:{p.tipo_prueba}", p.pregunta, p.intencion_esperada)

    r = pd.DataFrame(filas)
    (RAIZ / "reportes").mkdir(exist_ok=True)
    r.to_csv(RAIZ / "reportes" / "reporte_pruebas.csv", index=False, encoding="utf-8")

    r["grupo"] = r["conjunto"].str.split(":").str[0]
    print("Resultado por conjunto:")
    for grupo, g in r.groupby("grupo", sort=False):
        print(f"  {grupo:11} {int((g['resultado'] == 'OK').sum()):4} de {len(g):4} OK ({(g['resultado'] == 'OK').mean():.0%})")
    print("\nPruebas de evaluación por tipo:")
    ev = r[r["conjunto"].str.contains(":")]
    print(ev.assign(ok=ev["resultado"] == "OK").groupby("conjunto", sort=False)["ok"].agg(ok="sum", total="count").to_string())
    fallas = r[r["resultado"] == "FALLA"]
    print(f"\nFallas ({len(fallas)}):")
    for f in fallas.itertuples():
        print(f"  [{f.conjunto:24}] {str(f.pregunta)[:58]:58} {f.descripcion_error}")
    return len(fallas)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
