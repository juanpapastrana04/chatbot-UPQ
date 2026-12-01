"""
Auditoría completa del corpus (data/corpus_upq.csv): revisa TODAS las preguntas y TODAS las intenciones.

Detecta:
  1. Preguntas duplicadas (iguales después de limpiar el texto).
  2. Preguntas muy parecidas que están en intenciones diferentes (posibles conflictos).
  3. Preguntas cuya pregunta más parecida del corpus es de OTRA intención (posible etiqueta incorrecta).
  4. Intenciones con pocas preguntas.
  5. Preguntas demasiado generales (casi sin palabras que digan el tema).
  6. Intenciones cuyas preguntas comparten respuesta con otra intención (respuestas mezcladas).

Genera reportes/auditoria_corpus.csv (una fila por hallazgo) y un resumen en pantalla.

Ejecutar:
    python auditoria_corpus.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from utilidades import CONTROL, limpiar_texto, palabras_informativas

RAIZ = Path(__file__).resolve().parent
UMBRAL_PARECIDAS = 0.75      # similitud coseno (fragmentos de caracteres) para considerar dos preguntas casi iguales
MINIMO_POR_INTENCION = 20    # mínimo que pide la actividad


def main():
    corpus = pd.read_csv(RAIZ / "data" / "corpus_upq.csv")
    corpus["limpia"] = corpus["pregunta"].map(limpiar_texto)
    hallazgos = []

    def anotar(tipo, pregunta, intencion, detalle):
        hallazgos.append({"tipo": tipo, "pregunta": pregunta, "intencion": intencion, "detalle": detalle})

    # 1. Duplicados
    for limpia, g in corpus.groupby("limpia"):
        if len(g) > 1:
            anotar("duplicada", g["pregunta"].iloc[0], " / ".join(g["intencion"]), f"{len(g)} veces")

    # 2 y 3. Parecidas entre intenciones distintas y vecino más parecido de otra intención
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    X = v.fit_transform(corpus["limpia"])
    S = (X @ X.T).toarray()
    np.fill_diagonal(S, 0)
    intenciones = corpus["intencion"].to_numpy()
    vistos = set()
    for i in range(len(corpus)):
        j = int(S[i].argmax())
        if intenciones[i] != intenciones[j]:
            par = tuple(sorted((i, j)))
            if S[i, j] >= UMBRAL_PARECIDAS and par not in vistos:
                vistos.add(par)
                anotar("parecidas_en_intenciones_distintas", corpus["pregunta"][i], intenciones[i],
                       f"similitud {S[i, j]:.2f} con «{corpus['pregunta'][j]}» ({intenciones[j]})")
            elif S[i, j] >= 0.55:
                anotar("vecino_de_otra_intencion", corpus["pregunta"][i], intenciones[i],
                       f"su pregunta más parecida es «{corpus['pregunta'][j]}» ({intenciones[j]}, {S[i, j]:.2f})")

    # 4. Intenciones con pocas preguntas
    for intencion, n in corpus["intencion"].value_counts().items():
        if n < MINIMO_POR_INTENCION:
            anotar("pocas_preguntas", "", intencion, f"{n} preguntas (mínimo {MINIMO_POR_INTENCION})")

    # 5. Preguntas demasiado generales
    for p, limpia, intencion in zip(corpus["pregunta"], corpus["limpia"], intenciones):
        if intencion not in CONTROL and len(palabras_informativas(limpia)) <= 1:
            anotar("pregunta_general", p, intencion, f"palabras que dicen el tema: {palabras_informativas(limpia)}")

    # 6. Respuestas compartidas entre intenciones
    for respuesta, g in corpus.groupby("respuesta"):
        if g["intencion"].nunique() > 1:
            anotar("respuesta_compartida", "", " / ".join(g["intencion"].unique()), respuesta[:80])
    for intencion, g in corpus.groupby("intencion"):
        if g["respuesta"].nunique() > 1:
            anotar("varias_respuestas_en_una_intencion", "", intencion, f"{g['respuesta'].nunique()} respuestas distintas")

    r = pd.DataFrame(hallazgos)
    (RAIZ / "reportes").mkdir(exist_ok=True)
    r.to_csv(RAIZ / "reportes" / "auditoria_corpus.csv", index=False, encoding="utf-8")
    print(f"Corpus: {len(corpus)} preguntas, {corpus['intencion'].nunique()} intenciones")
    print(r["tipo"].value_counts().to_string() if len(r) else "Sin hallazgos")
    for tipo, g in r.groupby("tipo"):
        print(f"\n== {tipo} ({len(g)}) ==")
        for f in g.itertuples():
            print(f"  [{f.intencion}] {f.pregunta} -> {f.detalle}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
