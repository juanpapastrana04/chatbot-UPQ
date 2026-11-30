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

Memoria de la conversacion:
  - "Dame mas detalles" es una intencion mas (mas_detalles). Cuando se detecta, se buscan
    en la base de conocimiento fragmentos del tema anterior que todavia no se mostraron.
  - Preguntas de seguimiento ("¿y cuanto cuesta?"): si el clasificador duda, la frase se
    interpreta junto con la pregunta anterior.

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

# Memoria de la conversacion
INTENCION_DETALLES = "mas_detalles"
INTENCIONES_CONVERSACION = ("saludo", "despedida", INTENCION_DETALLES)  # no son un tema
MARCAS_SEGUIMIENTO = ("y ", "e ", "pero ", "entonces ", "tambien ", "o sea ", "ademas ")
MAX_CARACTERES_CONTEXTO = 500
MAX_MOSTRADOS = 30

# Intenciones que preguntan por un "atributo" de algo (precio, hora, lugar, contacto, fecha).
# En un seguimiento ("¿y cuánto cuesta?") se aplican al tema anterior, no a su respuesta general.
INTENCIONES_ATRIBUTO = ("costos", "horarios", "ubicacion", "contacto", "calendario_escolar")

# Vocabulario de cada atributo: se agrega a la busqueda del seguimiento para que
# "¿y cuánto cuesta?" encuentre el costo y no, por ejemplo, la colonia "Pie de la Cuesta".
VOCABULARIO_ATRIBUTO = {
    "costos": "costo precio pago pagar uma cuota",
    "horarios": "hora horario turno sale llega",
    "ubicacion": "donde ubicacion direccion parada lugar",
    "contacto": "telefono extension correo contacto informes",
    "calendario_escolar": "fecha fechas periodo cuando dia",
}

# Temas de la base de conocimiento que amplian cada intencion (para "dame mas detalles")
TEMAS_POR_INTENCION = {
    "carreras": ["carreras", "posgrado"],
    "admision": ["admision", "ubicacion"],
    "costos": ["reinscripcion", "pagos"],
    "becas": ["calendario"],
    "ubicacion": ["ubicacion", "estacionamiento", "transporte"],
    "contacto": ["contacto", "vinculacion"],
    "horarios": ["reinscripcion"],
    "calendario_escolar": ["calendario"],
    "transporte": ["transporte"],
    "servicio_social": ["vinculacion"],
    "estadias": ["vinculacion"],
    "titulacion": ["titulacion"],
    "tramites_constancias": ["tramites", "credencial", "pagos"],
    "facturacion": ["facturacion"],
    "autoridades": ["autoridades"],
}

MENSAJE_FALLBACK = (
    "Perdón, no encontré información sobre eso. Puedo ayudarte con **carreras, admisión, costos, becas, "
    "ubicación, contacto, autoridades, horarios, calendario escolar, transporte, servicio social, estadías, "
    "titulación, trámites y facturación**. ¿Podrías reformular tu pregunta? También puedes consultar https://www.upq.mx "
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

    # ------------------------------------------------------------------
    # Punto de entrada: pregunta + memoria de la conversacion
    # ------------------------------------------------------------------
    def responder(self, texto: str, umbral: float | None = None, contexto: dict | None = None) -> dict:
        """Responde una pregunta usando la memoria de la conversacion.

        `contexto` es lo que devolvio la respuesta anterior en la llave "contexto"
        (o None al iniciar). La respuesta trae el contexto actualizado para el siguiente turno.
        """
        umbral = self.umbral if umbral is None else umbral
        ctx = _validar_contexto(contexto)
        intencion, confianza = predecir(texto, self.modelo, self.vectorizador)

        # A) "Dame mas detalles": se amplia el tema anterior con la base de conocimiento
        if intencion == INTENCION_DETALLES and confianza >= umbral and ctx["pregunta"]:
            r = self._detalles(ctx, confianza)
            r["contexto"] = _actualizar_contexto(ctx, r, ctx["pregunta"])
            return r

        # B) Preguntas de seguimiento: se interpretan junto con la pregunta anterior
        texto_efectivo, uso_contexto = texto, False
        if ctx["pregunta"] and intencion not in INTENCIONES_CONVERSACION:
            combinado = f"{ctx['pregunta']} {texto}"[-MAX_CARACTERES_CONTEXTO:]
            seguimiento = es_seguimiento(texto)

            # B1) "¿y cuánto cuesta?" / "¿y a qué hora?": atributo del tema anterior.
            #     Se busca en los documentos de ese tema con la pregunta combinada.
            if seguimiento and intencion in INTENCIONES_ATRIBUTO and ctx["temas"]:
                # Se busca con la frase nueva + el vocabulario del atributo, dentro de los temas anteriores
                # (como ya se limita al tema, basta la mitad del umbral de similitud)
                consulta = f"{texto} {VOCABULARIO_ATRIBUTO[intencion]}"
                candidatos = [
                    f for f in buscar(consulta, self.buscador, k=len(self.buscador["fragmentos"]))
                    if f["tema"] in ctx["temas"] and f["similitud"] >= self.umbral_busqueda / 2
                ]
                if candidatos:
                    r = self._respuesta_fragmento(candidatos, intencion, confianza)
                    r["uso_contexto"] = True
                    r["contexto"] = _actualizar_contexto(ctx, r, combinado)
                    return r

            # B2) Frase de seguimiento o muy corta que SOLA no alcanza el umbral
            #     (sin contexto no se podria responder): se prueba junto con la pregunta
            #     anterior y se usa solo si asi se entiende como el mismo tema.
            #     Si la frase sola ya se entiende, se respeta: es un tema nuevo.
            palabras = limpiar_texto(texto).split()
            if confianza < umbral and (seguimiento or len(palabras) <= 3):
                intencion_comb, confianza_comb = predecir(combinado, self.modelo, self.vectorizador)
                if intencion_comb == ctx["intencion"] and confianza_comb >= umbral:
                    texto_efectivo, uso_contexto = combinado, True

        r = self._responder_simple(texto_efectivo, umbral)
        if uso_contexto:
            r["uso_contexto"] = True
        r["contexto"] = _actualizar_contexto(ctx, r, texto_efectivo)
        return r

    def _detalles(self, ctx: dict, confianza: float) -> dict:
        """Siguiente fragmento del tema anterior que aun no se mostro (uno por peticion).

        Se ordenan por parecido con la pregunta anterior + su respuesta, para ampliar
        primero lo que se respondio y despues lo demas del tema.
        """
        base = {"intencion": INTENCION_DETALLES, "confianza": round(confianza, 4)}
        consulta = f"{ctx['pregunta']} {self.respuestas.get(ctx['intencion'], '')}"
        todos = buscar(consulta, self.buscador, k=len(self.buscador["fragmentos"]))
        nuevos = [
            f for f in todos
            if f["titulo"] not in ctx["mostrados"]
            and (f["tema"] in ctx["temas"] if ctx["temas"] else f["similitud"] >= self.umbral_busqueda)
        ]
        if nuevos:
            r = self._respuesta_fragmento(nuevos[:1], INTENCION_DETALLES, confianza)
            r["tipo"] = "detalles"
            r["restantes"] = len(nuevos) - 1
            return r
        fuente = ctx.get("fuente")
        respuesta = "Ya te mostré toda la información que tengo sobre ese tema."
        if fuente:
            respuesta += f" Para más detalles consulta el documento oficial «{fuente['titulo']}»"
        respuesta += " o llama al 442 101 9000."
        return {**base, "tipo": "detalles", "respuesta": respuesta,
                "fuentes": [fuente] if fuente else [], "relacionados": []}

    @staticmethod
    def _respuesta_fragmento(fragmentos: list, intencion: str, confianza: float) -> dict:
        """Respuesta tipo 'busqueda' con el primer fragmento y hasta 2 relacionados."""
        mejor = fragmentos[0]
        return {
            "intencion": intencion,
            "confianza": round(confianza, 4),
            "tipo": "busqueda",
            "respuesta": mejor["texto"],
            "titulo": mejor["titulo"],
            "tema": mejor["tema"],
            "similitud": round(mejor["similitud"], 4),
            "fuentes": [{"titulo": mejor["fuente_titulo"], "url": mejor["fuente_url"]}],
            "relacionados": [_publico(f) for f in fragmentos[1:3]],
        }

    # ------------------------------------------------------------------
    # Respuesta a una sola pregunta (sin memoria)
    # ------------------------------------------------------------------
    def _responder_simple(self, texto: str, umbral: float) -> dict:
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
            # Documentos relacionados: solo de los temas de esta intencion (asi "direccion de la
            # universidad" no muestra, por ejemplo, la Rectoria). Saludos y despedidas no llevan.
            temas = TEMAS_POR_INTENCION.get(intencion, [])
            relacionados = [_publico(r) for r in relevantes if r["tema"] in temas][:2]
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
            return self._respuesta_fragmento(relevantes, intencion, confianza)

        # 3) Fallback
        return {**base, "tipo": "fallback", "respuesta": MENSAJE_FALLBACK, "fuentes": [], "relacionados": []}


# --------------------------------------------------------------------------
# Memoria de la conversacion
# --------------------------------------------------------------------------
def contexto_vacio() -> dict:
    """Memoria al iniciar una conversacion."""
    return {"pregunta": "", "intencion": "", "temas": [], "fuente": None, "mostrados": []}


def es_seguimiento(texto: str) -> bool:
    """¿La frase continua la anterior? ("y cuanto cuesta", "pero donde...", "entonces...")."""
    return (limpiar_texto(texto) + " ").startswith(MARCAS_SEGUIMIENTO)


def _validar_contexto(contexto) -> dict:
    """Normaliza la memoria que manda la interfaz (puede venir vacia o de un navegador)."""
    if not isinstance(contexto, dict):
        return contexto_vacio()
    fuente = contexto.get("fuente")
    if not (isinstance(fuente, dict) and str(fuente.get("url", "")).startswith("https://")):
        fuente = None
    else:
        fuente = {"titulo": str(fuente.get("titulo", ""))[:120], "url": str(fuente["url"])[:300]}
    def lista_de_textos(valor, largo):
        return [str(t)[:largo] for t in valor if isinstance(t, str)] if isinstance(valor, list) else []

    pregunta, intencion = contexto.get("pregunta"), contexto.get("intencion")
    return {
        "pregunta": pregunta[-MAX_CARACTERES_CONTEXTO:] if isinstance(pregunta, str) else "",
        "intencion": intencion[:40] if isinstance(intencion, str) else "",
        "temas": lista_de_textos(contexto.get("temas"), 40)[:10],
        "fuente": fuente,
        "mostrados": lista_de_textos(contexto.get("mostrados"), 120)[-MAX_MOSTRADOS:],
    }


def _actualizar_contexto(ctx: dict, r: dict, texto_efectivo: str) -> dict:
    """Memoria para el siguiente turno, segun lo que se acaba de responder."""
    # Se cuentan como "ya mostrados" solo los fragmentos visibles: el principal y los destacados
    # (los que quedan dentro de "Más información" pueden no haberse abierto)
    titulos = ([r["titulo"]] if r.get("titulo") else []) + [
        x["titulo"] for x in r["relacionados"] if x.get("destacado")
    ]

    # Fallback, saludo o despedida: se conserva el tema anterior
    if r["tipo"] == "fallback" or (r["intencion"] in INTENCIONES_CONVERSACION and r["tipo"] != "detalles"):
        return ctx
    # Mas detalles: mismo tema, se agregan los fragmentos que ya se mostraron
    if r["tipo"] == "detalles":
        return {**ctx, "mostrados": (ctx["mostrados"] + titulos)[-MAX_MOSTRADOS:]}
    # Pregunta nueva: cambia el tema
    if r["tipo"] == "intencion":
        intencion, temas = r["intencion"], TEMAS_POR_INTENCION.get(r["intencion"], [])
    else:  # respuesta tomada de un fragmento: el tema es el del fragmento
        intencion, temas = "", [r["tema"]]
    return {
        "pregunta": texto_efectivo[-MAX_CARACTERES_CONTEXTO:],
        "intencion": intencion,
        "temas": temas,
        "fuente": r["fuentes"][0] if r["fuentes"] else None,
        "mostrados": titulos,
    }


def _publico(fragmento: dict) -> dict:
    """Campos de un fragmento que se envian a la interfaz."""
    return {
        "titulo": fragmento["titulo"],
        "texto": fragmento["texto"],
        "fuente_titulo": fragmento["fuente_titulo"],
        "fuente_url": fragmento["fuente_url"],
        "similitud": round(fragmento["similitud"], 4),
    }
