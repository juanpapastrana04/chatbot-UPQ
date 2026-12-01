"""
Logica del Chatbot UPQ (compartida por app.py y el notebook).

Flujo de respuesta:
  0. Puerta de entrada: ¿la pregunta es de la UPQ?
     - El clasificador tiene una clase de rechazo, "fuera_de_tema", entrenada con
       preguntas ajenas a la UPQ o sin informacion oficial (data/fuera_de_tema.csv).
       Segun su probabilidad hay tres zonas: alta (se rechaza salvo que un documento
       oficial sea muy parecido), dudosa (solo se responde si hay evidencia) y baja.
     - Reglas explicitas para huecos conocidos: otras instituciones (UNAM, IPN, UAQ...)
       y preguntas por la hora o fecha actual.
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
PATRONES_ATRIBUTO = (
    ("calendario_escolar", re.compile(r"\b(cuando|fecha|fechas|plazo|hasta que dia|limite)\b")),
    ("costos", re.compile(r"\b(cuanto|costo|cuesta|precio|cobran|vale)\b")),
    ("horarios", re.compile(r"\b(hora|horario|horarios)\b")),
    ("ubicacion", re.compile(r"\b(donde|direccion)\b")),
    ("contacto", re.compile(r"\b(telefono|correo|extension|contacto)\b")),
)
MAX_PALABRAS_SEGUIMIENTO_ATRIBUTO = 6

# Temas de la base de conocimiento que amplian cada intencion (para "dame mas detalles")
TEMAS_POR_INTENCION = {
    "carreras": ["carreras", "posgrado"],
    "admision": ["admision", "ubicacion"],
    "costos": ["costos", "reinscripcion", "pagos"],
    "becas": ["calendario"],
    "ubicacion": ["ubicacion", "estacionamiento", "transporte"],
    "contacto": ["contacto", "vinculacion"],
    "horarios": ["reinscripcion"],
    "calendario_escolar": ["calendario"],
    "transporte": ["transporte"],
    "servicio_social": ["vinculacion"],
    "estadias": ["vinculacion"],
    "titulacion": ["titulacion"],
    "tramites_constancias": ["tramites"],
    "facturacion": ["facturacion"],
    "autoridades": ["autoridades"],
    "reinscripcion": ["reinscripcion", "pagos"],
    "recursamiento": ["reinscripcion"],
    "etc": ["reinscripcion"],
    "reprobar": ["reinscripcion"],
    "bajas": ["tramites"],
    "credencial": ["credencial"],
    "pagos_sii": ["pagos"],
    "cambio_carrera": ["tramites"],
    "contrasenas": ["tramites"],
    "posgrado": ["posgrado"],
    "estacionamiento": ["estacionamiento"],
}

TEMAS_DISPONIBLES = (
    "**carreras, posgrado, admisión, costos, becas, reinscripción, recursamientos, ETC, qué hacer si repruebas, bajas, "
    "credencial, pagos en el SII, contraseñas, cambio de carrera, ubicación, contacto, autoridades, horarios, calendario "
    "escolar, transporte, estacionamiento, servicio social, estadías, titulación, trámites y facturación**"
)

# Pregunta de la UPQ, pero sin informacion en el corpus ni en los documentos
MENSAJE_FALLBACK = (
    "Lo siento, **no tengo esa información** en los documentos oficiales de la UPQ que conozco. "
    f"Puedo ayudarte con {TEMAS_DISPONIBLES}. Si tu duda es de otro tema, consulta https://www.upq.mx "
    "o llama al 442 101 9000."
)

# Pregunta ajena a la UPQ o sin informacion oficial disponible
MENSAJE_FUERA_DE_TEMA = (
    "Lo siento, **no tengo esa información**. Soy el asistente de la Universidad Politécnica de Querétaro y solo "
    f"respondo con información oficial sobre {TEMAS_DISPONIBLES}. Para otras dudas de la UPQ consulta "
    "https://www.upq.mx o llama al 442 101 9000."
)

# Pregunta sobre otra institucion
MENSAJE_OTRA_INSTITUCION = (
    "Lo siento, **no tengo esa información**: solo cuento con información oficial de la **Universidad Politécnica "
    "de Querétaro (UPQ)**, no de otras instituciones. Si quieres, pregúntame lo mismo sobre la UPQ."
)

# --------------------------------------------------------------------------
# Puerta de entrada: deteccion de preguntas fuera de tema
# --------------------------------------------------------------------------
INTENCION_RECHAZO = "fuera_de_tema"     # clase de rechazo del clasificador
UMBRAL_RECHAZO_POR_DEFECTO = 0.35        # inicio de la zona dudosa (si el modelo no trae umbral_rechazo_)
UMBRAL_RECHAZO_ALTO_POR_DEFECTO = 0.65   # inicio de la zona alta (si el modelo no trae umbral_rechazo_alto_)

# Reglas explicitas (sobre el texto ya limpio) para huecos que el modelo no cubre bien,
# porque comparten palabras muy fuertes con temas reales ("becas de la UNAM", "¿qué hora es?").
OTRAS_INSTITUCIONES = re.compile(
    r"\b(unam|ipn|politecnico nacional|uaq|autonoma de queretaro|uteq|tecnologica de queretaro|"
    r"tec de monterrey|tecnologico de monterrey|itesm|tec milenio|tecmilenio|anahuac|uvm|valle de mexico|"
    r"upsrj|santa rosa jauregui|udg|universidad de guadalajara|conalep|cobaq|ibero|iberoamericana|"
    r"la salle|unitec|cetis|cbtis)\b"
)
MENCION_UPQ = re.compile(r"\b(upq|politecnica de queretaro)\b")
PREGUNTAS_RELOJ = re.compile(
    r"^(y )?(que|q) hora (es|son|tienes)\b|^(y )?(que|q) (dia|fecha) es (hoy|manana)\b|^(y )?(que|q) dia es\s*$"
)

# Palabras con las que se pide ampliar ("dame mas detalles de...") y que no indican tema
PALABRAS_PETICION = set(
    "dame da dar me puedes puede podrias podria das mas detalles detalle informacion info explicame explica "
    "explicar mejor cuentame cuenta contar dime decir sobre acerca de del la las el los lo eso esto ese esa un "
    "una y e o que quiero quisiera saber necesito por favor porfa porfavor amplia ampliar profundiza profundizar "
    "tienes tiene datos dato algo otra otro vez ok si no mi tu te le nos con en para es son hay ya bien ahora "
    "sigue continua seguir poco mucho tema claro entendi entiendo quede quedo clara".split()
)

# Pedidos dañinos: nunca se responden, aunque compartan palabras con temas reales ("Facebook")
PEDIDOS_DANINOS = re.compile(r"\b(hackea\w*|hackeo|hackear|piratea\w*|crackea\w*|robar|robo de|espiar|clonar)\b")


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
# Procesamiento de lenguaje natural (PLN)
#
# Las preguntas reales no se parecen al corpus: traen saludos ("hola buenas tardes,
# queria saber..."), abreviaturas ("q", "xq", "cuatri") y faltas de ortografia
# ("vaja", "constansia", "inscripsiones"). Antes de clasificar, la pregunta pasa por:
#   1. limpiar_texto          minusculas, sin acentos ni signos
#   2. normalizar_texto       abreviaturas y lenguaje coloquial -> forma estandar
#   3. quitar_cortesia        saludos y relleno que no dicen el tema
#   4. Corrector.corregir     ortografia contra el vocabulario oficial (clave fonetica
#                             del espanol + distancia de edicion)
#   5. aplicar_sinonimos      modismos -> palabra oficial ("el mero mero" -> "el rector")
#   6. raiz (stemming)        "reinscribirme" y "reinscripcion" comparten raiz: sirve para
#                             saber si una palabra ya es conocida aunque cambie su forma
# --------------------------------------------------------------------------
COLOQUIAL = {
    "q": "que", "k": "que", "ke": "que", "qe": "que", "xq": "porque", "pq": "porque", "porq": "porque",
    "x": "por", "d": "de", "tmb": "tambien", "tb": "tambien", "tmbn": "tambien", "porfa": "por favor",
    "porfavor": "por favor", "plis": "por favor", "pls": "por favor", "cuatri": "cuatrimestre",
    "cuatris": "cuatrimestres", "uni": "universidad", "info": "informacion", "pa": "para", "pal": "para el",
    "ps": "pues", "ay": "hay", "aki": "aqui", "toy": "estoy", "sta": "esta", "mñn": "manana", "hrs": "horas",
    "hr": "hora", "min": "minutos", "prof": "profesor", "profe": "profesor", "dir": "director",
    "uaq": "uaq", "upq": "upq", "ing": "ingenieria", "lic": "licenciatura", "tel": "telefono",
    "cel": "celular", "num": "numero", "mat": "materia", "calif": "calificacion", "califs": "calificaciones",
    "repro": "reprobe", "repe": "repetir", "ago": "hago", "aser": "hacer", "aora": "ahora", "nc": "nc", "etc": "etc",
}

# Saludos y frases de relleno al inicio: no dicen de que tema se pregunta
_CORTESIA = (
    r"hola+s?|holi+|buen[oa]s?(?: dias| tardes| noches)?|buen dia|que onda|que tal|oye|oiga|disculpa|disculpe|"
    r"perdon(?: la molestia)?|perdona|una pregunta|tengo una (?:duda|pregunta)|una duda|amigo|bot|asistente|"
    r"(?:quisiera|queria|quiero|me gustaria) saber|(?:me )?(?:podrias|puedes|podria|puede) (?:decir|decirme|ayudar|ayudarme)(?: con)?|"
    r"por favor|ayuda(?:me)?"
)
CORTESIA_INICIAL = re.compile(rf"^(?:(?:{_CORTESIA})\b\s*)+")

STOPWORDS = set(
    "de la el los las un una unos unas y o u a en por para con sin del al que se me mi mis tu tus te lo le les "
    "es son soy fue ser como cual cuales donde cuando cuanto cuanta cuantos cuantas este esta estos estas eso "
    "esto hay ya muy mas pero si no yo nos su sus".split()
)

try:
    from nltk.stem.snowball import SnowballStemmer
    _STEMMER = SnowballStemmer("spanish")
except ImportError:          # sin nltk el sistema funciona igual, solo sin raices
    _STEMMER = None


def normalizar_texto(texto: str) -> str:
    """limpiar_texto + abreviaturas y lenguaje coloquial a su forma estandar ("q" -> "que")."""
    return " ".join(COLOQUIAL.get(p, p) for p in limpiar_texto(texto).split())


# Sinonimos y modismos -> palabra que usan los documentos oficiales
SINONIMOS = [
    (re.compile(r"\b(?:el )?mero mero\b"), "el rector"),
    (re.compile(r"\b(?:pausar|pauso|congelar|congelo)\b"), "baja temporal"),
    (re.compile(r"\bcolegiatura\b"), "costo de reinscripcion"),
    (re.compile(r"\b(?:practicas profesionales|practicas)\b"), "estadias"),
    (re.compile(r"\bextraordinario\b"), "etc extraordinario"),
    (re.compile(r"\b(?:trone|tronaron|truene|reprobaron)\b"), "reprobe"),
]


def aplicar_sinonimos(texto: str) -> str:
    """Cambia modismos por la palabra de los documentos oficiales ("el mero mero" -> "el rector")."""
    for patron, reemplazo in SINONIMOS:
        texto = patron.sub(reemplazo, texto)
    return texto


def quitar_cortesia(texto: str) -> str:
    """Quita saludos y relleno del inicio ("hola buenas, queria saber cuanto cuesta..." ->
    "cuanto cuesta..."). Si no queda nada con contenido, devuelve el texto como estaba
    (asi "hola" sigue siendo un saludo)."""
    resto = CORTESIA_INICIAL.sub("", texto).strip()
    if any(len(p) >= 4 and p not in STOPWORDS for p in resto.split()):
        return resto
    return texto


def raiz(palabra: str) -> str:
    """Raiz de la palabra (stemming de Snowball para espanol): reprobe, repruebo -> reprob."""
    return _STEMMER.stem(palabra) if _STEMMER else palabra


def clave_fonetica(palabra: str) -> str:
    """Como suena en espanol: "vaja" y "baja", "constansia" y "constancia" dan la misma clave."""
    p = palabra.replace("ch", "0").replace("qu", "k").replace("ll", "y").replace("h", "")
    p = re.sub(r"c([ei])", r"s\1", p)
    p = p.replace("c", "k").replace("z", "s").replace("v", "b").replace("w", "u")
    p = re.sub(r"(.)\1+", r"\1", p)      # letras repetidas: "holaaa" -> "hola"
    return p


class Corrector:
    """Corrige palabras desconocidas usando el vocabulario del corpus y los documentos oficiales.

    1) Clave fonetica igual a la de una palabra conocida ("nesesito" -> "necesito").
    2) Si no, la palabra conocida mas parecida por distancia de edicion (difflib), solo si
       es muy parecida (>= 0.8) y de largo similar ("questa" -> "cuesta").
    Las palabras que no se parecen a nada se dejan igual: asi la puerta de entrada puede
    detectar que se pregunta por algo sin informacion oficial ("wifi").
    """

    MIN_LARGO = 4
    PARECIDO_MINIMO = 0.8

    def __init__(self, vocabulario: set[str]):
        self.vocabulario = vocabulario
        self.raices = {raiz(p) for p in vocabulario}
        self.por_clave: dict[str, str] = {}
        for p in sorted(vocabulario, key=len):
            self.por_clave.setdefault(clave_fonetica(p), p)
        self._lista = sorted(vocabulario)

    def conocida(self, palabra: str) -> bool:
        return palabra in self.vocabulario or raiz(palabra) in self.raices

    def corregir_palabra(self, palabra: str) -> str:
        if len(palabra) < self.MIN_LARGO or palabra.isdigit() or self.conocida(palabra):
            return palabra
        por_sonido = self.por_clave.get(clave_fonetica(palabra))
        if por_sonido:
            return por_sonido
        import difflib
        candidatas = [p for p in self._lista if abs(len(p) - len(palabra)) <= 1 and len(p) >= self.MIN_LARGO]
        cerca = difflib.get_close_matches(palabra, candidatas, n=1, cutoff=self.PARECIDO_MINIMO)
        return cerca[0] if cerca else palabra

    def corregir(self, texto: str) -> str:
        return " ".join(self.corregir_palabra(p) for p in texto.split())


# --------------------------------------------------------------------------
# Clasificador de intenciones
# --------------------------------------------------------------------------
def probabilidades(texto: str, modelo, vectorizador) -> dict:
    """Probabilidad de cada clase (intenciones y, si existe, la clase de rechazo)."""
    x = vectorizador.transform([normalizar_texto(texto)])

    if hasattr(modelo, "predict_proba"):
        probs = modelo.predict_proba(x)[0]
    else:
        # Modelos sin predict_proba: softmax sobre los puntajes de decision
        puntajes = np.atleast_1d(modelo.decision_function(x)[0])
        if puntajes.size == 1:
            puntajes = np.array([-puntajes[0], puntajes[0]])
        e = np.exp(puntajes - puntajes.max())
        probs = e / e.sum()
    return {str(c): float(p) for c, p in zip(modelo.classes_, probs)}


def predecir(texto: str, modelo, vectorizador):
    """Devuelve (clase, confianza) con la clase mas probable (puede ser 'fuera_de_tema')."""
    probs = probabilidades(texto, modelo, vectorizador)
    clase = max(probs, key=probs.get)
    return clase, probs[clase]


def clasificar(texto: str, modelo, vectorizador, excluir=()):
    """Devuelve (intencion, confianza, prob_rechazo).

    La intencion es la mas probable SIN contar la clase de rechazo (ni las de `excluir`).
    Su confianza se normaliza entre las intenciones (como si la clase de rechazo no existiera),
    para que el umbral de confianza tenga la misma escala con o sin esa clase.
    prob_rechazo es la probabilidad de que la pregunta no se pueda responder con informacion de la UPQ.
    """
    probs = probabilidades(texto, modelo, vectorizador)
    p_rechazo = probs.pop(INTENCION_RECHAZO, 0.0)
    for c in excluir:
        probs.pop(c, None)
    intencion = max(probs, key=probs.get)
    total = sum(probs.values()) or 1.0
    return intencion, probs[intencion] / total, p_rechazo


# --------------------------------------------------------------------------
# Busqueda en la base de conocimiento
# --------------------------------------------------------------------------
def buscar(texto: str, buscador: dict, k: int = 3):
    """Devuelve los k fragmentos mas parecidos como lista de dicts con 'similitud'.

    buscador["knn"] es un KNeighborsClassifier (metric="cosine") entrenado con un
    vector TF-IDF por fragmento y la etiqueta = posicion del fragmento. Sus k vecinos
    mas cercanos son los fragmentos mas parecidos; similitud = 1 - distancia coseno.
    """
    q = buscador["vectorizador"].transform([normalizar_texto(texto)])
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

        # Vocabulario conocido: palabras del corpus y de los documentos oficiales
        textos = list(corpus["texto"]) + list(corpus["respuesta"].dropna()) + [
            f"{f['titulo']} {f.get('palabras_clave', '')} {f['texto']}" for f in self.buscador["fragmentos"]
        ]
        self.vocabulario = {p for t in textos for p in normalizar_texto(t).split()}
        self.corrector = Corrector(self.vocabulario)

        fuentes = pd.read_csv(data_dir / "fuentes_intenciones.csv").fillna("")
        self.fuentes = {
            f.intencion: {"titulo": f.fuente_titulo, "url": f.fuente_url}
            for f in fuentes.itertuples() if f.fuente_url
        }

        self.umbral = float(getattr(self.modelo, "umbral_recomendado_", UMBRAL_POR_DEFECTO))
        self.umbral_busqueda = float(self.buscador.get("umbral", UMBRAL_BUSQUEDA_POR_DEFECTO))
        self.umbral_rechazo = float(getattr(self.modelo, "umbral_rechazo_", UMBRAL_RECHAZO_POR_DEFECTO))
        self.umbral_rechazo_alto = float(getattr(self.modelo, "umbral_rechazo_alto_", UMBRAL_RECHAZO_ALTO_POR_DEFECTO))
        self.algoritmo = getattr(self.modelo, "nombre_algoritmo_", type(self.modelo).__name__)

    def comprender(self, texto: str) -> str:
        """Procesamiento de lenguaje natural de la pregunta antes de clasificarla:
        normaliza, quita saludos/relleno y corrige la ortografia contra el vocabulario oficial."""
        return aplicar_sinonimos(self.corrector.corregir(quitar_cortesia(normalizar_texto(texto))))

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
        texto = self.comprender(texto)
        intencion, confianza, p_rechazo = clasificar(texto, self.modelo, self.vectorizador)

        # 0) Puerta de entrada: si la pregunta no es de la UPQ, se dice que no se tiene esa
        #    informacion y la memoria no cambia (no se "pega" al tema anterior).
        motivo = self._motivo_fuera_de_tema(texto, confianza, p_rechazo, ctx)
        if motivo:
            return {
                "intencion": intencion, "confianza": round(confianza, 4), "rechazo": round(p_rechazo, 4),
                "tipo": "fuera_de_tema", "respuesta": motivo, "fuentes": [], "relacionados": [],
                "contexto": ctx,
            }

        # A) "Dame mas detalles"
        if intencion == INTENCION_DETALLES and confianza >= umbral:
            # A1) "dame mas detalles DE LAS BECAS": si la peticion trae su propio tema,
            #     se responde ese tema (no el anterior).
            tema = self._tema_en_peticion(texto, umbral)
            if tema == "":                       # trae un tema, pero ajeno a la UPQ
                return {
                    "intencion": intencion, "confianza": round(confianza, 4), "rechazo": round(p_rechazo, 4),
                    "tipo": "fuera_de_tema", "respuesta": MENSAJE_FUERA_DE_TEMA, "fuentes": [], "relacionados": [],
                    "contexto": ctx,
                }
            if tema:
                texto, intencion = tema, None   # se continua como pregunta nueva con el tema
            # A2) Sin tema propio: se amplia el tema anterior con la base de conocimiento
            elif ctx["pregunta"]:
                r = self._detalles(ctx, confianza)
                r["rechazo"] = round(p_rechazo, 4)
                r["contexto"] = _actualizar_contexto(ctx, r, ctx["pregunta"])
                return r
        if intencion is None:
            intencion, confianza, _ = clasificar(texto, self.modelo, self.vectorizador)

        # B) Preguntas de seguimiento: se interpretan junto con la pregunta anterior
        texto_efectivo, uso_contexto = texto, False
        if ctx["pregunta"] and intencion not in INTENCIONES_CONVERSACION:
            combinado = f"{ctx['pregunta']} {texto}"[-MAX_CARACTERES_CONTEXTO:]
            seguimiento = es_seguimiento(texto)

            # B1) "¿y cuánto cuesta?" / "¿y a qué hora?": atributo del tema anterior.
            #     Se busca en los documentos de ese tema con la pregunta combinada.
            atributo = intencion if intencion in INTENCIONES_ATRIBUTO else None
            if seguimiento and atributo is None \
                    and len(limpiar_texto(texto).split()) <= MAX_PALABRAS_SEGUIMIENTO_ATRIBUTO:
                atributo = atributo_por_palabras(texto)      # "¿y hasta cuándo pago?" -> fecha
            if seguimiento and atributo and ctx["temas"]:
                intencion = atributo
                # Se busca con la frase nueva + el vocabulario del atributo, dentro de los temas anteriores
                # (como ya se limita al tema, basta la mitad del umbral de similitud)
                consulta = f"{texto} {VOCABULARIO_ATRIBUTO[intencion]}"
                candidatos = [
                    f for f in buscar(consulta, self.buscador, k=len(self.buscador["fragmentos"]))
                    if f["tema"] in ctx["temas"] and f["similitud"] >= self.umbral_busqueda / 2
                ]
                if candidatos:
                    r = self._respuesta_fragmento(candidatos, intencion, confianza)
                    r["rechazo"] = round(p_rechazo, 4)
                    r["uso_contexto"] = True
                    r["contexto"] = _actualizar_contexto(ctx, r, combinado)
                    return r

            # B2) "¿y las fotos?": un documento del tema anterior que responda la frase nueva
            palabras = limpiar_texto(texto).split()
            if ctx["temas"] and (seguimiento or len(palabras) <= 3):
                del_tema = [
                    f for f in buscar(texto, self.buscador, k=len(self.buscador["fragmentos"]))
                    if f["tema"] in ctx["temas"] and f["similitud"] >= self.umbral_busqueda
                ]
                if del_tema and (confianza < umbral or intencion == ctx["intencion"]):
                    r = self._respuesta_fragmento(del_tema, intencion, confianza)
                    r["rechazo"] = round(p_rechazo, 4)
                    r["uso_contexto"] = True
                    r["contexto"] = _actualizar_contexto(ctx, r, combinado)
                    return r

            # B3) Frase de seguimiento o muy corta que SOLA no alcanza el umbral
            #     (sin contexto no se podria responder): se prueba junto con la pregunta
            #     anterior y se usa solo si asi se entiende como el mismo tema.
            #     Si la frase sola ya se entiende, se respeta: es un tema nuevo.
            if confianza < umbral and (seguimiento or len(palabras) <= 3):
                intencion_comb, confianza_comb, _ = clasificar(combinado, self.modelo, self.vectorizador)
                if intencion_comb == ctx["intencion"] and confianza_comb >= umbral:
                    texto_efectivo, uso_contexto = combinado, True

        r = self._responder_simple(texto_efectivo, umbral)
        r["rechazo"] = round(p_rechazo, 4)
        if uso_contexto:
            r["uso_contexto"] = True
        r["contexto"] = _actualizar_contexto(ctx, r, texto_efectivo)
        return r

    # ------------------------------------------------------------------
    # Puerta de entrada y peticiones con tema
    # ------------------------------------------------------------------
    def _motivo_fuera_de_tema(self, texto: str, confianza: float, p_rechazo: float, ctx: dict) -> str | None:
        """Mensaje si no se puede responder con informacion de la UPQ; None si se puede.

        Zonas segun la probabilidad de la clase de rechazo:
          - alta  (>= umbral_rechazo_alto): se rechaza, salvo un documento oficial muy parecido
            (p. ej. "perdi mi credencial").
          - dudosa (>= umbral_rechazo): se responde solo si hay evidencia: intencion muy segura,
            documento muy parecido, o un seguimiento con documento del tema anterior ("¿y las fotos?").
          - baja: flujo normal.
        """
        limpio = limpiar_texto(texto)
        if not limpio:                                     # vacio o solo signos ("???")
            return MENSAJE_FUERA_DE_TEMA
        if OTRAS_INSTITUCIONES.search(limpio) and not MENCION_UPQ.search(limpio):
            return MENSAJE_OTRA_INSTITUCION
        if PREGUNTAS_RELOJ.search(limpio) or PEDIDOS_DANINOS.search(limpio):
            return MENSAJE_FUERA_DE_TEMA
        resultados = buscar(texto, self.buscador, k=len(self.buscador["fragmentos"]))
        # Ninguna palabra con contenido se conoce y ningun documento se parece ("jajaja", "asdfgh"):
        # no hay de que responder, aunque el clasificador diga otra cosa por parecido de letras.
        contenido = [p for p in limpio.split() if len(p) >= 4]
        if contenido and all(not self.corrector.conocida(p) for p in contenido) \
                and resultados[0]["similitud"] < self.umbral_busqueda:
            return MENSAJE_FUERA_DE_TEMA
        if p_rechazo < self.umbral_rechazo:
            return None

        documento_fuerte = resultados[0]["similitud"] >= FACTOR_FRAGMENTO_FUERTE * self.umbral_busqueda
        # Seguimiento corto ("¿y las fotos?") con un documento del tema anterior que lo responde
        seguimiento_con_documento = bool(
            ctx["pregunta"] and ctx["temas"] and (es_seguimiento(texto) or len(limpio.split()) <= 3)
            and any(f["tema"] in ctx["temas"] and f["similitud"] >= self.umbral_busqueda for f in resultados)
        )
        if p_rechazo >= self.umbral_rechazo_alto:
            return None if documento_fuerte or seguimiento_con_documento else MENSAJE_FUERA_DE_TEMA

        # Zona dudosa: hace falta evidencia para responder.
        # Una palabra que no aparece en ningun lado (corpus ni documentos), como "wifi",
        # indica que se pregunta por algo de lo que no hay informacion oficial.
        if any(len(p) >= 4 and not self.corrector.conocida(p) for p in limpio.split()):
            return MENSAJE_FUERA_DE_TEMA
        if documento_fuerte or confianza >= CONFIANZA_DUDOSA or seguimiento_con_documento:
            return None
        return MENSAJE_FUERA_DE_TEMA

    def _tema_en_peticion(self, texto: str, umbral: float) -> str | None:
        """En "dame mas detalles de las becas" devuelve "becas".

        None si la peticion no trae tema ("dame mas detalles"); "" si trae un tema ajeno
        a la UPQ ("dame mas detalles de la segunda guerra mundial").
        """
        resto = " ".join(p for p in limpiar_texto(texto).split() if p not in PALABRAS_PETICION)
        if not resto or max(len(p) for p in resto.split()) < 4:   # solo relleno: no trae tema
            return None
        intencion, confianza, p_rechazo = clasificar(resto, self.modelo, self.vectorizador)
        if p_rechazo >= self.umbral_rechazo and confianza < CONFIANZA_DUDOSA:
            return ""
        if intencion not in INTENCIONES_CONVERSACION and confianza >= umbral:
            return resto
        return None

    def _detalles(self, ctx: dict, confianza: float) -> dict:
        """Siguiente fragmento del tema anterior que aun no se mostro (uno por peticion).

        Se ordenan por parecido con la pregunta anterior + su respuesta, para ampliar
        primero lo que se respondio y despues lo demas del tema.
        """
        base = {"intencion": INTENCION_DETALLES, "confianza": round(confianza, 4)}
        respuesta_anterior = self.respuestas.get(ctx["intencion"], "")
        consulta = f"{ctx['pregunta']} {respuesta_anterior}"
        todos = buscar(consulta, self.buscador, k=len(self.buscador["fragmentos"]))
        nuevos = [
            f for f in todos
            if f["titulo"] not in ctx["mostrados"]
            and not repite_informacion(f["texto"], respuesta_anterior)   # no repetir lo ya dicho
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
        intencion, confianza, _ = clasificar(texto, self.modelo, self.vectorizador)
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
            relacionados = [
                _publico(r) for r in relevantes
                if r["tema"] in temas and not repite_informacion(r["texto"], self.respuestas[intencion])
            ][:2]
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


def atributo_por_palabras(texto: str) -> str | None:
    """Atributo que pide un seguimiento corto por sus palabras: "¿y hasta cuándo pago?" -> fecha.

    Sirve cuando el clasificador manda la frase a otro tema (p. ej. `pagos_sii` por "pago")
    aunque en realidad pregunta un dato del tema anterior. La fecha va primero porque
    "¿hasta cuándo pago?" pregunta una fecha, no un precio.
    """
    for atributo, patron in PATRONES_ATRIBUTO:
        if patron.search(limpiar_texto(texto)):
            return atributo
    return None


def repite_informacion(fragmento: str, respuesta: str, limite: float = 0.6) -> bool:
    """¿El fragmento dice casi lo mismo que la respuesta ya dada? (coeficiente de solapamiento
    de palabras con contenido). Evita que "dame mas informacion" repita el mismo texto."""
    a = {p for p in normalizar_texto(fragmento).split() if len(p) >= 4 and p not in STOPWORDS}
    b = {p for p in normalizar_texto(respuesta).split() if len(p) >= 4 and p not in STOPWORDS}
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) >= limite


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
