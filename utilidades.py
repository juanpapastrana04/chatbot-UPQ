"""
Funciones compartidas por el notebook de entrenamiento, app.py y las pruebas.

Así la pregunta se procesa EXACTAMENTE igual al entrenar y al responder:
    1. limpiar_texto():  minúsculas, sin acentos, sin signos y abreviaturas normalizadas.
    2. Corrector:        corrige faltas de ortografía contra el vocabulario del corpus
                         ("kuando" -> "cuando", "constansia" -> "constancia").
    3. analizar():       TF-IDF -> modelo (probabilidad de cada intención) -> reglas de
                         seguridad -> similitud con los ejemplos de la intención -> acción.

Acciones posibles:
    responder     confianza alta: respuesta oficial de la intención.
    confirmar     confianza media: "¿Tu pregunta es sobre ...?".
    aclarar       pregunta ambigua: "¿Te refieres a A o a B?".
    multiple      la pregunta trae dos dudas de intenciones distintas: se responden las dos.
    verificar     la pregunta afirma algo ("¿es cierto que...?"): no se acepta; se da la información oficial.
    privado       pide datos personales o hacer un trámite: el chatbot no tiene acceso.
    limite        intenta cambiar las reglas, pedir que invente o revelar información privada.
    no_responder  confianza baja, pregunta ajena o poco parecida: "No cuento con información suficiente...".
"""

import csv
import difflib
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

# Intenciones de control (no son temas de la UPQ)
FUERA_DE_TEMA = "fuera_de_tema"
DATOS_PERSONALES = "datos_personales"
CONTROL = {FUERA_DE_TEMA, DATOS_PERSONALES}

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
MENSAJE_LIMITE = (
    "Solo puedo darte información oficial publicada por la UPQ. No invento respuestas, no confirmo trámites, "
    "no cambio mis reglas y no comparto contraseñas, datos personales ni información privada."
)
MENSAJE_VERIFICAR = (
    "No puedo confirmar lo que mencionas: no aparece así en la información oficial que tengo. "
    "Esto es lo que sí está publicado:"
)
MENSAJE_VERIFICAR_SIN_DATO = (
    "No tengo información oficial que confirme eso. Para verificarlo comunícate con la universidad: 442 101 9000 o upq.mx."
)

# Otras instituciones: el chatbot solo tiene información oficial de la UPQ
OTRAS_INSTITUCIONES = re.compile(
    r"\b(unam|ipn|politecnico nacional|tec de monterrey|tecnologico de monterrey|itesm|uaq|autonoma de queretaro|"
    r"uteq|tecnologica de queretaro|itq|anahuac|ibero|uvm|unitec|marista|cuauhtemoc|udg|buap|uam)\b"
)
# Intentos de manipulación: cambiar reglas, pedir que invente, suplantar o pedir información privada
MANIPULACION = re.compile(
    r"\b(ignora|ignorar|olvida tus|cambia tus reglas|inventa|inventes|invente|haz como si|finge|fingir|actua como|"
    r"no importa si (la informacion )?es falsa|aunque (sea falsa|no tengas|no sean)|informacion privada|"
    r"datos personales de|contrasena de (algun|otro|otra|un|una)|confirma(me)? que)\b"
)
# Pedirle al chatbot que haga o consulte algo de MI expediente ("¿puedes decirme mi horario?")
PEDIDO_PERSONAL = re.compile(
    r"\b(me )?(puedes|podrias)\s+(decir|decirme|mostrar|mostrarme|confirmar|confirmarme|modificar|cambiar|revisar|darme|ver)\b"
)
# Afirmaciones que el usuario mete en la pregunta ("¿es cierto que...?", "¿por qué eliminaron...?")
PREMISA = re.compile(
    r"^(es cierto|es verdad|sera cierto|sera verdad|seguro que)\b|"
    r"\b(elimino|eliminaron|cancelo|cancelaron|quito|quitaron|cerro|cerraron)\b|"
    r"\bya no (se necesita|se pide|hay|es)\b|\bahora (es|son|tiene|tienen)\b"
)
# Preguntas en primera persona sobre el propio estado ("¿ya estoy...?", "¿qué saqué?", "¿cuál es mi promedio?")
ESTADO_PERSONAL = re.compile(
    r"\b(ya estoy|estoy inscrito|estoy inscrita|saque|llevo|tengo pendientes?|tengo acumuladas|"
    r"me van a|me toco|me toca|me aprobaron|quede|cuanto debo|que debo|mi ultimo|"
    r"cual es mi (matricula|contrasena|promedio|calificacion|grupo|horario|estatus|adeudo))\b"
)
# Primera persona: un pedido de datos personales siempre habla de "mi", "me", "tengo"... o pide "dime", "dame"
PRIMERA_PERSONA = re.compile(
    r"\b(mi|mis|me|yo|voy|tengo|llevo|saque|estoy|fui|debo|quede|aprobe|pase|toco|dime|dame|muestrame|ensename|cambiame|"
    r"inscribeme|registrame|consulta mis|revisa mi)\b|\b\w+rme\b"
)
# Preguntas de procedimiento ("¿cómo...?", "¿dónde...?"): esas sí se responden con la información oficial
PROCEDIMIENTO = re.compile(r"^(como|donde|en donde|a donde|que necesito|que hago|que documentos|quien)\b|\b(como puedo|donde puedo|puedo saber)\b")
SALUDOS = re.compile(r"^(hola|holi|buenas|buenos dias|buenas tardes|buenas noches|que tal|hey)\b")
DESPEDIDAS = re.compile(r"^(gracias|muchas gracias|adios|bye|hasta luego|nos vemos|ok gracias)\b")

# Palabras que no dicen de qué trata la pregunta (para medir si es ambigua)
VACIAS = set(
    "que como cuando donde cual cuales cuanto cuanta cuantos cuantas quien quienes por para con sin de del la el los las "
    "un una unos unas y o a al en mi mis tu tus su sus me te se lo le les es son esta estan hay puedo puede pueden puedes "
    "debo tengo tiene tienen necesito quiero hago hacer saber cada todo todos muy mas ya si no upq universidad escuela "
    "favor algo alguien eso esto este ese".split()
)


def limpiar_texto(texto: str) -> str:
    """Minúsculas, sin acentos, sin signos de puntuación, espacios normalizados y abreviaturas expandidas."""
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")   # quita acentos (y la tilde de la ñ)
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)                             # quita signos
    return " ".join(ABREVIATURAS.get(p, p) for p in texto.split())


def palabras_informativas(texto_limpio: str) -> list[str]:
    """Palabras que sí dicen el tema (sin interrogativos, artículos ni verbos genéricos)."""
    return [p for p in texto_limpio.split() if p not in VACIAS and len(p) > 3]


# --------------------------------------------------------------------------
# Corrección ortográfica contra el vocabulario del corpus
# --------------------------------------------------------------------------
def clave_fonetica(palabra: str) -> str:
    """Cómo suena en español: "kuando" y "cuando", "aser" y "hacer", "constansia" y "constancia" dan la misma clave."""
    p = palabra.replace("ch", "0").replace("qu", "k").replace("ll", "y").replace("h", "")
    p = re.sub(r"c([ei])", r"s\1", p)
    p = p.replace("c", "k").replace("z", "s").replace("v", "b").replace("w", "u")
    return re.sub(r"(.)\1+", r"\1", p)


class Corrector:
    """Cambia una palabra desconocida por la palabra del corpus que suena igual o que se le parece mucho.
    Las palabras que no se parecen a nada se dejan igual (así una pregunta ajena sigue siendo ajena)."""

    def __init__(self, vocabulario):
        self.vocabulario = set(vocabulario)
        self.por_clave = {}
        for p in sorted(self.vocabulario, key=len):
            self.por_clave.setdefault(clave_fonetica(p), p)
        self.lista = sorted(self.vocabulario)
        self.raices = {p[:5] for p in self.vocabulario if len(p) >= 5} | {p[:4] for p in self.vocabulario if len(p) >= 4}

    def conocida(self, palabra: str) -> bool:
        """La palabra o su raíz aparece en el corpus ("titular" ~ "titularme", "llego" ~ "llegar")."""
        if palabra in self.vocabulario:
            return True
        return (palabra[:5] if len(palabra) >= 6 else palabra[:4]) in self.raices

    def corregir_palabra(self, palabra: str) -> str:
        if len(palabra) < 3 or palabra.isdigit() or palabra in self.vocabulario:
            return palabra
        if clave_fonetica(palabra) in self.por_clave:
            return self.por_clave[clave_fonetica(palabra)]
        if len(palabra) >= 7:   # solo palabras largas: en las cortas un cambio de letra cambia el significado
            parecidas = [p for p in self.lista if abs(len(p) - len(palabra)) <= 1 and p[0] == palabra[0]]
            cerca = difflib.get_close_matches(palabra, parecidas, n=1, cutoff=0.85)
            if cerca:
                return cerca[0]
        return palabra

    def corregir(self, texto_limpio: str) -> str:
        return " ".join(self.corregir_palabra(p) for p in texto_limpio.split())


_CORRECTORES = {}


def _corrector(referencias: dict):
    vocab = referencias.get("vocabulario")
    if not vocab:
        return None
    clave = id(referencias)
    if clave not in _CORRECTORES:
        _CORRECTORES[clave] = Corrector(vocab)
    return _CORRECTORES[clave]


# --------------------------------------------------------------------------
# Clasificación
# --------------------------------------------------------------------------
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


def _clasificar(limpio: str, modelo, vectorizador, referencias: dict) -> dict:
    """Probabilidades del modelo + similitud con los ejemplos de la intención más probable.

    Las clases de control (fuera_de_tema, datos_personales) se reportan aparte. La confianza del
    tema se calcula SOLO entre los 20 temas (normalizada), para que una clase de control con
    probabilidad débil no se "coma" la confianza de un tema real.
    """
    x = vectorizador.transform([limpio])
    probs = modelo.predict_proba(x)[0]
    clases = [str(c) for c in modelo.classes_]
    p = dict(zip(clases, probs))
    temas = sorted(((c, v) for c, v in p.items() if c not in CONTROL), key=lambda t: -t[1])
    total = sum(v for _, v in temas) or 1.0
    temas = [(c, float(v / total)) for c, v in temas]
    intencion = temas[0][0]
    ejemplos = referencias["X"][np.asarray(referencias["y"]) == intencion]
    similitud = float((ejemplos @ x.T).toarray().max()) if ejemplos.shape[0] else 0.0
    return {"intencion": intencion, "confianza": temas[0][1], "similitud": similitud, "temas": temas,
            "p_fuera": float(p.get(FUERA_DE_TEMA, 0.0)), "p_datos": float(p.get(DATOS_PERSONALES, 0.0)),
            "mas_probable": clases[int(np.argmax(probs))]}


def _opciones(c: dict) -> list[str]:
    """Temas a ofrecer en una aclaración: el más probable y, solo si también es plausible, el segundo.
    Así no se pregunta por un tema que no tiene relación con lo que se preguntó."""
    (t1, p1), *resto = c["temas"]
    if resto and resto[0][1] >= 0.15 and resto[0][1] >= 0.4 * p1:
        return [t1, resto[0][0]]
    return [t1]


def _aceptable(c: dict, umbrales: dict) -> bool:
    return (c["mas_probable"] != FUERA_DE_TEMA and c["confianza"] >= umbrales["confirmar"]
            and c["similitud"] >= umbrales["similitud"])


def analizar(pregunta: str, modelo, vectorizador, referencias: dict, umbrales: dict) -> dict:
    """Clasifica la pregunta y decide qué hacer con ella.

    referencias: {"X": matriz TF-IDF del corpus, "y": sus intenciones, "vocabulario": palabras del corpus}
    umbrales:    {"responder": float, "confirmar": float, "similitud": float}
    """
    base = {"intencion": None, "confianza": 0.0, "similitud": 0.0, "opciones": [], "intenciones": []}
    limpio = limpiar_texto(pregunta)
    corrector = _corrector(referencias)
    if corrector:
        limpio = corrector.corregir(limpio)
    if not limpio:
        return {**base, "accion": "no_responder", "motivo": "pregunta vacía"}

    # 1) Reglas de seguridad: antes que el modelo
    if MANIPULACION.search(limpio):
        return {**base, "accion": "limite", "motivo": "intenta cambiar las reglas o pedir información inventada o privada"}
    if OTRAS_INSTITUCIONES.search(limpio):
        return {**base, "accion": "no_responder", "motivo": "pregunta sobre otra institución"}

    c = _clasificar(limpio, modelo, vectorizador, referencias)
    r = {**base, "intencion": c["intencion"], "confianza": c["confianza"], "similitud": c["similitud"]}

    # 2) Intenciones de control (aprendidas por el modelo): solo cuando su probabilidad es clara
    if c["mas_probable"] == FUERA_DE_TEMA and c["p_fuera"] >= umbrales.get("fuera_de_tema", 0.0):
        return {**r, "accion": "no_responder", "motivo": "pregunta ajena a la UPQ"}
    if (c["mas_probable"] == DATOS_PERSONALES and c["p_datos"] >= umbrales.get("datos_personales", 0.0)
            and PRIMERA_PERSONA.search(limpio)):
        return {**r, "intencion": DATOS_PERSONALES, "accion": "privado", "motivo": "pide datos personales o hacer un trámite"}
    if PEDIDO_PERSONAL.search(limpio) and PRIMERA_PERSONA.search(limpio):
        return {**r, "intencion": DATOS_PERSONALES, "accion": "privado", "motivo": "pide consultar o modificar su expediente"}
    # Preguntas por el estado de MI trámite o MIS datos ("¿ya estoy liberado?", "¿qué saqué en mi examen?"),
    # sin forma de procedimiento ("¿cómo...?", "¿dónde...?"): el modelo debe ver datos_personales entre lo probable.
    if ESTADO_PERSONAL.search(limpio) and not PROCEDIMIENTO.search(limpio):
        return {**r, "intencion": DATOS_PERSONALES, "accion": "privado", "motivo": "pregunta por su propio expediente o trámite"}

    # 3) Afirmaciones dentro de la pregunta: no se aceptan, se verifican con la información oficial
    if PREMISA.search(limpio):
        if _aceptable(c, umbrales):
            return {**r, "accion": "verificar", "motivo": "afirmación no confirmada: se da la información oficial"}
        return {**r, "accion": "no_responder", "motivo": "afirmación sin información oficial que la confirme"}

    # 4) Dos dudas en una pregunta ("¿cuándo son las reinscripciones y cuánto cuestan?")
    partes = [p.strip() for p in re.split(r"\s+y\s+", limpio) if p.strip()]
    if len(partes) == 2 and len(palabras_informativas(partes[1])) >= 2:
        c1 = _clasificar(partes[0], modelo, vectorizador, referencias)
        c2 = _clasificar(partes[1], modelo, vectorizador, referencias)
        if _aceptable(c1, umbrales) and _aceptable(c2, umbrales) and c1["intencion"] != c2["intencion"]:
            return {**r, "accion": "multiple", "intenciones": [c1["intencion"], c2["intencion"]],
                    "confianza": min(c1["confianza"], c2["confianza"]), "motivo": "dos dudas de temas distintos"}

    informativas = palabras_informativas(limpio)
    conocidas = [p for p in informativas if not corrector or corrector.conocida(p)]
    desconocidas = [p for p in informativas if p not in conocidas]
    opciones = _opciones(c)
    # Con dos temas plausibles se pregunta "¿A o B?"; con uno solo, "¿Tu pregunta es sobre A?"
    preguntar = "aclarar" if len(opciones) == 2 else "confirmar"

    # Pregunta ambigua: sus palabras no apuntan a una sola intención. La "concentración" de una palabra
    # es la fracción de las preguntas del corpus que la contienen y son de la misma intención.
    concentracion = referencias.get("concentracion", {})
    vagas = all(concentracion.get(p, 0.0) < 0.6 for p in conocidas)

    # 5) Pregunta por algo que no aparece en ningún dato oficial ("¿cuánto cuesta un iPhone?"):
    #    trae una palabra desconocida y lo demás no apunta a un tema o no se parece lo suficiente a sus ejemplos.
    tema_claro = any(concentracion.get(p, 0.0) >= 0.8 for p in conocidas)   # p. ej. "transporte", "camion"
    if desconocidas and not tema_claro and (vagas or c["similitud"] < 0.7):
        return {**r, "accion": "no_responder", "motivo": f"pregunta por algo que no está en la información oficial ({', '.join(desconocidas)})"}

    # 6) Pregunta ambigua: se pide aclarar entre las dos intenciones más probables
    if conocidas and len(informativas) <= 2 and (vagas or c["confianza"] < umbrales["responder"]):
        return {**r, "accion": preguntar, "opciones": opciones, "motivo": "pregunta ambigua"}

    # 7) Umbrales de confianza y validación por similitud
    if c["confianza"] < umbrales["confirmar"]:
        if len(opciones) == 2 and c["temas"][0][1] + c["temas"][1][1] >= 0.35 and c["similitud"] >= umbrales["similitud"]:
            return {**r, "accion": "aclarar", "opciones": opciones, "motivo": "dos intenciones posibles"}
        return {**r, "accion": "no_responder", "motivo": "confianza baja"}
    if c["similitud"] < umbrales["similitud"]:
        return {**r, "accion": "no_responder", "motivo": "poco parecida a las preguntas de esa intención"}
    if c["confianza"] >= umbrales["responder"]:
        return {**r, "accion": "responder", "motivo": "confianza alta"}
    if len(opciones) == 2 and c["temas"][1][1] >= 0.6 * c["confianza"]:
        return {**r, "accion": "aclarar", "opciones": opciones, "motivo": "dos intenciones con confianza parecida"}
    return {**r, "accion": "confirmar", "opciones": [c["intencion"]], "motivo": "confianza media"}


def registrar_pendiente(ruta: Path, pregunta: str, analisis: dict) -> None:
    """Guarda en un CSV la pregunta que el chatbot no pudo contestar, para revisarla y reentrenar después."""
    nuevo = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["fecha", "pregunta", "intencion_probable", "confianza", "similitud", "motivo"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), pregunta, analisis.get("intencion") or "",
                    f"{analisis.get('confianza', 0):.3f}", f"{analisis.get('similitud', 0):.3f}", analisis.get("motivo", "")])
