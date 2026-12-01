"""Bateria de preguntas "como las escribiria un alumno" (NO estan en el corpus).

Se usa para medir el sistema completo (clasificador + busqueda + memoria + fallback):

    python tests/preguntas_reales.py

Cada caso es (pregunta, intencion esperada). "NO" = debe responder "no tengo esa informacion".
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chatbot import Chatbot  # noqa: E402

CASOS = [
    # --- Frases largas, con saludo o contexto antes de la pregunta
    ("hola buenas tardes, quería saber cuánto cuesta reinscribirme este cuatrimestre", "costos"),
    ("oye una pregunta, ¿qué carreras tienen en la politécnica?", "carreras"),
    ("buen día, soy de nuevo ingreso y no sé dónde ver mi horario", "horarios"),
    ("disculpa, me podrías decir qué necesito para titularme?", "titulacion"),
    ("hola! reprobé cálculo diferencial y no sé qué hacer, ayuda", "reprobar"),
    ("perdón la molestia, ¿cuándo empiezan las vacaciones de diciembre?", "calendario_escolar"),
    ("buenas noches, mi mamá quiere saber si hay becas para alumnos de bajos recursos", "becas"),
    ("qué onda, ¿a qué hora sale el camión de la ruta de pedro escobedo en la mañana?", "transporte"),
    ("hola, se me perdió la credencial en el camión, ¿cómo saco otra?", "credencial"),
    ("tengo una duda, ¿el servicio social cuántas horas son?", "servicio_social"),
    # --- Sin acentos, mayusculas, abreviaturas y faltas de ortografia
    ("CUANTO CUESTA LA REINSCRIPCION", "costos"),
    ("q carreras ofrecen", "carreras"),
    ("xq no aparece mi pago en el sii", "pagos_sii"),
    ("komo me titulo", "titulacion"),
    ("cuanto questa el kardex", "costos"),
    ("donde esta la uni", "ubicacion"),
    ("ke ago si repruebo", "reprobar"),
    ("cuando son las inscripsiones", "reinscripcion"),
    ("nesesito una constansia de estudios", "tramites_constancias"),
    ("ay becas?", "becas"),
    ("se me olvido la contrasena del sii", "contrasenas"),
    ("como me doy de vaja", "bajas"),
    ("telefono de la upq porfa", "contacto"),
    ("tienen maestria en ingenieria?", "posgrado"),
    ("kiero cambiarme de carrera", "cambio_carrera"),
    ("cuando es el etc", "etc"),
    ("recursar materia como le ago", "recursamiento"),
    ("ruta 3 horario", "transporte"),
    ("info de estadias", "estadias"),
    ("factura del pago de reinscripcion", "facturacion"),
    # --- Sinonimos y formas de hablar
    ("¿cuánto sale la colegiatura?", "costos"),
    ("¿qué onda con las becas, cómo las pido?", "becas"),
    ("¿cómo llego a la escuela desde el centro de Querétaro?", "ubicacion"),
    ("me cacharon reprobado en inglés, ¿lo puedo volver a cursar?", "recursamiento"),
    ("¿qué pasa si no paso una materia?", "reprobar"),
    ("¿puedo pausar la carrera un cuatri?", "bajas"),
    ("¿quién es el mero mero de la universidad?", "autoridades"),
    ("¿la escuela tiene posgrados?", "posgrado"),
    ("¿dónde estaciono mi coche?", "estacionamiento"),
    ("no me deja entrar a mi correo de la uni", "contrasenas"),
    ("¿cuándo es el último día de clases?", "calendario_escolar"),
    ("¿hasta cuándo puedo pagar la reinscripción?", "reinscripcion"),
    ("¿qué papeles piden para el examen de admisión?", "admision"),
    ("¿cuánto cuesta la ficha para entrar?", "admision"),
    ("¿dónde hago mis prácticas profesionales?", "estadias"),
    ("¿quién me firma la liberación del servicio social?", "servicio_social"),
    ("me equivoqué de carrera, ¿qué hago?", "cambio_carrera"),
    ("¿cómo saco el certificado para irme a otra universidad?", "tramites_constancias"),
    ("¿cada cuánto pasa el transporte?", "transporte"),
    ("¿cuál es el correo de servicios escolares?", "contacto"),
    ("¿qué ingenierías hay?", "carreras"),
    ("¿hay licenciatura en administración?", "carreras"),
    ("¿cuántos NC puedo tener antes de que me den de baja?", "reprobar"),
    ("¿qué es una evaluación a título?", "etc"),
    ("¿en qué fechas me reinscribo para enero?", "reinscripcion"),
    ("ya pagué la reinscripción pero no me sale la carga", "pagos_sii"),
    ("¿cuánto cuesta reponer la credencial?", "credencial"),
    ("¿cuál es el horario de la biblioteca?", "NO"),
    # --- Dos temas en una frase (se acepta cualquiera de los dos)
    ("¿cuánto cuesta y cuándo es la reinscripción?", "costos|reinscripcion"),
    ("reprobé, ¿me conviene recursar o hacer ETC?", "reprobar|etc|recursamiento"),
    # --- Conversacion
    ("muchas gracias, me sirvió mucho", "despedida"),
    ("buenas", "saludo"),
    ("ok gracias bye", "despedida"),
    ("ayúdame", "saludo|NO"),
    # --- Fuera de tema
    ("¿cuál es la capital de Francia?", "NO"),
    ("¿me recomiendas una serie?", "NO"),
    ("hazme un ensayo de 2 páginas", "NO"),
    ("¿cuánto cuesta una renta en Juriquilla?", "NO"),
    ("¿qué es la inteligencia artificial?", "NO"),
    ("¿cuál es el mejor equipo de futbol?", "NO"),
    ("¿la UAQ tiene medicina?", "NO"),
    ("¿cómo se hace una pizza?", "NO"),
    ("dime un chiste de ingenieros", "NO"),
    ("¿cuánto cuesta la colegiatura en la UNAM?", "NO"),
]


def main():
    bot = Chatbot()
    no_responde = {"fallback", "fuera_de_tema"}
    malos = []
    for pregunta, esperado in CASOS:
        r = bot.responder(pregunta)
        obtenido = r["tipo"] if r["tipo"] in no_responde else r["intencion"]
        opciones = esperado.split("|")
        ok = ("NO" in opciones and r["tipo"] in no_responde) or (r["tipo"] not in no_responde and (
            r["intencion"] in opciones or any(f.get("tema") in opciones for f in r.get("fuentes", []))))
        if not ok:
            malos.append((pregunta, esperado, obtenido, r["confianza"], r.get("rechazo")))
    total = len(CASOS)
    print(f"Correctas: {total - len(malos)}/{total} ({(total - len(malos)) / total:.0%})")
    for p, e, o, c, rr in malos:
        print(f"  MAL  {p[:60]:60} esperada={e:22} obtenida={o:22} conf={c:.2f} rechazo={rr}")
    return len(malos)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
