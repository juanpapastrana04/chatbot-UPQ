"""
Agrega preguntas al corpus SIN modificar ni borrar las 500 del banco original.

- Dos intenciones nuevas de control:
    datos_personales  preguntas sobre el expediente propio o pedidos de hacer trámites
                      (el chatbot no tiene acceso a datos personales).
    fuera_de_tema     preguntas ajenas a la UPQ (cultura general, compras, deportes...).
- Variantes nuevas en intenciones donde faltaba vocabulario.

Ninguna de estas preguntas está en data/preguntas_trampa.csv ni en
data/preguntas_fuera_de_tema.csv: esos archivos se usan solo para evaluar.
Es idempotente: si una pregunta ya está en el corpus, no la vuelve a agregar.

Ejecutar:
    python agregar_ejemplos.py
"""
import csv
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
CORPUS = RAIZ / "data" / "corpus_upq.csv"
FUENTES = RAIZ / "data" / "fuentes.csv"

RESPUESTA_DATOS_PERSONALES = (
    "No tengo acceso a expedientes ni a datos personales (matrícula, contraseñas, calificaciones, adeudos, grupo, "
    "horario, faltas o estatus de trámites) y no puedo realizar, modificar ni confirmar trámites. Puedes consultarlos "
    "en el SII (Sistema Integral de Información) con tu matrícula o en Servicios Estudiantiles (442 101 9000 ext. 352, "
    "353 o 354; servicios.estudiantiles@upq.edu.mx). Para recuperar contraseñas: la del SII se pide a "
    "servicios.estudiantiles@upq.edu.mx y la del correo institucional a info.tic@upq.edu.mx."
)
RESPUESTA_FUERA_DE_TEMA = (
    "No cuento con información suficiente para responder esa pregunta. Solo respondo con información oficial de la "
    "Universidad Politécnica de Querétaro. Te recomiendo comunicarte con el departamento correspondiente: 442 101 9000 o upq.mx."
)

NUEVAS = {
    "datos_personales": [
        "¿Sabes cuál es mi matrícula?", "dime mi matrícula", "¿Qué contraseña tengo en el SII?", "dame mi contraseña del correo",
        "¿Cuánto debo de colegiatura?", "¿Tengo adeudos con la universidad?", "¿Cuánto me falta por pagar este cuatrimestre?",
        "¿Qué saqué en cálculo?", "¿Cuál fue mi calificación en inglés?", "¿Aprobé física?", "¿Quién es mi tutor?",
        "¿Cómo se llama mi profesora de matemáticas?", "¿En qué salón me toca hoy?", "¿Qué clases tengo el lunes?",
        "¿A qué hora es mi primera clase?", "¿Ya me pagaron la beca?", "¿Me aprobaron la beca?", "¿Ya quedó registrado mi pago?",
        "¿Cuántas horas de servicio social llevo?", "¿Ya me liberaron las estadías?", "¿Ya salió mi título?",
        "¿Mi certificado ya está listo?", "muéstrame mi kárdex", "¿Tengo faltas en alguna materia?", "¿Voy a reprobar por faltas?",
        "¿Quedé en la lista de aceptados?", "¿Pasé el examen de admisión?", "¿Qué promedio llevo?", "inscríbeme a la materia de redes",
        "dame de baja de una materia", "cámbiame de grupo", "¿Puedes hacer mi reinscripción?", "¿Me puedes registrar al servicio social?",
        "revisa mi estatus académico", "¿Cuál es mi estatus en el SII?", "¿Qué grupo me tocó?", "¿Mi credencial ya está lista?",
        "consulta mis datos personales", "¿Cuántos créditos llevo?", "¿Puedes cambiar mi correo registrado?",
    ],
    "fuera_de_tema": [
        "¿Cuánto cuesta una laptop gamer?", "precio de unos audífonos", "¿Cuánto vale un PlayStation 5?", "¿Cuánto cuesta una hamburguesa?",
        "¿Dónde compro ropa barata?", "¿Cuánto cuesta un carro nuevo?", "¿Cuánto es 12 más 30?", "¿Cuánto es 100 entre 4?",
        "resuelve 3x más 5 igual a 20", "¿Cuál es la raíz cuadrada de 81?", "¿Cuánto es el 15 por ciento de 200?",
        "¿Quién ganó la Champions League?", "¿Cuándo juega la selección mexicana?", "¿Quién es el mejor jugador de basquetbol?",
        "resultados de la liga MX", "¿Cuántos mundiales ha ganado Brasil?", "recomiéndame un libro", "¿Qué anime me recomiendas?",
        "¿Qué canciones están de moda?", "¿Cuál es la mejor película de terror?", "¿Qué videojuego me compro?",
        "¿Cómo hago unos chilaquiles?", "receta de pastel de chocolate", "¿Cómo cocino arroz?", "¿Qué desayuno es saludable?",
        "¿Cómo aprendo a programar en Java?", "¿Qué lenguaje de programación es mejor?", "curso gratis de Excel en internet",
        "¿Cómo instalo Windows?", "¿Qué es un algoritmo?", "¿Qué significa machine learning?", "¿Qué es una red neuronal?",
        "¿Cómo funciona ChatGPT?", "¿Qué es el internet de las cosas?", "¿Qué es la gravedad?", "¿Cuántos huesos tiene el cuerpo humano?",
        "¿Quién pintó la Mona Lisa?", "¿Cuál es el país más grande del mundo?", "¿Cuándo fue la Revolución Mexicana?", "¿Qué es el ADN?",
        "¿Cuál es la montaña más alta del mundo?", "¿Quién descubrió América?", "¿Va a llover hoy en Querétaro?", "¿Qué temperatura hace?",
        "¿Cuándo es el próximo eclipse?", "¿Quién gobierna Querétaro?", "¿Cuándo son las elecciones?", "¿Qué opinas del gobierno?",
        "me duele la cabeza, ¿qué tomo?", "¿Cómo dejo de fumar?", "¿Qué hago si tengo gripa?", "¿Cómo consigo novia?",
        "¿Cómo estás?", "¿Tienes sentimientos?", "¿Eres humano?", "¿Cuál es el sentido de la vida?", "dime algo interesante",
        "¿Qué día es hoy?", "¿Cómo saco mi licencia de manejo?", "¿Cómo tramito mi pasaporte?", "¿Cómo abro una cuenta de banco?",
        "¿A qué hora cierra el Oxxo?", "¿Dónde hay un cajero cerca?", "¿Cuánto cuesta un viaje a Europa?", "¿Qué lugares visito en Querétaro?",
        "¿Cuál es el mejor restaurante de Querétaro?", "traduce hello al español", "¿Cómo se escribe excepción?", "escríbeme un poema",
        "hazme un resumen de la Segunda Guerra Mundial", "asdasd", "xd", "jsjsjs", "123456", "¿Cuál es el mejor celular para comprar?",
        "¿Qué opinas de los gatos?", "¿Cuál es tu comida favorita?", "¿Quién es el hombre más rico del mundo?", "¿Qué es una criptomoneda?",
        "¿Cómo se hace una tesis de otra universidad?",
    ],
    # Variantes nuevas en intenciones donde faltaba vocabulario
    "consulta_calificaciones": [
        "¿Dónde aparece la nota final de mis materias?", "¿Cómo reviso lo que saqué en el cuatrimestre?",
        "¿En dónde salen mis resultados finales?", "¿Dónde checo si pasé mis materias?", "quiero ver mis notas del parcial",
    ],
    "servicio_social": [
        "¿Cómo completo mis horas de servicio?", "¿Qué trámite hago al terminar el servicio social?",
        "¿Cómo cumplo las horas de servicio social?", "requisitos para concluir el servicio social",
    ],
    "proceso_inscripcion": [
        "¿Cuándo me registro como alumno de nuevo ingreso?", "fechas para registrarme si ya me aceptaron",
        "¿Cómo me registro en la universidad después de ser aceptado?", "¿En qué fechas me inscribo por primera vez?",
    ],
    "oferta_educativa": [
        "¿Qué se puede estudiar en la UPQ?", "¿Qué opciones de estudio tiene la universidad?",
        "¿Qué programas académicos hay?", "¿Cuál es la lista de carreras?",
    ],
    "servicios_escolares": [
        "¿Cómo tramito una constancia?", "necesito una constancia para mi trabajo", "¿Dónde pido una constancia con calificaciones?",
    ],
    "correo_institucional": ["olvidé mi clave del correo", "perdí la clave de mi cuenta institucional",
                             "¿Cómo recupero el acceso a mi correo institucional?"],
    "soporte_tecnico": ["no me acuerdo de mi clave de acceso", "olvidé la clave para entrar a las plataformas",
                        "¿Cómo recupero mi usuario de las plataformas?"],
    "costos_y_pagos": ["¿Cuánto se paga por estudiar en la UPQ?", "¿Qué costos tiene la universidad?", "¿Cuánto cuesta un cuatrimestre?"],
}


def main():
    with open(CORPUS, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    respuestas = {r["intencion"]: r["respuesta"] for r in filas}
    respuestas["datos_personales"] = RESPUESTA_DATOS_PERSONALES
    respuestas["fuera_de_tema"] = RESPUESTA_FUERA_DE_TEMA
    existentes = {r["pregunta"] for r in filas}
    trampa = {r["pregunta"] for r in csv.DictReader(open(RAIZ / "data" / "preguntas_trampa.csv", encoding="utf-8"))}
    evaluacion = {r["pregunta"] for r in csv.DictReader(open(RAIZ / "data" / "preguntas_fuera_de_tema.csv", encoding="utf-8"))}

    nuevas = 0
    with open(CORPUS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for intencion, preguntas in NUEVAS.items():
            for p in preguntas:
                assert p not in trampa and p not in evaluacion, f"'{p}' es de evaluación: no se debe entrenar con ella"
                if p in existentes:
                    continue
                w.writerow([p, intencion, respuestas[intencion]])
                existentes.add(p)
                nuevas += 1

    with open(FUENTES, encoding="utf-8") as f:
        fuentes = list(csv.DictReader(f))
    ya = {r["intencion"] for r in fuentes}
    with open(FUENTES, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if "datos_personales" not in ya:
            w.writerow(["datos_personales", "tus datos personales o el estatus de un trámite", "Preguntas frecuentes",
                        "https://www.upq.mx/storage/pdfs/1722639662_07%20Preguntas%20frecuentes.pdf"])
        if "fuera_de_tema" not in ya:
            w.writerow(["fuera_de_tema", "un tema ajeno a la UPQ", "", ""])
    print(f"Preguntas agregadas: {nuevas}. Total en el corpus: {len(existentes)}")


if __name__ == "__main__":
    main()
