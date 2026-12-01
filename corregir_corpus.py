"""
Correcciones del corpus resultado de la auditoría (auditoria_corpus.py).

NO borra preguntas. Hace tres tipos de cambio y registra cada uno en reportes/cambios_corpus.csv:
  1. Reetiquetar: preguntas que pedían lo mismo que otra intención o estaban en la intención equivocada.
  2. Corregir respuestas: quitar datos no verificados y marcar lo que está pendiente de validación oficial.
  3. Agregar: intenciones nuevas (transporte_escolar, grupos_y_horarios) y variantes en intenciones que
     quedaron con menos de 25 preguntas.

Es idempotente: se puede ejecutar varias veces sin duplicar cambios.

Ejecutar:
    python corregir_corpus.py
"""
import csv
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent
CORPUS = RAIZ / "data" / "corpus_upq.csv"
FUENTES = RAIZ / "data" / "fuentes.csv"
TEL = "442 101 9000"
SE = f"Servicios Estudiantiles ({TEL} ext. 352, 353 o 354; servicios.estudiantiles@upq.edu.mx)"

# 1. Reetiquetas: (pregunta, intención nueva, motivo)
REETIQUETAS = [
    ("¿Cuál es el teléfono de la universidad?", "contacto_universidad", "pide lo mismo que «¿Cuál es el teléfono de la UPQ?» (contacto)"),
    ("¿Cómo puedo contactar a la UPQ?", "contacto_universidad", "pide lo mismo que «¿Cómo puedo contactar a la universidad?» (contacto)"),
    ("¿Cuáles son las redes sociales de la universidad?", "contacto_universidad", "las redes oficiales están en la respuesta de contacto"),
    ("¿Dónde se encuentra ubicada la UPQ?", "ubicacion_instalaciones", "pide lo mismo que «¿Dónde está ubicada la universidad?» (ubicación)"),
    ("¿Cuál es la dirección de la universidad?", "ubicacion_instalaciones", "la dirección postal es información de ubicación"),
    ("¿Dónde puedo consultar la ubicación de la universidad?", "ubicacion_instalaciones", "estaba en contacto; pide ubicación"),
    ("¿Cuándo comienza el proceso de reinscripción?", "reinscripciones", "estaba en inscripción de nuevo ingreso, pero pregunta por la REinscripción"),
    ("¿Cuándo se publican las calificaciones?", "consulta_calificaciones", "casi idéntica a «¿Cuándo publican las calificaciones finales?» (calificaciones)"),
    ("¿Qué hago si una computadora no funciona?", "soporte_tecnico", "etiquetas cruzadas: la pregunta general es de soporte técnico"),
    ("¿Qué hago si una computadora del laboratorio no funciona?", "laboratorios", "etiquetas cruzadas: la que menciona el laboratorio es de laboratorios"),
    ("¿Cómo puedo comunicarme con servicios escolares?", "servicios_escolares", "pide lo mismo que «¿Cómo puedo contactar a servicios escolares?» (servicios escolares)"),
    ("¿Cómo puedo obtener mi kardex?", "servicios_escolares", "pide lo mismo que «¿Cómo puedo solicitar mi kardex?» (servicios escolares)"),
    ("¿La universidad ofrece apoyo para transporte?", "transporte_escolar", "estaba en becas, pero pregunta por el transporte"),
    # Grupos, horarios y carga académica estaban repartidos en 4 intenciones -> ninguna tenía confianza suficiente
    ("¿Cómo puedo consultar mi carga académica?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Dónde puedo consultar los grupos disponibles?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Cómo puedo seleccionar mis materias?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Puedo cambiar de grupo después de reinscribirme?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Cómo puedo solicitar una modificación de mi horario?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Dónde puedo consultar mi horario?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Puedo cambiar mi grupo al inscribirme?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Cómo puedo obtener mi carga académica?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Puedo cambiarme de grupo?", "grupos_y_horarios", "grupos/horarios/carga estaban repartidos en 4 intenciones"),
    ("¿Cuál es el horario de clases?", "grupos_y_horarios", "el horario de clases depende del grupo (no es una fecha del calendario)"),
    ("¿A qué hora comienza el turno matutino?", "grupos_y_horarios", "el horario de clases depende del grupo (no es una fecha del calendario)"),
    ("¿A qué hora termina el turno vespertino?", "grupos_y_horarios", "el horario de clases depende del grupo (no es una fecha del calendario)"),
]

PENDIENTE = "Pendiente de validación oficial:"

# 2. Respuestas: corregidas (solo datos verificados) y nuevas
RESPUESTAS = {
    "informacion_general": (
        "La Universidad Politécnica de Querétaro (UPQ) es una universidad pública del Estado de Querétaro, ubicada en Carretera "
        "Estatal 420 S/N, El Marqués, Querétaro. Ofrece 5 ingenierías, 2 licenciaturas y 3 maestrías. Su rectora es Diana Yadira "
        "Pérez Mejía (directorio oficial de transparencia, 3er trimestre 2026). Sitio oficial: upq.mx. "
        f"{PENDIENTE} la misión, visión, valores, año de fundación y número de estudiantes no están en los documentos oficiales "
        f"consultados; pídelos a la universidad ({TEL})."
    ),
    "consulta_calificaciones": (
        "En el SII (Sistema Integral de Información) solicitas tu boleta de calificaciones, kárdex o historial académico ($129 cada "
        "uno): Pagos > Documento > Solicitar documento; ya pagado, se libera en 24 a 72 horas hábiles y tienes 30 días para "
        "descargarlo. NC significa «no competente» (materia no acreditada). Si olvidaste tu contraseña del SII, escribe a "
        "servicios.estudiantiles@upq.edu.mx con tu nombre completo y matrícula. "
        f"{PENDIENTE} las fechas de publicación de calificaciones y el procedimiento de revisión o aclaración no están publicados; "
        "consúltalos con tu director(a) de programa educativo."
    ),
    "proceso_inscripcion": (
        "Inscripción de nuevo ingreso: si fuiste aceptado, en las fechas de la convocatoria entregas de forma electrónica el "
        "comprobante de pago de inscripción ($5,279), tu CURP y tu certificado de bachillerato (por equivalencia, certificado "
        "parcial). La reinscripción es otro trámite: el de los alumnos que ya estudian en la UPQ cada cuatrimestre. "
        f"Dudas: {SE} o captacion@upq.edu.mx."
    ),
    "laboratorios": (
        "La UPQ cuenta con laboratorios para sus programas educativos. Los adeudos con laboratorios impiden reinscribirte. "
        f"{PENDIENTE} la lista de laboratorios, sus horarios, reglas de uso, reservaciones y el procedimiento para reportar equipo "
        f"dañado no están publicados; consúltalos con tu director(a) de programa educativo o al {TEL}."
    ),
    "correo_institucional": (
        "Para recuperar o cambiar la contraseña de tu correo institucional, o si no puedes entrar a tu cuenta, escribe a "
        "info.tic@upq.edu.mx con tu nombre completo y matrícula (dato publicado en Preguntas frecuentes de la UPQ). La contraseña "
        "del SII es distinta: esa se pide a servicios.estudiantiles@upq.edu.mx. "
        f"{PENDIENTE} la plataforma del correo, su almacenamiento y si se conserva al egresar no están publicados."
    ),
    "soporte_tecnico": (
        "El contacto publicado para problemas de acceso a tu cuenta institucional es info.tic@upq.edu.mx (escribe con tu nombre "
        "completo y matrícula). Si el problema es con tu contraseña del SII, escribe a servicios.estudiantiles@upq.edu.mx. "
        f"{PENDIENTE} el canal oficial para otras fallas (wifi, equipos, impresoras o plataformas) y sus horarios de atención no "
        f"están publicados; consulta al {TEL}."
    ),
    "transporte_escolar": (
        "El transporte escolar de la UPQ tiene 6 rutas: 1 Avenida de la Luz, 2 Pedro Escobedo, 3 Paseo Constituyentes, "
        "4 Prolongación Bernardo Quintana, 5 Pie de la Cuesta y 6 Boulevard de las Américas. Turno matutino: los camiones salen "
        "entre 5:40 y 5:55 y llegan a la UPQ entre 6:30 y 6:35; turno vespertino: salen entre 12:30 y 12:55 y llegan entre 13:30 "
        "y 13:35. Se solicita en el SII en las fechas de la convocatoria de cada cuatrimestre (septiembre–diciembre 2026: del 31 de "
        "agosto al 4 de septiembre); debes estar inscrito, los lugares se asignan por sorteo y hay lista de espera. Si sales "
        "seleccionado, la referencia de pago aparece en el SII; el costo es de 11.90 UMA por el servicio redondo ($1,396 según el "
        "portal de transparencia) y debes pagar y enviar el comprobante en la fecha límite. Cada camión lleva 45 personas, no hay "
        "cambios de ruta ni reembolsos, y para subir necesitas tu comprobante de pago impreso y después tu credencial de transporte. "
        "Las paradas y horarios exactos de cada ruta están en el documento oficial «Rutas de transporte institucional»; las rutas "
        "pueden ajustarse por obras viales."
    ),
    "grupos_y_horarios": (
        "Tus materias, grupo y horario (tu carga académica) se consultan y se dan de alta en el SII (Sistema Integral de "
        "Información) después de tu reinscripción. Para septiembre–diciembre 2026 el alta y baja de materias fue del 21 de agosto "
        "al 11 de septiembre. Alumno regular: entra al SII y selecciona las materias a dar de alta o baja. Alumno irregular o de "
        "equivalencia: define las materias con tu tutor(a) o director(a) de programa educativo y solicítalas en el SII. Si ya "
        "pagaste y no ves tu carga, revisa en el SII (pestaña «seguimiento cuatrimestral») que tu estatus sea «Activo». "
        f"{PENDIENTE} el procedimiento para cambiar de grupo y los horarios de cada turno no están publicados; consúltalos con tu "
        "director(a) de programa educativo."
    ),
}

NUEVAS_FUENTES = {
    "transporte_escolar": ("el transporte escolar", "Convocatoria de transporte SD2026 y rutas oficiales",
                           "https://www.upq.mx/storage/pdfs/1779988769_UPQ_RUTAS%20DE%20TRANSPORTE_2026_v2.pdf"),
    "grupos_y_horarios": ("grupos, horarios y carga académica", "Convocatoria de reinscripción SD2026",
                          "https://www.upq.mx/storage/pdfs/1786375800_Convocatoria%20Reinscripcio%CC%81n_%20SD2026.pdf"),
}

# 3. Preguntas nuevas
NUEVAS = {
    "transporte_escolar": [
        "¿Qué rutas de transporte tiene la UPQ?", "¿La universidad tiene transporte escolar?", "¿Cómo solicito el transporte de la universidad?",
        "¿Cuánto cuesta el transporte escolar?", "¿A qué hora pasa el camión de la UPQ?", "¿Dónde pasa el transporte de la universidad?",
        "¿Qué paradas tiene la ruta 1?", "¿El camión pasa por Pedro Escobedo?", "¿Hay transporte en el turno vespertino?",
        "¿Cuándo se solicita el transporte?", "¿Cómo se asignan los lugares del transporte?", "¿Qué pasa si no salgo en el sorteo del transporte?",
        "¿Dónde pago el transporte?", "¿Qué necesito para subir al camión?", "¿Puedo cambiar de ruta de transporte?",
        "¿Me reembolsan el transporte si ya no lo uso?", "¿Cuántas personas caben en el camión de la UPQ?", "horario del camión de la universidad",
        "rutas del transporte institucional", "¿Hay camión que pase por Bernardo Quintana?", "¿A qué hora llega el camión a la UPQ?",
        "¿Hay ruta por Boulevard de las Américas?", "transporte escolar UPQ", "¿Cómo me inscribo al transporte?",
        "¿Dónde veo las paradas del transporte?", "¿El transporte tiene lista de espera?", "¿Qué es la credencial de transporte?",
    ],
    "grupos_y_horarios": [
        "¿Dónde veo mi horario de clases?", "¿Cómo doy de alta mis materias?", "¿Cuándo es el alta y baja de materias?",
        "¿Dónde consulto los grupos del cuatrimestre?", "¿Cómo elijo mi grupo?", "¿Qué hago si no veo mi carga académica?",
        "¿Cómo armo mi horario si soy irregular?", "¿Cómo doy de baja una materia?", "¿Dónde aparece mi carga académica?",
        "¿Qué grupos hay disponibles este cuatrimestre?", "¿En qué turno puedo estudiar?", "horario de mis clases",
        "¿Cómo cambio mi horario?", "¿Quién me ayuda a definir mi carga si soy irregular?",
    ],
    "informacion_general": [
        "¿Qué es la UPQ?", "información general de la Politécnica de Querétaro", "¿Quién dirige la UPQ?",
        "¿La Politécnica de Querétaro es una universidad pública?", "cuéntame sobre la Universidad Politécnica de Querétaro",
    ],
    "reinscripciones": [
        "¿Cuándo me reinscribo?", "requisitos de reinscripción", "¿Cuánto tiempo tengo para reinscribirme?",
        "¿Qué pasa si debo materias y quiero reinscribirme?",
    ],
    "calendario_escolar": [
        "¿Cuándo empieza el cuatrimestre de enero?", "fechas del calendario escolar", "¿Cuándo salimos de vacaciones de invierno?",
        "¿Cuándo termina el cuatrimestre de septiembre?",
    ],
    "solicitud_becas": ["¿Cuándo inicia la solicitud de becas?"],
}


def main():
    corpus = pd.read_csv(CORPUS)
    cambios = []
    evaluacion = set(pd.read_csv(RAIZ / "data" / "preguntas_trampa.csv")["pregunta"]) | \
        set(pd.read_csv(RAIZ / "data" / "preguntas_fuera_de_tema.csv")["pregunta"])
    pruebas = RAIZ / "data" / "pruebas_auditoria.csv"
    if pruebas.exists():
        evaluacion |= set(pd.read_csv(pruebas)["pregunta"])

    for pregunta, nueva, motivo in REETIQUETAS:
        filas = corpus.index[corpus["pregunta"] == pregunta]
        assert len(filas) == 1, f"no encontré exactamente una vez: {pregunta}"
        anterior = corpus.at[filas[0], "intencion"]
        if anterior != nueva:
            corpus.at[filas[0], "intencion"] = nueva
            cambios.append({"cambio": "reetiqueta", "pregunta": pregunta, "antes": anterior, "despues": nueva, "motivo": motivo})

    existentes = set(corpus["pregunta"])
    nuevas_filas = []
    for intencion, preguntas in NUEVAS.items():
        for p in preguntas:
            assert p not in evaluacion, f"'{p}' es una pregunta de evaluación: no se entrena con ella"
            if p not in existentes:
                nuevas_filas.append({"pregunta": p, "intencion": intencion, "respuesta": ""})
                existentes.add(p)
                cambios.append({"cambio": "pregunta_nueva", "pregunta": p, "antes": "", "despues": intencion,
                                "motivo": "intención nueva" if intencion in NUEVAS_FUENTES else "completar 25 preguntas"})
    corpus = pd.concat([corpus, pd.DataFrame(nuevas_filas)], ignore_index=True)

    # Una sola respuesta por intención: la corregida/nueva si existe, si no la que ya tenía
    # La respuesta vigente de cada intención es la que tiene la MAYORÍA de sus filas: las filas reetiquetadas todavía
    # traen la respuesta de su intención anterior, así que no se puede tomar simplemente la primera fila.
    actuales = (corpus[corpus["respuesta"] != ""].groupby("intencion")["respuesta"]
                .agg(lambda r: r.value_counts().idxmax()).to_dict())
    for intencion in corpus["intencion"].unique():
        nueva = RESPUESTAS.get(intencion, actuales.get(intencion))
        if actuales.get(intencion) and nueva != actuales[intencion]:
            cambios.append({"cambio": "respuesta_corregida", "pregunta": "", "antes": intencion, "despues": intencion,
                            "motivo": "se quitaron datos no verificados y se marcó lo pendiente de validación oficial"})
        corpus.loc[corpus["intencion"] == intencion, "respuesta"] = nueva
    corpus.to_csv(CORPUS, index=False, encoding="utf-8")

    fuentes = pd.read_csv(FUENTES).fillna("")
    for intencion, (tema, titulo, url) in NUEVAS_FUENTES.items():
        if intencion not in set(fuentes["intencion"]):
            fuentes = pd.concat([fuentes, pd.DataFrame([{"intencion": intencion, "tema": tema, "fuente_titulo": titulo,
                                                          "fuente_url": url}])], ignore_index=True)
    fuentes.to_csv(FUENTES, index=False, encoding="utf-8")

    (RAIZ / "reportes").mkdir(exist_ok=True)
    registro = RAIZ / "reportes" / "cambios_corpus.csv"
    previos = pd.read_csv(registro) if registro.exists() else pd.DataFrame()
    pd.concat([previos, pd.DataFrame(cambios)], ignore_index=True).to_csv(registro, index=False, encoding="utf-8")
    print(f"Cambios aplicados: {len(cambios)} · corpus: {len(corpus)} preguntas, {corpus['intencion'].nunique()} intenciones")
    print(corpus["intencion"].value_counts().to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
