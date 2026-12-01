# Informe de auditoría: Asistente Virtual UPQ

Fecha: 1 de diciembre de 2026. Todas las cifras salen de los archivos de este repositorio; los scripts que las generan se indican en cada sección.

## 1. Errores encontrados

### Corpus (`auditoria_corpus.py` → `reportes/auditoria_corpus_antes.csv`)

| Hallazgo | Antes de corregir |
|---|---|
| Pares de preguntas muy parecidas (similitud ≥ 0.75) en intenciones distintas | 24 |
| Preguntas cuya vecina más parecida es de otra intención (≥ 0.55) | 162 |
| Preguntas demasiado generales (pocas palabras informativas) | 35 |
| Duplicados exactos, intenciones con menos de 20 preguntas, respuestas compartidas | 0 |

Problemas concretos:

1. **Transporte escolar no existía como intención.** La única pregunta (“¿La universidad ofrece apoyo para transporte?”) estaba en `solicitud_becas`, así que el chatbot respondía sobre becas.
2. **Grupos, horarios y carga académica estaban repartidos en 4 intenciones** (`reinscripciones`, `proceso_inscripcion`, `servicios_escolares`, `calendario_escolar`). Por eso “¿Dónde puedo consultar los grupos disponibles?” recibía una aclaración con temas sin relación.
3. **La misma pregunta en dos intenciones** (teléfono, contacto, ubicación, kardex, publicación de calificaciones, contacto con servicios escolares).
4. **Etiquetas cruzadas:** “¿Qué hago si una computadora no funciona?” estaba en laboratorios y la que menciona el laboratorio estaba en soporte técnico.
5. **Una pregunta de reinscripción en inscripción de nuevo ingreso.**
6. **Respuestas con datos que no aparecen en ninguna fuente oficial consultada:** misión, visión, año de fundación y número de estudiantes; fechas y procedimiento de revisión de calificaciones; lista y reglas de laboratorios; plataforma y almacenamiento del correo; canales de soporte técnico; procedimiento de cambio de grupo y horarios por turno.

### Modelo y evaluación

7. **Fuga entre entrenamiento y prueba:** la separación aleatoria podía poner preguntas casi idénticas en los dos lados, lo que infla las métricas.
8. **Una pregunta trampa también estaba en el corpus** (“¿Qué carreras ofrece la UPQ?”), así que no era una evaluación independiente.
9. **Aclaraciones sin relación:** se ofrecía un segundo tema aunque su probabilidad fuera muy baja.
10. **Falsos “datos personales”:** la regla de estado personal se activaba sin primera persona (“¿Cómo se calcula el área de un círculo?”) o con preguntas de procedimiento (“mi promedio”, “me aceptaron”).
11. **Palabras desconocidas:** preguntas de transporte (“usar”, “mañana”, “deja”) se rechazaban aunque tuvieran una palabra que identifica claramente el tema.

### Interfaz

12. Sin el logotipo oficial, con colores aproximados (#233A8A) y sin diferencia visual clara entre los mensajes del usuario y los del asistente.

## 2. Correcciones

Cada cambio al corpus está en `reportes/cambios_corpus.csv` con su motivo (88 cambios). **Ninguna pregunta se borró** y las 500 del banco conservan su texto y su orden.

| Corrección | Detalle |
|---|---|
| Intención nueva `transporte_escolar` | 27 preguntas nuevas + 1 reetiquetada. Respuesta con las 6 rutas, horarios, solicitud, sorteo, costo (11.90 UMA, $1,396) y reglas, tomados de la convocatoria oficial SD2026. |
| Intención nueva `grupos_y_horarios` | 14 preguntas nuevas + 12 reetiquetadas desde 4 intenciones. |
| Reetiquetas | 25 en total, cada una con su motivo: 13 hacia las dos intenciones nuevas y 12 por los problemas 3 a 5. |
| Respuestas corregidas | 8 (`informacion_general`, `proceso_inscripcion`, `grupos_y_horarios`, `consulta_calificaciones`, `transporte_escolar`, `laboratorios`, `soporte_tecnico`, `correo_institucional`): se quitaron los datos no verificados y se agregó el apartado “Pendiente de validación oficial”. |
| Completar 25 preguntas | 14 preguntas nuevas en intenciones que quedaron con menos de 25 tras reetiquetar. |
| Separación por grupos | Preguntas con similitud ≥ 0.85 forman un grupo que queda completo en entrenamiento o en prueba (`StratifiedGroupKFold`): 698 grupos, 0 compartidos. |
| Pruebas independientes | `pruebas_automaticas.py` omite y avisa las preguntas de evaluación que estén en el corpus. |
| Aclaraciones | Solo se ofrece un segundo tema si su probabilidad es ≥ 0.15 y al menos el 40 % de la del primero. |
| Datos personales | La regla exige primera persona (“mi”, “me”, “tengo”, “voy”…) y que no se pregunte por un procedimiento. |
| Palabras de tema claro | Una palabra conocida que aparece casi solo en una intención (concentración ≥ 0.8) evita el rechazo por palabras desconocidas. |
| Reentrenamiento | SVM y Naive Bayes con las mismas particiones por grupos; modelos y umbrales guardados en `models/` y cargados por `app.py`. |
| Interfaz | Logotipo oficial (SVG de upq.mx, sin modificar), colores verificados #002D72 y #BA0C2F, nombre “Asistente Virtual UPQ”, bienvenida con preguntas frecuentes por sección, mensajes diferenciados, indicador de escritura, fuente y pendientes visibles, adaptada a celular. |

**Después de corregir** (`reportes/auditoria_corpus.csv`): 20 pares parecidos en intenciones distintas, 153 vecinas de otra intención y 38 preguntas generales; 0 duplicados, 0 intenciones con menos de 25 preguntas, 0 respuestas compartidas. Los 20 pares restantes se revisaron uno por uno: se parecen en la forma pero piden cosas distintas (“¿Cómo puedo pagar mi inscripción?” contra “…mi reinscripción?”, “requisitos para entrar” contra “requisitos para titularme”), por eso se conservan en su intención.

## 3. Pendiente de información oficial

Estos datos **no se afirman** en las respuestas; aparecen como “Pendiente de validación oficial” con el contacto que puede confirmarlos:

| Intención | Qué falta confirmar |
|---|---|
| `informacion_general` | Misión, visión, valores, año de fundación y número de estudiantes. |
| `consulta_calificaciones` | Fechas de publicación de calificaciones y procedimiento de revisión o aclaración. |
| `grupos_y_horarios` | Procedimiento para cambiar de grupo y horarios de cada turno. |
| `laboratorios` | Lista de laboratorios, horarios, reglas de uso, reservaciones y reporte de equipo dañado. |
| `correo_institucional` | Plataforma del correo, almacenamiento y si se conserva al egresar. |
| `soporte_tecnico` | Canal oficial para fallas de wifi, equipos, impresoras o plataformas y su horario de atención. |

## 4. Pruebas ejecutadas

Modelo (notebook, sección 6; prueba con 141 preguntas que el modelo no vio):

| Modelo | F1 macro (validación cruzada) | Accuracy | Precisión macro | Recall macro | F1 macro |
|---|---|---|---|---|---|
| **SVM calibrado (C = 10)** | **0.643 ± 0.049** | **0.730** | **0.763** | **0.736** | **0.732** |
| Naive Bayes (alpha = 0.3) | 0.575 ± 0.043 | 0.652 | 0.753 | 0.635 | 0.643 |

Pruebas automáticas (`python pruebas_automaticas.py` → `reportes/reporte_pruebas.csv`, con pregunta, intención esperada, intención detectada, respuesta recuperada, confianza, resultado y descripción del error):

| Conjunto | Resultado |
|---|---|
| Corpus (consistencia, 704 preguntas) | 704 / 704 |
| Respuestas (una por intención, ninguna compartida) | 24 / 24 |
| Auditoría (39 preguntas no entrenadas) | 38 / 39 |
| Trampa (90 preguntas no entrenadas; se omite 1 que está en el corpus) | 87 / 90 |

Las 4 fallas son fallbacks seguros (dice que no tiene la información): “becaz para alumnos”, “¿Cuándo entro?”, “¿Dónde entrego mis papeles?” y “¿Cómo consigo mis horas?”.

Interfaz (navegador, Streamlit local): “¿Dónde puedo consultar los grupos disponibles?” responde con `grupos_y_horarios`, su fuente y su pendiente; “¿A qué hora pasa el camión de la universidad?” responde con `transporte_escolar`; mensajes diferenciados y sin desplazamiento horizontal en escritorio y a 375 px.

## 5. Riesgos conocidos

- **`contacto_universidad` obtuvo F1 = 0.00 en la prueba:** sus 6 preguntas de prueba se clasificaron como información general u oferta educativa (vocabulario genérico: “la universidad”, “la UPQ”). En el sistema completo estas preguntas suelen llegar a la confirmación (“¿Tu pregunta es sobre contacto?”), no a una respuesta equivocada. Mejorarlo requiere más preguntas de contacto con vocabulario propio (teléfono, redes, horario de atención).
- **`correo_institucional ↔ soporte_tecnico`** se confunden en 23 % de sus preguntas (“olvidé mi contraseña” es de las dos). Una decisión pendiente del equipo es si la recuperación de contraseña debe ser de una sola intención.
- Las preguntas trampa guiaron qué vocabulario agregar, aunque ninguna se entrenó; por eso su 97 % es optimista. Las medidas más independientes son la prueba por grupos del notebook y `data/pruebas_auditoria.csv`.
