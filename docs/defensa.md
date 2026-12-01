# Guía de defensa: Asistente UPQ

Material para preparar la revisión presencial (3 y 4 de diciembre). La defensa vale **10 %**, pero también es donde el profesor confirma que entienden el 35 % del modelo y el 20 % de la evaluación. **Los tres integrantes deben poder responder cualquier pregunta**, no solo la de su parte.

---

## 1. Guion de la presentación (6-8 minutos)

| Tiempo | Quién | Qué decir y mostrar |
|---|---|---|
| 0:00 – 1:00 | Integrante A | **Problema y objetivo.** Los alumnos preguntan lo mismo una y otra vez (costos, transporte, titulación) y la información está dispersa en PDFs de upq.mx. Hicimos un chatbot que clasifica la pregunta con aprendizaje supervisado y responde con información oficial, todo local. |
| 1:00 – 2:30 | Integrante A | **Datos.** Corpus de 29 intenciones × 30 variantes = 870 frases (incluye reinscripción, recursamiento, ETC, qué hacer si repruebas, bajas, credencial, pagos, contraseñas, posgrado…), con respuesta oficial por intención y costos del portal de transparencia, más 224 preguntas fuera de tema para la clase de rechazo. Base de conocimiento de 66 fragmentos de documentos oficiales. Mostrar `data/corpus_upq.csv` y la gráfica de variantes por intención (sección 1 del notebook). |
| 2:30 – 4:30 | Integrante B | **Modelo.** Limpieza → split 80/20 estratificado → TF-IDF de caracteres → 4 algoritmos con GridSearchCV. Mostrar la tabla de resultados y la gráfica de hiperparámetros (sección 5). |
| 4:30 – 6:00 | Integrante C | **Evaluación y elección.** Matrices de confusión, análisis de errores, por qué Regresión logística (sección 6 y 7). Umbral de confianza y zonas de rechazo (secciones 7.1 y 7.2). Auditoría de preguntas fuera de tema (sección 10). |
| 6:00 – 8:00 | Integrante C | **Demo en vivo** (ver guion abajo). |

### Guion de la demo (en `python app.py`)

Activar antes **Ajustes → Mostrar detalles técnicos**, para que se vea la intención y la confianza.

1. **Respuesta oficial:** “¿Cuánto cuesta la reinscripción?” → `costos`, confianza alta, con liga a la convocatoria.
2. **Dato específico:** “¿A qué hora pasa el camión de Pedro Escobedo?” → intención `transporte` + el horario exacto de la ruta 2 citado del PDF.
3. **Búsqueda en documentos:** “¿Tienen maestrías?” → no hay intención de posgrado; el KNN encuentra el fragmento de posgrados.
4. **Fallback:** “Recomiéndame una película” → “Sin coincidencias”.
5. **Memoria de conversación:** “¿Qué necesito para titularme?” → “dame más detalles” (costo del trámite) → “¿y las fotos?” (documentos y fotografías). Luego, en una conversación nueva: “¿A qué hora pasa el camión?” → “¿y cuánto cuesta?” → 11.90 UMA del transporte, no de la reinscripción.
6. **Preguntas fuera de tema:** “¿Qué hora es?”, “becas de la UNAM”, “¿Hay cafetería en la UPQ?” y, después de hablar del camión, “¿y el clima?” → todas responden **“no tengo esa información”**. Luego “dame más detalles de las becas” → responde becas (no el tema anterior).
7. **Umbral:** subir el umbral a 0.90 y repetir una pregunta para mostrar que el sistema prefiere no responder antes que equivocarse.

> Tener el servidor ya encendido antes de presentar: Gradio tarda unos 15 segundos en arrancar.

---

## 2. Números que hay que saber de memoria

| Dato | Valor |
|---|---|
| Intenciones / frases | 29 / 870 (30 por intención) + 224 de `fuera_de_tema` = 1,094 |
| Split | 80 % train (874) / 20 % test (219), estratificado, `random_state=42` |
| TF-IDF | Fragmentos de caracteres de 2 a 5 letras (`char_wb`), `sublinear_tf=True` |
| Palabras vs caracteres | F1 en validación cruzada: 0.72 con palabras vs 0.79 con caracteres |
| Vocabulario TF-IDF | 8,083 términos (fragmentos) |
| PLN en preguntas reales | 64/74 (86 %) sin PLN → **70/74 (95 %)** con PLN |
| Regresión logística (elegida) | F1 CV **0.811 ± 0.009** · F1 test 0.817 · C = 100 |
| SVM lineal | F1 CV 0.806 ± 0.017 · F1 test **0.827** · C = 10 |
| Naive Bayes | F1 CV 0.730 · F1 test 0.701 · alpha = 0.03 |
| KNN | F1 CV 0.692 · F1 test 0.694 · k = 9, ponderado por distancia |
| Umbral de confianza | 0.35 |
| Zonas de rechazo (prob. de `fuera_de_tema`) | dudosa ≥ 0.20 · alta ≥ 0.75 |
| Auditoría (sección 10) | 21/21 ajenas, 5/5 conversaciones tramposas, 4/4 UPQ sin información, 16/16 válidas respondidas, 20/20 preguntas de alumno a la intención correcta |
| Buscador (KNN coseno) | 66 fragmentos · top-1 92 %, top-3 100 % · umbral de similitud 0.18 |
| Costos oficiales | reinscripción $5,279 · admisión $1,869 · constancia $97 · kárdex $129 · certificado parcial $833 · credencial $208 · transporte $1,396 |

---

## 3. Conceptos explicados sencillo

### Aprendizaje supervisado
Le damos al modelo ejemplos **con la respuesta correcta** (frase → intención) y aprende a predecir la intención de frases nuevas. “Supervisado” porque las etiquetas las pusimos nosotros.

### Limpieza del texto
Minúsculas, sin acentos, sin puntuación y espacios normalizados: “¿Cuánto CUESTA?” → “cuanto cuesta”. Así “Cuánto” y “cuanto” cuentan como lo mismo. La misma función (`limpiar_texto` en `chatbot.py`) se usa al entrenar y al responder; si fueran distintas, el modelo vería en la app textos que nunca vio al entrenar.

### TF-IDF
Convierte cada frase en un vector de números. Cada término recibe un peso:
- **TF (frecuencia del término):** cuántas veces aparece en la frase.
- **IDF (frecuencia inversa en documentos):** `log((1 + N) / (1 + df)) + 1`. Castiga los términos que aparecen en muchas frases (“que”, “la”) y premia los distintivos (“beca”, “kardex”).
- Al final se normaliza el vector (norma L2) para que las frases largas no tengan ventaja.

**¿Por qué fragmentos de caracteres y no palabras?** “titulo”, “titularme” y “titulación” comparten el fragmento `titul`. Con palabras completas serían tres términos distintos sin relación. Esto también tolera errores de dedo (“titulacon”). Con solo 30 frases por intención, ayudó mucho: el F1 de validación cruzada subió de 0.72 a 0.79.

**¿Por qué el TF-IDF se ajusta solo con train?** Si se ajustara con todo el corpus, el IDF “vería” las frases de test y la evaluación sería optimista (fuga de información).

### Separación train/test estratificada
80 % para entrenar y 20 % para probar. *Estratificada* = cada intención conserva la misma proporción en los dos conjuntos (24 en train y 6 en test cada una).

### Validación cruzada (5 particiones)
Se divide train en 5 partes; se entrena con 4 y se evalúa con la 5.ª, rotando 5 veces. Da un promedio y una desviación estándar: dice si el resultado es estable o fue suerte del split.

### GridSearchCV
Prueba varios valores del hiperparámetro de cada algoritmo (por ejemplo, C = 0.1, 0.3, 1, 3, 10) con validación cruzada y se queda con el de mejor F1. El TF-IDF va dentro de un `Pipeline` para que se reajuste en cada partición. **El test no se usa para elegir nada**, solo para reportar al final.

### Los 4 algoritmos
- **SVM lineal:** busca el hiperplano que separa cada intención del resto con el **mayor margen**. `C` controla cuánto castiga los errores de entrenamiento.
- **Regresión logística:** modelo lineal que calcula la probabilidad de cada intención con softmax. `C` es el inverso de la regularización.
- **Naive Bayes multinomial:** aplica el teorema de Bayes suponiendo que los términos son independientes dada la intención. `alpha` es el suavizado de Laplace.
- **KNN:** clasifica según las k frases de entrenamiento más parecidas (distancia coseno). No aprende parámetros, memoriza ejemplos.

### Métricas
- **Precisión** de una intención: de las veces que el modelo dijo “costos”, ¿cuántas era realmente costos?
- **Recall** de una intención: de todas las frases que eran costos, ¿cuántas detectó?
- **F1:** media armónica de precisión y recall; solo es alta si las dos lo son.
- **F1 macro:** promedio del F1 de las 29 intenciones (y `fuera_de_tema`) con el mismo peso, así ninguna intención se puede descuidar.
- **Matriz de confusión:** filas = intención real, columnas = predicha. La diagonal son los aciertos; fuera de la diagonal se ve qué se confunde con qué (por ejemplo, `costos` → `ubicacion`).

### Calibración (`CalibratedClassifierCV`)
`LinearSVC` da puntajes, no probabilidades. La calibración ajusta una función sigmoide sobre esos puntajes (con validación cruzada interna de 3 particiones) para convertirlos en probabilidades entre 0 y 1. Sin eso no podríamos usar un umbral de confianza. (El modelo elegido, la Regresión logística, ya da probabilidades por sí mismo; la calibración solo se usa en el SVM.)

### Umbral de confianza y fallback
Si la confianza de la intención predicha es menor a 0.35, no se da la respuesta de esa intención (se busca en documentos o se dice que no hay información). El umbral se eligió en el notebook comparando la confianza de aciertos y errores. La confianza se **normaliza** sin contar la clase de rechazo, para que el umbral tenga la misma escala.

### Clase de rechazo y preguntas fuera de tema
Un clasificador siempre elige una de sus clases; sin protección, “¿qué hora es?” se respondería como `horarios`. Por eso hay una clase más, `fuera_de_tema`, entrenada con 224 preguntas ajenas (aprendizaje supervisado; los asistentes comerciales la llaman *out of scope*). Su probabilidad define tres zonas: **baja** (< 0.20) → flujo normal; **dudosa** (0.20–0.75) → solo se responde con evidencia (intención muy segura, documento muy parecido o seguimiento del tema anterior); **alta** (≥ 0.75) → “no tengo esa información”, salvo un documento oficial muy parecido o un seguimiento que responde un documento del tema anterior. Encima hay reglas explícitas: otras instituciones, hora o fecha actual, pedidos dañinos, frases sin ninguna palabra conocida (“jajaja”) y palabras que no aparecen en ningún dato oficial (“wifi”).

### Búsqueda en documentos con KNN
Cada fragmento de la base de conocimiento es una **clase con un ejemplo**. Un `KNeighborsClassifier` con distancia coseno encuentra el fragmento más cercano a la pregunta (eso es la “predicción”) y sus 2 siguientes vecinos se muestran como relacionados. **Distancia coseno = 1 − similitud coseno**; como los vectores TF-IDF están normalizados, la similitud coseno es el producto punto.

---

## 4. Preguntas probables del profesor

**¿Por qué eligieron Regresión logística si el SVM tuvo un F1 en test un poco mayor (0.827 vs 0.817)?**
Fijamos el criterio antes de ver el test: el F1 en validación cruzada, donde gana la Regresión logística (0.811 ± 0.009 vs 0.806 ± 0.017, además con la menor desviación). La validación cruzada es más confiable: usa las 874 frases de entrenamiento en 5 particiones, mientras que en el test cada intención tiene solo 6 frases (la diferencia es de 2 errores: 40 vs 42 de 219). Además, la Regresión logística da probabilidades directamente, que es lo que usan el umbral y las zonas de rechazo. Siendo honestos, los dos son prácticamente equivalentes; cambiar de modelo es una sola línea del notebook (`NOMBRE_ELEGIDO`). Preferimos respetar el criterio para no “elegir mirando el test”.

**¿Por qué Naive Bayes y KNN salieron peor?**
Naive Bayes supone que los términos son independientes; con fragmentos de caracteres eso es muy falso (`titu`, `titul` y `itul` siempre aparecen juntos), así que cuenta varias veces la misma evidencia. KNN depende de las frases más parecidas; con frases cortas y palabras genéricas como “la upq”, los vecinos lo arrastran a la intención equivocada.

**¿Cómo saben que no hay sobreajuste?**
La validación cruzada da 0.811 ± 0.009 y el test 0.817: resultados muy parecidos. Si hubiera sobreajuste, el test se desplomaría frente a la validación cruzada.

**¿Cuáles son los errores más comunes?**
Despedidas cortas (“cuídate”, “muy amable”) que el modelo marca como `fuera_de_tema`, y temas que de verdad se mezclan: `etc` ↔ `recursamiento` (las dos sirven para acreditar una materia reprobada), `carreras` ↔ `cambio_carrera` y `costos` ↔ `tramites_constancias` (“¿cuánto cuesta el kárdex?”). La clase `fuera_de_tema` es la más difícil porque agrupa preguntas de cualquier tema ajeno. Fue un intercambio deliberado: preferimos que el asistente diga “no tengo esa información” antes que responder algo equivocado. La auditoría de la sección 10 muestra el resultado del sistema completo: rechaza todas las preguntas ajenas probadas sin dejar de responder las válidas.

**¿Qué pasa si alguien pregunta algo que no está en el corpus?**
Primero el clasificador da una confianza baja; luego el KNN busca en los documentos oficiales; si la similitud también es baja, el asistente responde “Sin coincidencias” y sugiere temas o upq.mx. Es la lógica de fallback.

**¿Por qué el umbral de confianza es 0.35 y no 0.50?**
Con 29 intenciones, una confianza de 0.35 ya es unas 10 veces el azar (1/29 ≈ 0.03). En el notebook se probaron umbrales de 0.05 a 0.95 y 0.35 fue el que mejor separó aciertos de errores: deja pasar el 97 % de los aciertos de test y detiene el 61 % de los errores. Las preguntas ajenas no dependen de este umbral: las detiene la clase de rechazo.

**¿Cómo saben que no responde cosas que no debe?**
Con una auditoría (sección 10) de preguntas que no se usaron para entrenar: 21 ajenas (“¿Quién ganó el mundial?”, “¿Cuánto cuesta un iPhone?”, “¿qué hora es?”), 5 conversaciones tramposas (camión → “¿y el clima?”), 4 de la UPQ sin información (cafetería, wifi) y 16 válidas, más 20 preguntas de alumno redactadas de otra forma (“¿Cómo hago para volver a llevar una materia?”, “si saqué NC en física, ¿qué sigue?”). Antes de los cambios se escapaban 10 de 25 ajenas y las 6 conversaciones; ahora todas reciben “no tengo esa información”, las 16 válidas se siguen respondiendo y las 20 de alumno llegan a la intención correcta.

**¿Cómo entiende “dame más detalles” si cada pregunta se clasifica sola?**
“Dame más detalles” es una intención más del corpus (`mas_detalles`, 30 variantes), así que el clasificador la reconoce como cualquier otra. La interfaz guarda una memoria pequeña (pregunta anterior, tema y fragmentos ya mostrados) y cuando aparece esa intención el asistente busca con el KNN el siguiente fragmento del mismo tema que no había mostrado. Para seguimientos como “¿y cuánto cuesta?”, si la frase empieza con un conector y pregunta por un atributo (costo, fecha, horario…), se busca ese dato dentro del tema anterior. Está en la sección 9.4 del notebook.

**¿Cuánto cuesta recursar o presentar un ETC?**
Ese monto no está publicado: el portal de transparencia lista los costos de trámites (reinscripción $5,279, constancia $97, kárdex $129, certificado parcial $833…), pero no el de recursamiento ni el de ETC, y el Reglamento de Estudios y el catálogo de ingresos no están en línea (sus ligas dan 404). El asistente explica qué son, las fechas y pasos de la convocatoria de reinscripción, que el monto sale en la referencia que genera el SII y que no hay reembolsos. No inventa la cifra.

**¿Qué procesamiento de lenguaje natural usan?**
Antes de clasificar, la pregunta pasa por `Chatbot.comprender`: normalización (limpieza y diccionario de abreviaturas: “q”, “xq”, “cuatri”), eliminación de saludos y relleno (“hola buenas, quería saber…”), corrección ortográfica contra el vocabulario oficial con una **clave fonética del español** (b/v, c/s/z, qu/k, h muda) y **distancia de edición**, sinónimos y modismos (“el mero mero” → “el rector”) y *stemming* Snowball en español (NLTK) para reconocer palabras conocidas aunque cambie su forma. Lo medimos con 74 preguntas escritas como alumno que no están en el corpus: 86 % sin PLN → 95 % con PLN. Probamos también usar raíces como variables del modelo y no mejoró la validación cruzada (0.811 vs 0.813, dentro de la desviación), así que el PLN se aplica a la pregunta, que es donde están los errores reales.

**¿Qué responde si un alumno reprobó?**
La intención `reprobar` explica las dos opciones (recursar o ETC), que se gestionan al inicio del cuatrimestre con la Dirección de Programa Educativo, y las reglas de la convocatoria: para reinscribirse se necesita tener acreditado al menos el 50 % de la carga y no haber acumulado 3 NC en la misma materia.

**¿Por qué el asistente no dice qué profesores hay en cada carrera?**
Porque esa información no es pública. El directorio oficial de transparencia (Art. 66, fracc. VII) registra a los 37 profesores de tiempo completo dentro de la Secretaría Académica, sin su carrera, y no publica el nombre de cada director de programa educativo. El asistente da las autoridades que sí son públicas (rectora, secretario académico, directores de división, jefaturas) y la extensión de cada dirección de carrera. Preferimos eso a inventar nombres. Del directorio solo usamos nombre, cargo y área, no los montos de sueldo.

**¿Por qué antes respondía el tema anterior cuando cambiabas de pregunta?**
Porque la regla de seguimiento juntaba cualquier frase corta y dudosa con la pregunta anterior. Ahora la pregunta anterior solo se usa si la frase nueva, sola, no alcanza el umbral y, combinada, se entiende como el mismo tema; si la frase se entiende sola, se respeta el tema nuevo.

**¿La búsqueda en documentos es aprendizaje supervisado?**
Sí: es un `KNeighborsClassifier`, uno de los algoritmos de la lista de la tarea. Cada fragmento es una clase etiquetada y el modelo asigna la pregunta a la clase del vecino más cercano.

**¿Qué limitaciones tiene?**
- Las respuestas son fijas: si la UPQ publica una convocatoria nueva, hay que actualizar el CSV y reentrenar.
- Palabras genéricas (“upq”, “universidad”) confunden al modelo porque aparecen sobre todo en `ubicacion` y `contacto`.
- La evaluación del buscador es optimista porque nosotros escribimos las preguntas de prueba y las palabras clave.

**¿Qué mejorarían?**
Más variantes cortas de `saludo` y `despedida`, más frases que contrasten ETC con recursamiento y precio con trámite, conseguir el Reglamento de Estudios y que otra persona escriba preguntas de prueba nuevas.

**¿Por qué hay dos interfaces?**
`app.py` (Gradio) es la interfaz oficial que pide la tarea. `app_web.py` es un extra con diseño propio (historial, modo oscuro). Las dos usan el mismo `chatbot.py`, así que la lógica es idéntica.

**¿Usaron alguna API o servicio en la nube?**
No. Todo corre local con scikit-learn; los modelos se cargan desde los `.pkl`, el servidor escucha solo en `127.0.0.1` y la telemetría de Gradio está desactivada.

**¿Qué hace `app.py` exactamente?**
Solo lo que pide la tarea: carga el modelo (`Chatbot()` lee los `.pkl`), recibe la pregunta, aplica la lógica de respuesta con fallback y devuelve la respuesta en el chat. No entrena nada.

**¿Qué es `sublinear_tf`?**
Usa 1 + log(tf) en lugar de tf: si un término se repite 3 veces no pesa el triple. Evita que la repetición domine.

---

## 5. Antes de la revisión

- [ ] Clonar el repositorio en una computadora limpia y seguir el README desde cero (`pip install -r requirements.txt`, `python app.py`).
- [ ] Correr el notebook completo una vez más (**Kernel → Restart & Run All**) y verificar que no haya errores.
- [ ] Practicar la demo con el servidor ya encendido.
- [ ] Que cada integrante explique en voz alta TF-IDF, Regresión logística, SVM y la matriz de confusión sin leer.
