# Guía de defensa: Asistente UPQ

Material para preparar la revisión presencial (3 y 4 de diciembre). La defensa vale **10 %**, pero también es donde el profesor confirma que entienden el 35 % del modelo y el 20 % de la evaluación. **Los tres integrantes deben poder responder cualquier pregunta**, no solo la de su parte.

---

## 1. Guion de la presentación (6-8 minutos)

| Tiempo | Quién | Qué decir y mostrar |
|---|---|---|
| 0:00 – 1:00 | Integrante A | **Problema y objetivo.** Los alumnos preguntan lo mismo una y otra vez (costos, transporte, titulación) y la información está dispersa en PDFs de upq.mx. Hicimos un chatbot que clasifica la pregunta con aprendizaje supervisado y responde con información oficial, todo local. |
| 1:00 – 2:30 | Integrante A | **Datos.** Corpus de 18 intenciones × 25 variantes = 450 frases, con respuesta oficial por intención, más 215 preguntas fuera de tema para la clase de rechazo. Base de conocimiento de 60 fragmentos de 23 documentos oficiales. Mostrar `data/corpus_upq.csv` y la gráfica de variantes por intención (sección 1 del notebook). |
| 2:30 – 4:30 | Integrante B | **Modelo.** Limpieza → split 80/20 estratificado → TF-IDF de caracteres → 4 algoritmos con GridSearchCV. Mostrar la tabla de resultados y la gráfica de hiperparámetros (sección 5). |
| 4:30 – 6:00 | Integrante C | **Evaluación y elección.** Matrices de confusión, análisis de errores, por qué SVM (sección 6 y 7). Umbral de confianza y zonas de rechazo (secciones 7.1 y 7.2). Auditoría de preguntas fuera de tema (sección 10). |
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
| Intenciones / frases | 18 / 450 (25 por intención) + 215 de `fuera_de_tema` = 665 |
| Split | 80 % train (532) / 20 % test (133), estratificado, `random_state=42` |
| TF-IDF | Fragmentos de caracteres de 2 a 5 letras (`char_wb`), `sublinear_tf=True` |
| Palabras vs caracteres | F1 en validación cruzada: 0.63 con palabras vs 0.71 con caracteres |
| Vocabulario TF-IDF | 6,858 términos (fragmentos) |
| SVM lineal (elegido) | F1 CV **0.749 ± 0.034** · F1 test 0.727 · C = 3 |
| Regresión logística | F1 CV 0.740 ± 0.027 · F1 test **0.731** · C = 100 |
| Naive Bayes | F1 CV 0.711 · F1 test 0.674 · alpha = 0.03 |
| KNN | F1 CV 0.676 · F1 test 0.670 · k = 7, ponderado por distancia |
| Umbral de confianza | 0.30 |
| Zonas de rechazo (prob. de `fuera_de_tema`) | dudosa ≥ 0.40 · alta ≥ 0.65 |
| Auditoría fuera de tema (sección 10) | 21/21 ajenas, 5/5 conversaciones tramposas, 4/4 UPQ sin información, 16/16 válidas respondidas |
| Buscador (KNN coseno) | 60 fragmentos · top-1 88 %, top-3 100 % · umbral de similitud 0.17 |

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

**¿Por qué fragmentos de caracteres y no palabras?** “titulo”, “titularme” y “titulación” comparten el fragmento `titul`. Con palabras completas serían tres términos distintos sin relación. Esto también tolera errores de dedo (“titulacon”). Con solo 25 frases por intención, ayudó mucho: el F1 de validación cruzada subió de 0.69 a 0.81.

**¿Por qué el TF-IDF se ajusta solo con train?** Si se ajustara con todo el corpus, el IDF “vería” las frases de test y la evaluación sería optimista (fuga de información).

### Separación train/test estratificada
80 % para entrenar y 20 % para probar. *Estratificada* = cada intención conserva la misma proporción en los dos conjuntos (20 en train y 5 en test cada una).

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
- **F1 macro:** promedio del F1 de las 18 intenciones con el mismo peso, así ninguna intención se puede descuidar.
- **Matriz de confusión:** filas = intención real, columnas = predicha. La diagonal son los aciertos; fuera de la diagonal se ve qué se confunde con qué (por ejemplo, `costos` → `ubicacion`).

### Calibración (`CalibratedClassifierCV`)
`LinearSVC` da puntajes, no probabilidades. La calibración ajusta una función sigmoide sobre esos puntajes (con validación cruzada interna de 3 particiones) para convertirlos en probabilidades entre 0 y 1. Sin eso no podríamos usar un umbral de confianza.

### Umbral de confianza y fallback
Si la confianza de la intención predicha es menor a 0.30, no se da la respuesta de esa intención (se busca en documentos o se dice que no hay información). El umbral se eligió en el notebook comparando la confianza de aciertos y errores. La confianza se **normaliza** sin contar la clase de rechazo, para que el umbral tenga la misma escala.

### Clase de rechazo y preguntas fuera de tema
Un clasificador siempre elige una de sus clases; sin protección, “¿qué hora es?” se respondería como `horarios`. Por eso hay una clase más, `fuera_de_tema`, entrenada con 215 preguntas ajenas (aprendizaje supervisado; los asistentes comerciales la llaman *out of scope*). Su probabilidad define tres zonas: **baja** (< 0.40) → flujo normal; **dudosa** (0.40–0.65) → solo se responde con evidencia (intención muy segura, documento muy parecido o seguimiento del tema anterior); **alta** (≥ 0.65) → “no tengo esa información”, salvo un documento oficial muy parecido. Encima hay reglas explícitas: otras instituciones, hora o fecha actual, pedidos dañinos y palabras que no aparecen en ningún dato oficial.

### Búsqueda en documentos con KNN
Cada fragmento de la base de conocimiento es una **clase con un ejemplo**. Un `KNeighborsClassifier` con distancia coseno encuentra el fragmento más cercano a la pregunta (eso es la “predicción”) y sus 2 siguientes vecinos se muestran como relacionados. **Distancia coseno = 1 − similitud coseno**; como los vectores TF-IDF están normalizados, la similitud coseno es el producto punto.

---

## 4. Preguntas probables del profesor

**¿Por qué eligieron SVM si la Regresión logística tuvo mejor F1 en test (0.731 vs 0.727)?**
Fijamos el criterio antes de ver el test: el F1 en validación cruzada, donde gana el SVM (0.749 vs 0.740). La validación cruzada es más confiable: usa las 532 frases de entrenamiento en 5 particiones, mientras que en el test cada intención tiene solo 5 frases y un error mueve el F1 ~0.01 (la diferencia en test es de 2 errores: 37 vs 35 de 133). Siendo honestos, los dos son prácticamente equivalentes y la Regresión logística sería igual de válida (incluso sus errores tienen menos confianza); cambiar de modelo es una sola línea del notebook (`NOMBRE_ELEGIDO`). Preferimos respetar el criterio para no “elegir mirando el test”.

**¿Por qué Naive Bayes y KNN salieron peor?**
Naive Bayes supone que los términos son independientes; con fragmentos de caracteres eso es muy falso (`titu`, `titul` y `itul` siempre aparecen juntos), así que cuenta varias veces la misma evidencia. KNN depende de las frases más parecidas; con frases cortas y palabras genéricas como “la upq”, los vecinos lo arrastran a la intención equivocada.

**¿Cómo saben que no hay sobreajuste?**
La validación cruzada da 0.749 ± 0.034 y el test 0.727: resultados muy parecidos. Si hubiera sobreajuste, el test se desplomaría frente a la validación cruzada.

**¿Por qué bajó el F1 respecto a la versión anterior (0.828)?**
Porque agregamos la clase `fuera_de_tema`, la más difícil: agrupa preguntas de cualquier tema ajeno. Fue un intercambio deliberado: preferimos que el asistente diga “no tengo esa información” antes que responder algo equivocado. La auditoría de la sección 10 muestra el resultado del sistema completo: rechaza todas las preguntas ajenas probadas sin dejar de responder las válidas.

**¿Qué pasa si alguien pregunta algo que no está en el corpus?**
Primero el clasificador da una confianza baja; luego el KNN busca en los documentos oficiales; si la similitud también es baja, el asistente responde “Sin coincidencias” y sugiere temas o upq.mx. Es la lógica de fallback.

**¿Por qué el umbral de confianza es 0.30 y no 0.50?**
Con 18 intenciones, una confianza de 0.30 ya es más de 5 veces el azar (1/18 ≈ 0.06). En el notebook se probaron umbrales de 0.05 a 0.95 y 0.30 fue el que mejor separó aciertos de errores: deja pasar el 96 % de los aciertos de test. Las preguntas ajenas no dependen de este umbral: las detiene la clase de rechazo.

**¿Cómo saben que no responde cosas que no debe?**
Con una auditoría (sección 10) de preguntas que no se usaron para entrenar: 21 ajenas (“¿Quién ganó el mundial?”, “¿Cuánto cuesta un iPhone?”, “¿qué hora es?”), 5 conversaciones tramposas (camión → “¿y el clima?”), 4 de la UPQ sin información (cafetería, wifi) y 16 válidas. Antes de los cambios se escapaban 10 de 25 ajenas y las 6 conversaciones; ahora todas reciben “no tengo esa información” y las 16 válidas se siguen respondiendo.

**¿Cómo entiende “dame más detalles” si cada pregunta se clasifica sola?**
“Dame más detalles” es una intención más del corpus (`mas_detalles`, 25 variantes), así que el clasificador la reconoce como cualquier otra. La interfaz guarda una memoria pequeña (pregunta anterior, tema y fragmentos ya mostrados) y cuando aparece esa intención el asistente busca con el KNN el siguiente fragmento del mismo tema que no había mostrado. Para seguimientos como “¿y cuánto cuesta?”, si la frase empieza con un conector y pregunta por un atributo (costo, fecha, horario…), se busca ese dato dentro del tema anterior. Está en la sección 9.4 del notebook.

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
Agregar variantes con “upq” en todas las intenciones, más variantes de `costos` (la intención más débil) y que otra persona escriba preguntas de prueba nuevas.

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
- [ ] Que cada integrante explique en voz alta TF-IDF, SVM y la matriz de confusión sin leer.
