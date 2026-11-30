# Guía de defensa: Asistente UPQ

Material para preparar la revisión presencial (3 y 4 de diciembre). La defensa vale **10 %**, pero también es donde el profesor confirma que entienden el 35 % del modelo y el 20 % de la evaluación. **Los tres integrantes deben poder responder cualquier pregunta**, no solo la de su parte.

---

## 1. Guion de la presentación (6-8 minutos)

| Tiempo | Quién | Qué decir y mostrar |
|---|---|---|
| 0:00 – 1:00 | Integrante A | **Problema y objetivo.** Los alumnos preguntan lo mismo una y otra vez (costos, transporte, titulación) y la información está dispersa en PDFs de upq.mx. Hicimos un chatbot que clasifica la pregunta con aprendizaje supervisado y responde con información oficial, todo local. |
| 1:00 – 2:30 | Integrante A | **Datos.** Corpus de 18 intenciones × 25 variantes = 450 frases, con respuesta oficial por intención. Base de conocimiento de 60 fragmentos de 23 documentos oficiales. Mostrar `data/corpus_upq.csv` y la gráfica de variantes por intención (sección 1 del notebook). |
| 2:30 – 4:30 | Integrante B | **Modelo.** Limpieza → split 80/20 estratificado → TF-IDF de caracteres → 4 algoritmos con GridSearchCV. Mostrar la tabla de resultados y la gráfica de hiperparámetros (sección 5). |
| 4:30 – 6:00 | Integrante C | **Evaluación y elección.** Matrices de confusión, análisis de errores, por qué SVM (sección 6 y 7). Umbral de confianza (sección 7.1). |
| 6:00 – 8:00 | Integrante C | **Demo en vivo** (ver guion abajo). |

### Guion de la demo (en `python app.py`)

Activar antes **Ajustes → Mostrar detalles técnicos**, para que se vea la intención y la confianza.

1. **Respuesta oficial:** “¿Cuánto cuesta la reinscripción?” → `costos`, confianza alta, con liga a la convocatoria.
2. **Dato específico:** “¿A qué hora pasa el camión de Pedro Escobedo?” → intención `transporte` + el horario exacto de la ruta 2 citado del PDF.
3. **Búsqueda en documentos:** “¿Tienen maestrías?” → no hay intención de posgrado; el KNN encuentra el fragmento de posgrados.
4. **Fallback:** “Recomiéndame una película” → “Sin coincidencias”.
5. **Memoria de conversación:** “¿Qué necesito para titularme?” → “dame más detalles” (costo del trámite) → “¿y las fotos?” (documentos y fotografías). Luego, en una conversación nueva: “¿A qué hora pasa el camión?” → “¿y cuánto cuesta?” → 11.90 UMA del transporte, no de la reinscripción.
6. **Umbral:** subir el umbral a 0.90 y repetir una pregunta para mostrar que el sistema prefiere no responder antes que equivocarse.

> Tener el servidor ya encendido antes de presentar: Gradio tarda unos 15 segundos en arrancar.

---

## 2. Números que hay que saber de memoria

| Dato | Valor |
|---|---|
| Intenciones / frases | 18 / 450 (25 por intención) |
| Split | 80 % train (360) / 20 % test (90), estratificado, `random_state=42` |
| TF-IDF | Fragmentos de caracteres de 2 a 5 letras (`char_wb`), `sublinear_tf=True` |
| Palabras vs caracteres | F1 en validación cruzada: 0.72 con palabras vs 0.81 con caracteres |
| Vocabulario TF-IDF | 4,487 términos (fragmentos) |
| SVM lineal (elegido) | F1 CV **0.828 ± 0.040** · F1 test 0.765 · C = 10 |
| Regresión logística | F1 CV 0.814 ± 0.026 · F1 test **0.777** · C = 3 |
| Naive Bayes | F1 CV 0.760 · F1 test 0.730 · alpha = 0.3 |
| KNN | F1 CV 0.721 · F1 test 0.709 · k = 5, ponderado por distancia |
| Umbral de confianza | 0.35 |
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
Si la probabilidad de la intención predicha es menor a 0.35, no se da la respuesta de esa intención. El umbral se eligió en el notebook comparando la confianza de aciertos, errores y preguntas fuera de tema.

### Búsqueda en documentos con KNN
Cada fragmento de la base de conocimiento es una **clase con un ejemplo**. Un `KNeighborsClassifier` con distancia coseno encuentra el fragmento más cercano a la pregunta (eso es la “predicción”) y sus 2 siguientes vecinos se muestran como relacionados. **Distancia coseno = 1 − similitud coseno**; como los vectores TF-IDF están normalizados, la similitud coseno es el producto punto.

---

## 4. Preguntas probables del profesor

**¿Por qué eligieron SVM si la Regresión logística tuvo mejor F1 en test (0.777 vs 0.765)?**
Fijamos el criterio antes de ver el test: el F1 en validación cruzada, donde gana el SVM (0.828 vs 0.814). La validación cruzada es más confiable: usa las 360 frases de entrenamiento en 5 particiones, mientras que el test tiene solo 5 frases por intención y un solo error mueve el F1 ~0.01 (la diferencia en test es de 1 error: 21 vs 20). Siendo honestos, los dos son prácticamente equivalentes y la Regresión logística sería igual de válida (incluso sus errores tienen menos confianza); cambiar de modelo es una sola línea del notebook (`NOMBRE_ELEGIDO`). Preferimos respetar el criterio para no “elegir mirando el test”.

**¿Por qué Naive Bayes y KNN salieron peor?**
Naive Bayes supone que los términos son independientes; con fragmentos de caracteres eso es muy falso (`titu`, `titul` y `itul` siempre aparecen juntos), así que cuenta varias veces la misma evidencia. KNN depende de las frases más parecidas; con frases cortas y palabras genéricas como “la upq”, los vecinos lo arrastran a la intención equivocada.

**¿Cómo saben que no hay sobreajuste?**
La validación cruzada da 0.828 ± 0.040 y el test 0.765. El test es algo más bajo, pero con solo 5 frases por intención es una medición ruidosa (cada error vale ~0.01), y la diferencia se explica por frases difíciles concretas (“¿Cuánto cuesta el título?”, saludos muy cortos), no por un modelo que memorizó el entrenamiento. Si hubiera sobreajuste fuerte, el test se desplomaría frente a la validación cruzada.

**¿Qué pasa si alguien pregunta algo que no está en el corpus?**
Primero el clasificador da una confianza baja; luego el KNN busca en los documentos oficiales; si la similitud también es baja, el asistente responde “Sin coincidencias” y sugiere temas o upq.mx. Es la lógica de fallback.

**¿Por qué el umbral es 0.35 y no 0.50?**
Con 18 intenciones, una probabilidad de 0.35 ya es más de 6 veces el azar (1/18 ≈ 0.06). En el notebook se probaron umbrales de 0.05 a 0.95 y 0.35 fue el que mejor separó aciertos de errores y preguntas fuera de tema: deja pasar el 94 % de los aciertos de test.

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
