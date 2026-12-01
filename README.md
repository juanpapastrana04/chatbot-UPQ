# Asistente UPQ: chatbot con aprendizaje supervisado

Chatbot que responde preguntas frecuentes de alumnos y aspirantes de la **Universidad Politécnica de Querétaro (UPQ)** con información oficial. Clasifica la pregunta en una de **20 intenciones** con un modelo de aprendizaje supervisado (**TF-IDF + SVM**) y, según su nivel de confianza, responde, pide confirmación o reconoce que no tiene la información.

Todo se ejecuta **localmente** con bibliotecas de código abierto (scikit-learn, pandas, Streamlit). No usa APIs comerciales ni servicios en la nube.

> Tarea Especial 2/2 · Fundamentos de Inteligencia Artificial

**Integrantes:**
- _Nombre 1_ (@usuario)
- _Nombre 2_ (@usuario)
- _Nombre 3_ (@usuario)

---

## Estructura

```
upq-chatbot/
├── data/
│   ├── corpus_upq.csv              # 500 preguntas: pregunta, intencion, respuesta (20 intenciones × 25)
│   ├── fuentes.csv                 # documento oficial de cada intención y su tema
│   ├── preguntas_fuera_de_tema.csv # 40 preguntas ajenas, SOLO para probar los umbrales (no se entrenan)
│   └── preguntas_pendientes.csv    # preguntas que el chatbot no pudo contestar (se llena al usarlo)
├── notebooks/
│   └── entrenamiento.ipynb         # ciclo de vida completo del modelo
├── models/
│   ├── modelo.pkl                  # SVM calibrado (modelo elegido)
│   ├── vectorizador.pkl            # TF-IDF
│   ├── referencias.pkl             # vectores de las 500 preguntas (validación por similitud)
│   └── umbrales.json               # umbrales de confianza elegidos en el notebook
├── utilidades.py                   # limpieza de texto y decisión (compartido por notebook y app)
├── app.py                          # interfaz en Streamlit
├── pruebas_banco.py                # pruebas con el banco de preguntas (detectar confusiones)
├── .streamlit/config.toml          # colores UPQ y servidor local
└── requirements.txt
```

---

## 1. Instalación

Requisitos: **Python 3.11 o superior** y Git.

```bash
git clone <URL-del-repositorio>
cd upq-chatbot
python -m venv .venv
```

Activar el entorno virtual:

| Sistema | Comando |
|---|---|
| Windows (PowerShell) | `.\.venv\Scripts\Activate.ps1` |
| Windows (CMD) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

Instalar dependencias:

```bash
pip install -r requirements.txt
```

---

## 2. Entrenar el modelo

Los archivos de `models/` ya vienen incluidos. Para volver a entrenar:

```bash
cd notebooks
jupyter notebook entrenamiento.ipynb
```

y ejecutar **Kernel → Restart & Run All**. O, sin abrir Jupyter:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace entrenamiento.ipynb
```

El notebook:

1. Carga y valida el CSV (20 intenciones × 25 preguntas, sin vacíos, sin duplicados, una respuesta por intención).
2. Limpia el texto (minúsculas, sin acentos ni signos, abreviaturas normalizadas).
3. Separa 80 % entrenamiento / 20 % prueba, estratificado.
4. Compara TF-IDF de palabras contra fragmentos de caracteres.
5. Entrena **SVM** (modelo principal) y **Naive Bayes** (comparativo) con `GridSearchCV`.
6. Compara F1, precisión, recall y matrices de confusión, y elige el modelo.
7. Analiza errores y las confusiones entre intenciones parecidas.
8. Elige los umbrales de confianza y de similitud con validación cruzada y preguntas ajenas.
9. Entrena el modelo final con las 500 preguntas y guarda los archivos de `models/`.

---

## 3. Levantar la interfaz

```bash
streamlit run app.py
```

Abre **http://localhost:8501**. Escribe una pregunta o elige un ejemplo. En la barra lateral puedes activar **“Mostrar detalles técnicos”** (intención, confianza y similitud de cada respuesta) y ver los datos del modelo.

Para probar el chatbot con todo el banco de preguntas:

```bash
python pruebas_banco.py
```

---

## 4. Cómo funciona

```
Pregunta del alumno
   │
   ▼
Limpieza (minúsculas, acentos, signos, abreviaturas)          utilidades.limpiar_texto
   │
   ▼
TF-IDF (fragmentos de 2 a 5 letras)  →  SVM calibrado          probabilidad de cada intención
   │
   ▼
¿Pregunta sobre otra institución (UNAM, Tec, UAQ…)?   sí ──►  "No cuento con información suficiente…"
   │ no
   ▼
¿Confianza < 21 %?                                    sí ──►  "No cuento con información suficiente…"
   │ no                                                          + se guarda en preguntas_pendientes.csv
   ▼
¿Similitud con las preguntas de esa intención < 0.33? sí ──►  igual que arriba
   │ no
   ▼
¿Confianza ≥ 49 %?   sí ──► respuesta oficial + fuente
   │ no
   ▼
"¿Tu pregunta es sobre <tema>?"   Sí ──► respuesta oficial + fuente
                                  No ──► pide reformular + se guarda en preguntas_pendientes.csv
```

### Datos

- **Corpus:** `data/corpus_upq.csv`, 500 preguntas del banco del equipo, 20 intenciones × 25 preguntas. Columnas `pregunta`, `intencion` y `respuesta`. Cada intención tiene **una sola respuesta oficial**, así el chatbot no se contradice. Se eliminaron 4 preguntas que estaban repetidas en dos intenciones; cada una quedó en una sola intención y se agregó otra variante para conservar 25.
- **Intenciones:** `informacion_general`, `oferta_educativa`, `requisitos_admision`, `proceso_inscripcion`, `reinscripciones`, `calendario_escolar`, `consulta_calificaciones`, `servicios_escolares`, `solicitud_becas`, `servicio_social`, `estadias_profesionales`, `titulacion`, `ubicacion_instalaciones`, `biblioteca`, `laboratorios`, `contacto_universidad`, `correo_institucional`, `soporte_tecnico`, `actividades_universitarias` y `costos_y_pagos`.
- **Respuestas:** solo con información oficial de la UPQ (upq.mx, convocatorias en PDF y portal de transparencia, consultados en noviembre de 2026). Cada intención tiene su documento en `data/fuentes.csv` y la interfaz lo muestra como “Fuente oficial”. Cuando un dato no está publicado (por ejemplo, el horario de la biblioteca), la respuesta lo dice y da el contacto oficial. **No se inventan fechas, costos ni requisitos.**

### Umbrales de confianza

La propuesta inicial (85 % responder, 65–84 % confirmar, menos de 65 % no responder) eran valores de ejemplo. Al probarlos, con 20 intenciones la probabilidad se reparte entre muchas clases y el SVM calibrado **nunca** llegó a 85 %: el chatbot no habría respondido nada. Los umbrales se eligieron con los datos (sección 8 del notebook):

| Umbral | Valor | Regla |
|---|---|---|
| Confirmar | **0.21** | El más alto que conserva al menos el 95 % de los aciertos (validación cruzada). |
| Responder | **0.49** | El más bajo con el que al menos el 90 % de lo que se responde es correcto. |
| Similitud mínima | **0.33** | Conserva el 95 % de los aciertos y rechaza el 70 % de las preguntas ajenas. |

### Resultados

| Modelo | Hiperparámetro | F1 macro (validación cruzada) | Accuracy (prueba) | F1 macro (prueba) |
|---|---|---|---|---|
| **SVM lineal (calibrado)** | C = 0.3 | **0.643** | 0.69 | **0.687** |
| Naive Bayes multinomial | alpha = 1.0 | 0.593 | 0.60 | 0.603 |

**Modelo elegido: SVM.** Tiene mejor F1 en validación cruzada y en prueba. Con muchos términos y pocos ejemplos por intención, buscar la frontera de mayor margen generaliza mejor que la suposición de independencia de Naive Bayes. Además, sus probabilidades calibradas permiten el sistema de confianza.

**Sobre el F1 de 0.69 en prueba:** las 25 preguntas de cada intención no son paráfrasis entre sí, sino sub-preguntas distintas (“¿Cuántos libros puedo llevarme?”, “¿La biblioteca tiene computadoras?”). En la prueba aparecen sub-temas que el modelo no vio. Por eso el sistema usa umbrales y confirmación en lugar de responder a ciegas. El modelo final se entrena con las 500 preguntas.

**Pruebas con el banco completo** (`python pruebas_banco.py`, modelo final):

| | Resultado |
|---|---|
| Preguntas del banco respondidas directo | 71 % (intención correcta en el 97 % de ellas) |
| Preguntas del banco con confirmación | 28 % |
| Preguntas ajenas que no se responden | 34 de 40 (4 piden confirmación) |

**Confusiones más frecuentes:** soporte técnico ↔ correo institucional, contacto ↔ información general ↔ ubicación, laboratorios ↔ soporte técnico. Son intenciones que comparten vocabulario (“contraseña”, “teléfono”, “computadora”). Cuando el modelo duda, pide confirmación.

### Limitaciones

- TF-IDF compara palabras y fragmentos, no el significado: “¿cuánto cuesta un boleto de avión?” se parece a las preguntas de costos y puede responderse con los costos de la UPQ.
- Las respuestas son fijas: si la UPQ publica nueva información, se actualiza el CSV y se vuelve a entrenar.
- Las preguntas en `data/preguntas_pendientes.csv` sirven para agregar variantes al corpus y reentrenar.

---

## Restricciones

- Solo algoritmos de aprendizaje supervisado de scikit-learn; sin APIs comerciales (ChatGPT, Gemini), Dialogflow ni Botpress.
- El servidor de Streamlit escucha solo en `127.0.0.1` y la telemetría está desactivada (`.streamlit/config.toml`).
- Las respuestas son informativas; la información oficial está en [upq.mx](https://www.upq.mx).
