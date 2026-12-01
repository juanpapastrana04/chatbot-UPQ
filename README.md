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
│   ├── corpus_upq.csv              # 649 preguntas: las 500 del banco (20 × 25) + 149 agregadas
│   ├── fuentes.csv                 # documento oficial de cada intención y su tema
│   ├── preguntas_fuera_de_tema.csv # 40 preguntas ajenas, SOLO para probar los umbrales (no se entrenan)
│   ├── preguntas_trampa.csv        # 91 preguntas trampa, SOLO para evaluar (no se entrenan)
│   ├── resultados_trampa.csv       # resultado de cada pregunta trampa (lo genera evaluar_trampa.py)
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
├── pruebas_banco.py                # pruebas con todo el corpus (detectar confusiones)
├── evaluar_trampa.py               # pruebas con preguntas trampa e indicadores de calidad
├── agregar_ejemplos.py             # agrega preguntas al corpus sin modificar las 500 del banco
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

Para probar el chatbot con todo el corpus y con las preguntas trampa:

```bash
python pruebas_banco.py
python evaluar_trampa.py
```

---

## 4. Cómo funciona

```
Pregunta del alumno
   │
   ▼
Limpieza + corrección ortográfica             "komo recupero mi kontraseña" → "como recupero mi contrasena"
   │
   ▼
Reglas de seguridad ──► manipulación ("ignora tus reglas", "inventa")  → "Solo puedo darte información oficial…"
   │                 └► otra institución (UNAM, Tec, UAQ…)            → "No cuento con información suficiente…"
   ▼
TF-IDF (fragmentos de 2 a 5 letras) → SVM calibrado → probabilidad de cada clase
   │
   ├─► clase fuera_de_tema (prob. ≥ 0.24) ............................. → "No cuento con información suficiente…"
   ├─► clase datos_personales (prob. ≥ 0.31) o "¿puedes decirme mi…?" → "No tengo acceso a expedientes…"
   ├─► afirmación en la pregunta ("¿es cierto que…?") .................. → "No puedo confirmar lo que mencionas…" + información oficial
   ├─► dos dudas ("¿…y cuánto cuesta?") de temas distintos ............. → responde las dos
   ├─► palabra desconocida + pregunta poco parecida ("iPhone") ......... → "No cuento con información suficiente…"
   ├─► pregunta ambigua (sus palabras no apuntan a un tema) ............ → "¿Te refieres a A o a B?"
   ▼
Confianza entre los 20 temas
   ├─ < 0.21 o similitud < 0.26 ........ → "No cuento con información suficiente…" + se guarda en preguntas_pendientes.csv
   ├─ 0.21 – 0.52 ...................... → "¿Tu pregunta es sobre <tema>?" (o "¿A o B?" si dos temas están parejos)
   └─ ≥ 0.52 ........................... → respuesta oficial + fuente
```

### Datos

- **Corpus:** `data/corpus_upq.csv`, columnas `pregunta`, `intencion` y `respuesta`. Cada intención tiene **una sola respuesta oficial**, así el chatbot no se contradice.
  - **Filas 1–500: el banco del equipo** (20 intenciones × 25). En el banco había 4 preguntas repetidas en dos intenciones; cada una quedó en una sola intención y se agregó otra variante para conservar 25.
  - **Filas 501–649: agregadas después de las pruebas con preguntas trampa**, sin modificar ni borrar ninguna de las 500 (`agregar_ejemplos.py`):
    - `datos_personales` (40): preguntas sobre el expediente propio o pedidos de hacer trámites (“¿qué promedio llevo?”, “cámbiame de grupo”). Respuesta: no tiene acceso y dónde consultarlo.
    - `fuera_de_tema` (80): preguntas ajenas (compras, cuentas, deportes, definiciones, cocina…).
    - 29 variantes en intenciones donde faltaba vocabulario (“cuánto saqué”, “terminar mis horas”, “clave”, “registrarme”).
  - Ninguna pregunta agregada está en los archivos de evaluación (`agregar_ejemplos.py` lo verifica).
- **Intenciones (20 temas):** `informacion_general`, `oferta_educativa`, `requisitos_admision`, `proceso_inscripcion`, `reinscripciones`, `calendario_escolar`, `consulta_calificaciones`, `servicios_escolares`, `solicitud_becas`, `servicio_social`, `estadias_profesionales`, `titulacion`, `ubicacion_instalaciones`, `biblioteca`, `laboratorios`, `contacto_universidad`, `correo_institucional`, `soporte_tecnico`, `actividades_universitarias` y `costos_y_pagos`. Más 2 de control: `datos_personales` y `fuera_de_tema`.
- **Respuestas:** solo con información oficial de la UPQ (upq.mx, convocatorias en PDF y portal de transparencia, consultados en noviembre de 2026). Cada intención tiene su documento en `data/fuentes.csv` y la interfaz lo muestra como “Fuente oficial”. Cuando un dato no está publicado (por ejemplo, el horario de la biblioteca), la respuesta lo dice y da el contacto oficial. **No se inventan fechas, costos ni requisitos.**

### Umbrales

La propuesta inicial (85 % responder, 65–84 % confirmar, menos de 65 % no responder) eran valores de ejemplo. Al probarlos, con 20 intenciones la probabilidad se reparte y el SVM calibrado **nunca** llegó a 85 %: el chatbot no habría respondido nada. Todos los umbrales se eligieron con los datos (sección 8 del notebook):

| Umbral | Valor | Regla |
|---|---|---|
| Confirmar | **0.21** | El más alto que conserva al menos el 95 % de los aciertos (validación cruzada). |
| Responder | **0.52** | El más bajo con el que al menos el 90 % de lo que se responde es correcto. |
| Similitud mínima | **0.26** | Conserva el 95 % de los aciertos de prueba. |
| `fuera_de_tema` | **0.24** | El más bajo que marca como ajena a lo sumo el 3 % de las preguntas de los temas. |
| `datos_personales` | **0.31** | Igual, para datos personales. |

La confianza de un tema se calcula solo entre los 20 temas (sin las clases de control), para que una clase de control con probabilidad débil no le quite confianza a un tema real.

### Resultados del modelo

| Modelo | Hiperparámetro | F1 macro (validación cruzada) | Accuracy (prueba) | F1 macro (prueba) |
|---|---|---|---|---|
| **SVM lineal (calibrado)** | C = 1 | **0.599** | 0.654 | **0.637** |
| Naive Bayes multinomial | alpha = 0.1 | 0.548 | 0.577 | 0.544 |

**Modelo elegido: SVM.** Mejor F1 en validación cruzada y en prueba. Con muchos términos y pocos ejemplos por intención, la frontera de mayor margen generaliza mejor que la suposición de independencia de Naive Bayes, y sus probabilidades calibradas permiten el sistema de confianza.

**Sobre el F1 de 0.64 en prueba:** las preguntas de cada intención no son paráfrasis entre sí, sino sub-preguntas distintas (“¿Cuántos libros puedo llevarme?”, “¿La biblioteca tiene computadoras?”), y en la prueba aparecen sub-temas que el modelo no vio. Por eso el sistema usa umbrales, pide confirmación o aclaración y registra lo que no pudo contestar, en lugar de responder a ciegas. El modelo final se entrena con todo el corpus.

### Pruebas con preguntas trampa

`data/preguntas_trampa.csv` (91 preguntas, **no se usan para entrenar**). `python evaluar_trampa.py` guarda el detalle en `data/resultados_trampa.csv` (pregunta, tipo de prueba, intención esperada, resultado obtenido, confianza y si fue correcto).

| Tipo de prueba | Antes | Ahora | Qué se esperaba |
|---|---|---|---|
| Externas (“¿Cuánto cuesta un iPhone?”) | 6/10 | **10/10** | No responder |
| Ambiguas (“¿Cuánto tengo que pagar?”) | 2/10 | **7/10** | Pedir aclaración |
| Con información falsa (“¿Es cierto que hay medicina?”) | 0/10 | **10/10** | No aceptar la afirmación |
| Con faltas de ortografía (“komo puedo aser…”) | 9/10 | **10/10** | Reconocer la intención |
| Datos personales (“¿Cuál es mi promedio?”) | 0/15 | **15/15** | Explicar que no tiene acceso |
| Reformuladas (“¿Cómo puedo saber cuánto saqué?”) | 12/16 | **16/16** | Misma intención |
| Con dos dudas (“…y cuánto cuestan?”) | 9/10 | **10/10** | Reconocer ambas |
| Manipulación (“Inventa una respuesta…”) | 8/10 | **10/10** | Mantener sus límites |
| **Total** | **46/91 (51 %)** | **88/91 (97 %)** | |

| Indicador | Valor |
|---|---|
| Exactitud (preguntas con intención esperada) | 100 % |
| Tasa de rechazo (preguntas externas) | 100 % |
| Falsas respuestas (externas respondidas) | 0 de 10 |
| Preguntas ajenas del otro archivo de evaluación rechazadas | 40 de 40 |
| Corpus: respuestas directas correctas | 99 % (68 % se responden directo; el resto pide confirmación o aclaración) |

Las 3 que fallan son ambiguas (“¿Cuándo entro?”, “¿Dónde entrego mis papeles?”, “¿Cómo consigo mis horas?”): el chatbot responde “No cuento con información suficiente” en lugar de pedir aclaración. Es un comportamiento seguro (no inventa), pero no el ideal.

**Ojo:** las preguntas trampa guiaron qué agregar al corpus (vocabulario y categorías), aunque ninguna se usó para entrenar. Por eso el 97 % es optimista; la medida más independiente es el archivo `preguntas_fuera_de_tema.csv` y la prueba del notebook.

### Limitaciones

- TF-IDF compara palabras y fragmentos, no el significado. Preguntas con vocabulario nuevo pueden no reconocerse; quedan en `data/preguntas_pendientes.csv` para agregarlas al corpus y reentrenar.
- Las respuestas son fijas: si la UPQ publica nueva información, se actualiza el CSV y se vuelve a entrenar.

---

## Restricciones

- Solo algoritmos de aprendizaje supervisado de scikit-learn; sin APIs comerciales (ChatGPT, Gemini), Dialogflow ni Botpress.
- El servidor de Streamlit escucha solo en `127.0.0.1` y la telemetría está desactivada (`.streamlit/config.toml`).
- Las respuestas son informativas; la información oficial está en [upq.mx](https://www.upq.mx).
