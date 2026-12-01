# Asistente UPQ: chatbot de servicios estudiantiles

Chatbot que responde dudas de alumnos y aspirantes de la **Universidad Politécnica de Querétaro**: carreras, admisión, costos oficiales de cada trámite, becas, reinscripción, recursamientos, ETC, qué hacer si repruebas, bajas, credencial, transporte, titulación y más.

Combina dos modelos de **aprendizaje supervisado** con scikit-learn:

1. **Clasificador de intenciones** (TF-IDF + Regresión logística, elegida entre 4 algoritmos): reconoce el tema de la pregunta (29 intenciones) y da la respuesta oficial de ese tema.
2. **Búsqueda en documentos oficiales** (TF-IDF + KNN con distancia coseno): si la pregunta es más específica, encuentra el fragmento más parecido en una base de conocimiento construida con 23 documentos oficiales de la UPQ.

Si la pregunta no tiene que ver con la UPQ, o no hay información oficial para responderla, el asistente lo dice claramente: **“no tengo esa información”** (una clase de rechazo `fuera_de_tema`, zonas de decisión y reglas explícitas; ver sección 5).

Además tiene **memoria de conversación**: entiende “dame más detalles” y preguntas de seguimiento como “¿y cuánto cuesta?”.

Todo se ejecuta **localmente**: no usa APIs comerciales, modelos de lenguaje ni servicios en la nube.

> Tarea Especial 2/2: Fundamentos de Inteligencia Artificial

**Integrantes:**
- _Nombre 1_ (@usuario)
- _Nombre 2_ (@usuario)
- _Nombre 3_ (@usuario)

---

## Estructura

```
upq-chatbot/
├── data/
│   ├── corpus_upq.csv            # corpus de intenciones: texto, intencion, respuesta
│   ├── corpus_persona_*.csv      # partes del corpus de cada integrante
│   ├── base_conocimiento.csv     # 66 fragmentos de documentos oficiales de la UPQ
│   ├── fuentes_intenciones.csv   # documento oficial de cada intención
│   └── fuera_de_tema.csv         # 224 preguntas que NO se deben responder (clase de rechazo)
├── models/
│   ├── modelo.pkl                # clasificador elegido (Regresión logística)
│   ├── vectorizador.pkl          # TF-IDF del clasificador
│   └── buscador.pkl              # TF-IDF + KNN de la base de conocimiento
├── notebooks/
│   └── entrenamiento.ipynb       # ciclo de vida completo del modelo
├── tests/
│   └── preguntas_reales.py       # 74 preguntas escritas como alumno: mide el sistema con y sin PLN
├── docs/
│   └── defensa.md                # guía para la revisión presencial
├── static/                       # avatar e interfaz web extra (HTML, CSS, JS)
├── chatbot.py                    # lógica: limpieza, predicción, búsqueda y fallback
├── app.py                        # interfaz oficial en Gradio: carga, predice y responde
├── app_web.py                    # interfaz extra (Flask + static/), misma lógica
├── requirements.txt
├── README.md
└── CHECKLIST.md
```

---

## 1. Instalación

Requisitos: **Python 3.11 o superior** (probado con 3.14) y Git.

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

> `scikit-learn` está fijo en una versión exacta porque los archivos `.pkl` solo cargan bien con la misma versión con la que se entrenaron.

---

## 2. Datos

### Corpus de intenciones (`data/corpus_upq.csv`)

CSV en UTF-8 con tres columnas:

| Columna | Contenido | Ejemplo |
|---|---|---|
| `texto` | Cómo lo preguntaría un alumno | `¿Cuánto cuesta la inscripción?` |
| `intencion` | Etiqueta en minúsculas, sin acentos, con guion bajo | `costos` |
| `respuesta` | Respuesta oficial (la misma en todas las filas de esa intención) | `Las cuotas de la UPQ se fijan en UMA…` |

**29 intenciones × 30 variantes = 870 frases:**

| Grupo | Intenciones |
|---|---|
| Ingreso y oferta | `carreras`, `posgrado`, `admision`, `costos`, `becas` |
| Vida escolar | `reinscripcion`, `horarios`, `calendario_escolar`, `cambio_carrera`, `bajas` |
| Si repruebas | `reprobar` (qué hacer, NC, alumno irregular), `recursamiento`, `etc` (Evaluación a Título de Competencia) |
| Trámites y sistemas | `tramites_constancias`, `credencial`, `pagos_sii`, `contrasenas`, `facturacion` |
| Campus | `ubicacion`, `contacto`, `autoridades`, `transporte`, `estacionamiento` |
| Egreso | `servicio_social`, `estadias`, `titulacion` |
| Conversación | `saludo`, `despedida`, `mas_detalles` (peticiones como “dame más detalles”, que usa la memoria de conversación) |

**Costos oficiales** (portal de transparencia, 3er trimestre 2026): proceso de admisión $1,869 (por equivalencia $1,278), inscripción y reinscripción $5,279, reinscripción de posgrado $16,095, certificado parcial $833, constancia $97, kárdex / historial / boleta $129, reposición de credencial $208 y transporte $1,396.

> **Lo que no está publicado:** el costo de un recursamiento o de un ETC no aparece en el portal de transparencia (el monto sale en la referencia que genera el SII), y el Reglamento de Estudios y el catálogo de ingresos no están disponibles en línea (sus ligas dan error 404). El asistente lo dice así y no inventa montos.

Cada integrante tiene su archivo `data/corpus_persona_a.csv`, `_b` o `_c`. Para unirlos en el corpus final:

```bash
python -c "import pandas as pd, glob; pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data/corpus_persona_*.csv'))]).to_csv('data/corpus_upq.csv', index=False)"
```

### Base de conocimiento (`data/base_conocimiento.csv`)

66 fragmentos cortos tomados de documentos oficiales: rutas y horarios de transporte, convocatorias de reinscripción (con recursamiento y ETC), titulación y transporte, costos oficiales de trámites, qué hacer si repruebas, admisión, certificado parcial, calendario escolar, preguntas frecuentes, facturación, estacionamiento, reposición de credencial, directorio, autoridades, carreras y posgrados.

> **Profesores y directores de carrera:** el directorio oficial de transparencia registra a los 37 profesores de tiempo completo dentro de la Secretaría Académica, **sin indicar su carrera**, y no publica el nombre de cada director de programa educativo. Por eso el asistente da las autoridades que sí son públicas y, para cada carrera, la extensión de su dirección; no inventa nombres.

| Columna | Contenido |
|---|---|
| `tema`, `titulo` | Clasificación y nombre del fragmento |
| `palabras_clave` | Cómo lo diría un alumno (“perdí mi credencial”, “carro”), para que la búsqueda lo encuentre |
| `texto` | Información oficial |
| `fuente_titulo`, `fuente_url` | Documento de upq.mx de donde salió |

### Fuentes

Todo se tomó de sitios oficiales de la UPQ (upq.mx y su portal de transparencia). Fechas de consulta: **19, 26 y 29 de noviembre de 2026**.

| Documento | Usado en |
|---|---|
| [Convocatoria de reinscripción SD2026](https://www.upq.mx/storage/pdfs/1786375800_Convocatoria%20Reinscripcio%CC%81n_%20SD2026.pdf) | reinscripción, recursamiento, ETC, reprobar, horarios, carreras |
| [Convocatoria de titulación oct. 2026](https://www.upq.mx/storage/pdfs/1791843421_UPQ-DSE-FO-001-CONVOCATORIA%20DE%20TITULACIO%CC%81N-LICENCIATURA%20-%20OCTUBRE%202026%20(1).pdf) | titulación, costos |
| [Calendario escolar sep 2026 – ago 2027](https://www.upq.mx/storage/pdfs/1786047122_UPQ_Calendario%20Escolar_SEP26-AGO27_001.pdf) | calendario escolar, becas |
| [Preguntas frecuentes](https://www.upq.mx/storage/pdfs/1722639662_07%20Preguntas%20frecuentes.pdf) | servicio social, trámites, pagos |
| [Comprobantes de estudio](https://www.upq.mx/storage/pdfs/1762887374_061025_SE_Procedimiento%20de%20Kardex-Comprobante%20de%20Estudio%20(1).pdf) | trámites, costos |
| [Rutas de transporte institucional](https://www.upq.mx/storage/pdfs/1779988769_UPQ_RUTAS%20DE%20TRANSPORTE_2026_v2.pdf) | transporte |
| [Convocatoria de transporte SD2026](https://www.upq.mx/storage/pdfs/1786472435_Convocatoria%20transporte_SD2026%20(11).pdf) | transporte, costos |
| [Facturación: requisitos](https://www.upq.mx/storage/pdfs/1763568821_UPQ_Facturacion_Requisitos.pdf) | facturación |
| [Estacionamiento](https://www.upq.mx/storage/pdfs/1722639268_01%20Estacionamiento.pdf) | base de conocimiento |
| [Reposición de credencial](https://www.upq.mx/storage/pdfs/1769101732_UPQ_Reposicion%20de%20Credencial_2026.pdf) | base de conocimiento |
| [Reactivar o liberar pagos](https://www.upq.mx/storage/pdfs/1769101746_UPQ_Reactivar%20o%20liberar%20pagos_2026.pdf) | base de conocimiento |
| [Trámites y costos (Transparencia, Art. 66 fracc. XIX, 3er trimestre 2026)](https://transparencia.upq.mx/transparencia/) | costos, admisión, trámites, credencial |
| [Directorio de servidores públicos (Transparencia, Art. 66 fracc. VII, 3er trimestre 2026)](https://transparencia.upq.mx/transparencia/) | autoridades (solo nombre, cargo y área; no se usan montos) |
| [Ubicación](https://www.upq.mx/Institucion/Ubicacion/) · [Directorio](https://www.upq.mx/Institucion/Directorio/) · [Servicios Estudiantiles](https://www.upq.mx/ServiciosEstudiantiles/) | ubicación, contacto, admisión, estadías |
| Páginas de las 7 carreras ([ejemplo: Mecatrónica](https://www.upq.mx/carreras/informes/ingenieria-mecatronica&1)) · [Posgrado](https://drive.google.com/file/d/1__1_A98VEf7azfqZCQueXAz1AvycX7et/view) | carreras, posgrado |

> En la fecha de consulta no había una convocatoria de admisión de licenciatura publicada, por eso `admision` remite a la sección de convocatorias y al correo de captación. Los horarios de atención de oficinas tampoco están publicados.

---

## 3. Entrenar el modelo

```bash
jupyter notebook notebooks/entrenamiento.ipynb
```

En Jupyter: **Kernel → Restart & Run All**. El notebook:

1. Carga y valida el corpus (nulos, una respuesta por intención, mínimo 20 variantes).
2. Limpia el texto: minúsculas, sin acentos y sin puntuación.
3. Separa train/test 80/20 de forma estratificada (`random_state=42`).
4. Vectoriza con TF-IDF de fragmentos de caracteres (2 a 5 letras), ajustando **solo con train**.
5. Entrena **4 algoritmos** (SVM lineal, Regresión logística, Naive Bayes y KNN) con el mismo split, ajustando sus hiperparámetros con `GridSearchCV` (validación cruzada de 5 particiones solo sobre train).
6. Evalúa cada modelo en test: precisión, recall, F1, matriz de confusión y análisis de errores.
7. Elige el modelo con mayor F1 macro en validación cruzada y calcula el umbral de confianza.
8. Reentrena con todo el corpus y guarda `models/modelo.pkl` y `models/vectorizador.pkl`.
9. Construye el buscador KNN de la base de conocimiento, lo evalúa (top-1 / top-3), calcula su umbral y guarda `models/buscador.pkl`.

También se puede ejecutar sin abrir Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/entrenamiento.ipynb
```

---

## 4. Levantar la interfaz

### Interfaz oficial (Gradio)

```bash
python app.py
```

Abre **http://localhost:7860** en el navegador (tarda unos segundos en arrancar).

- Escribe una pregunta (aunque tenga faltas de ortografía) o elige una de las preguntas frecuentes. Cada respuesta termina con su fuente oficial; si no hay información oficial, lo dice en rojo.
- Cada respuesta indica su origen: **Respuesta oficial** (intención), **Encontrado en documentos oficiales** (búsqueda) o **Sin coincidencias** (fallback), con liga al documento de upq.mx.
- Si un documento responde la pregunta con más detalle (por ejemplo, el horario exacto de una ruta), se cita directamente en la respuesta. Los demás aparecen en **Más información de documentos oficiales**.
- **Ajustes** (botón ‹ arriba a la derecha): umbral de confianza, “Mostrar detalles técnicos” (intención, confianza y similitud de cada respuesta, útil para la revisión) y datos del modelo.
- Modo claro u oscuro según el sistema; también se puede forzar con `http://localhost:7860/?__theme=light` o `?__theme=dark`.

### Interfaz extra (página web propia)

```bash
python app_web.py
```

Abre **http://localhost:5000**. Usa el mismo `chatbot.py`, pero con diseño de página web normal: encabezado con navegación, respuestas como texto con su fuente al pie, preguntas frecuentes, historial guardado en el navegador, modo oscuro y adaptación a celular.

---

## 5. Cómo funciona

```
Pregunta del alumno
      │
      ▼
limpiar_texto()                  "¿Cuánto cuesta?" → "cuanto cuesta"
      │
      ├──► Clasificador  (vectorizador.pkl + modelo.pkl) → intención + confianza + prob. "fuera de tema"
      └──► Buscador      (buscador.pkl)                  → fragmento más parecido + similitud
      │
      ▼
PUERTA DE ENTRADA: ¿se puede responder con información de la UPQ?
   · reglas: otra institución, hora/fecha actual, pedidos dañinos, texto vacío ──► "no tengo esa información"
   · ninguna palabra conocida y ningún documento parecido ("jajaja") ──► "no tengo esa información"
   · prob. fuera de tema ≥ 0.75 (zona alta)   ──► "no tengo esa información" (salvo documento muy parecido
                                                   o seguimiento del tema anterior)
   · prob. fuera de tema ≥ 0.20 (zona dudosa) ──► solo con evidencia (intención ≥ 0.60, documento muy
                                                   parecido o seguimiento del tema anterior); palabra
                                                   desconocida (p. ej. "wifi") ──► "no tengo esa información"
      │ pasa
      ▼
¿confianza ≥ umbral (0.35)?
   sí ──► respuesta oficial de la intención + fragmentos relacionados del mismo tema
          (excepción: si la confianza < 0.60 y hay un fragmento muy parecido, gana el fragmento)
   no ──► ¿similitud ≥ umbral de búsqueda (0.18)?
             sí ──► fragmento del documento oficial
             no ──► "no tengo esa información" (fallback)
```

- **TF-IDF** da más peso a los términos que distinguen un tema (*beca*, *kardex*, *estadía*) y menos a los que aparecen en todas las frases (*que*, *la*, *de*).
- Se usan **fragmentos de caracteres** en lugar de palabras completas: “titulo”, “titularme” y “titulación” comparten `titul`, así el modelo reconoce variantes y errores de dedo.
- **Búsqueda con KNN:** cada fragmento de la base de conocimiento es una clase con un ejemplo; un `KNeighborsClassifier` con distancia coseno (1 − similitud coseno) asigna la pregunta al fragmento más cercano y devuelve los 2 siguientes como relacionados.
- **Limpieza compartida:** `chatbot.py` contiene la limpieza, la predicción y la búsqueda; el notebook, `app.py` y `app_web.py` lo importan, así el texto se procesa igual al entrenar y al responder.

### Preguntas que no se pueden responder

Un clasificador de intenciones **siempre** elige alguna de sus clases: sin protección, “¿qué hora es?” se respondería como `horarios` y “becas de la UNAM” como `becas`. Para que el asistente diga claramente **“no tengo esa información”**:

1. **Clase de rechazo `fuera_de_tema`** (aprendizaje supervisado): se entrena con 224 preguntas en `data/fuera_de_tema.csv` (conocimiento general, tareas, entretenimiento, compras, otras universidades, política, salud, programación, frases sin sentido y preguntas de la UPQ sin información oficial). Es la técnica estándar de los asistentes conversacionales (*out of scope*).
2. **Tres zonas de decisión** según su probabilidad (sección 7.2 del notebook): baja → flujo normal; dudosa (≥ 0.20) → solo se responde con evidencia; alta (≥ 0.75) → se rechaza, salvo que un documento oficial sea muy parecido (“perdí mi credencial”) o sea un seguimiento que responde un documento del tema anterior (“¿y las fotos?”).
3. **Reglas explícitas** para huecos que el modelo no cubre: otras instituciones (UNAM, IPN, UAQ, Tec…), la hora o fecha actual, pedidos dañinos (“hackear”), frases sin ninguna palabra conocida (“jajaja”) y palabras que no aparecen en ningún dato oficial (“wifi”).
4. **La memoria no se usa ni cambia** cuando la pregunta es ajena: “¿y el clima?” después de hablar del camión ya no responde del transporte, y “dame más detalles de la segunda guerra mundial” no amplía el tema anterior.

**Auditoría** (sección 10 del notebook, con preguntas que **no** se usaron para entrenar):

| Grupo | Resultado |
|---|---|
| Preguntas fuera de tema (“¿Quién ganó el mundial?”, “¿Cuánto cuesta un iPhone?”, “¿qué hora es?”…) | **21/21** reciben “no tengo esa información” |
| Conversaciones tramposas (camión → “¿y cuánto cuesta un iPhone?”) | **5/5** |
| Preguntas de la UPQ sin información oficial (cafetería, alberca, wifi…) | **4/4** |
| Preguntas válidas de la UPQ (para comprobar que no se rechaza de más) | **16/16** se responden |
| Preguntas de alumno redactadas de otra forma (“¿Cómo hago para volver a llevar una materia?”, “si saqué NC en física, ¿qué sigue?”, “¿Cuánto vale una constancia?”…) | **20/20** llegan a la intención correcta |

### Procesamiento de lenguaje natural (PLN)

Los alumnos no escriben como el corpus: saludan antes de preguntar, abrevian y tienen faltas de ortografía. Antes de clasificar, `Chatbot.comprender` (en `chatbot.py`) procesa la pregunta:

| Paso | Técnica | Ejemplo |
|---|---|---|
| 1 | Normalización: limpieza + diccionario de lenguaje coloquial | “ke ago si repruebo” → “que hago si repruebo” |
| 2 | Quitar saludos y relleno del inicio | “hola buenas tardes, quería saber cuánto cuesta…” → “cuanto cuesta…” |
| 3 | Corrección ortográfica contra el vocabulario oficial: **clave fonética del español** (b/v, c/s/z, qu/k, h muda) y **distancia de edición** | “como me doy de vaja” → “como me doy de baja”; “nesesito una constansia” → “necesito una constancia” |
| 4 | Sinónimos y modismos | “¿quién es el mero mero?” → “¿quién es el rector?” |
| 5 | *Stemming* (raíces Snowball en español, NLTK) | “reinscribirme” y “reinscripción” se reconocen como la misma palabra conocida |

Una palabra que no se parece a nada del vocabulario oficial (“wifi”) no se “corrige”: así la puerta de entrada detecta que no hay información oficial. En `tests/preguntas_reales.py` hay 74 preguntas escritas como las escribe un alumno (no están en el corpus): **sin PLN se responden bien 64 (86 %); con PLN, 70 (95 %)**. Las raíces también se probaron como variables del modelo (sección 2.1 del notebook) y no mejoran la validación cruzada, por eso el PLN se aplica a la pregunta y no al entrenamiento.

```bash
python tests/preguntas_reales.py
```

### Memoria de conversación

Cada pregunta se clasifica sola, así que “dame más detalles” no tiene palabras de ningún tema. Para entender el contexto, la interfaz guarda una memoria pequeña (pregunta anterior, tema y fragmentos ya mostrados) y la manda en cada turno:

| El alumno escribe… | Qué hace el asistente |
|---|---|
| “Dame más detalles”, “explícame mejor”, “¿qué más?” | El clasificador detecta la intención `mas_detalles` y el asistente muestra **el siguiente fragmento del mismo tema** que todavía no había mostrado (uno por petición), indicando cuántos quedan. |
| “¿Y cuánto cuesta?”, “¿y cuándo es?”, “¿y dónde?” (después de otro tema) | Si la frase empieza con un conector (“y”, “pero”, “entonces”…) y pregunta por un atributo (costo, horario, fecha, lugar, contacto), se busca ese dato **dentro del tema anterior**. Ejemplo: transporte → “¿y cuánto cuesta?” → 11.90 UMA. |
| Frases cortas o con conector que **solas no alcanzan el umbral** (por ejemplo, "¿y la otra?") | Se clasifican junto con la pregunta anterior; se usa esa interpretación solo si resulta el mismo tema con confianza suficiente. Si la frase se entiende sola ("costos de cuatrimestres", "¿quién es la rectora?"), se respeta como **tema nuevo**. |

La interfaz lo indica con “↪ Entendí que sigues hablando del tema anterior”. Está implementado en `Chatbot.responder` (`chatbot.py`) y demostrado en la sección 9.4 del notebook.

### Resultados

**Clasificador:** 1,094 frases (870 de 29 intenciones + 224 de `fuera_de_tema`), test de 219 (20 %). Hiperparámetros elegidos con `GridSearchCV` (validación cruzada de 5 particiones sobre train).

| Modelo | Mejor hiperparámetro | F1 validación cruzada | Accuracy | Precisión (macro) | Recall (macro) | F1 test (macro) |
|---|---|---|---|---|---|---|
| **Regresión logística** | C = 100 | **0.811 ± 0.009** | 0.808 | 0.828 | 0.815 | 0.817 |
| SVM lineal (calibrado) | C = 10 | 0.806 ± 0.017 | 0.817 | 0.839 | 0.826 | **0.827** |
| Naive Bayes multinomial | alpha = 0.03 | 0.730 ± 0.010 | 0.703 | 0.705 | 0.730 | 0.701 |
| KNN | k = 9, ponderado | 0.692 ± 0.021 | 0.689 | 0.704 | 0.733 | 0.694 |

**Modelo elegido: Regresión logística.** Tiene el mejor F1 en validación cruzada (0.811, y la menor desviación: ±0.009), el criterio definido antes de ver el test. En test el SVM queda apenas arriba (0.827 vs 0.817; 40 vs 42 errores de 219): cada intención tiene solo 6 frases de test y un error mueve el F1 ~0.01, así que la validación cruzada es más confiable. Además da probabilidades directamente, que es lo que usan el umbral y las zonas de rechazo.

**Buscador (KNN):** con 24 preguntas de prueba, el fragmento correcto sale primero en el 92 % de los casos y entre los 3 primeros en el 100 %. Con umbral de similitud 0.18, el 90 % de las preguntas fuera de tema van al fallback.

**Principales fuentes de error del clasificador:** despedidas cortas (“cuídate”, “muy amable”) marcadas como `fuera_de_tema`, preguntas ajenas parecidas a `horarios` o `saludo`, y temas que de verdad se mezclan: `etc` ↔ `recursamiento`, `carreras` ↔ `cambio_carrera`, `costos` ↔ `tramites_constancias`. Por eso la decisión final no usa la predicción sola: combina zonas, documentos y reglas. El análisis completo está en las secciones 6.3, 7.2 y 10 del notebook.

---

## Restricciones

- Solo algoritmos de aprendizaje supervisado de scikit-learn; sin APIs comerciales, modelos generativos ni servicios en la nube (Dialogflow, Botpress, etc.).
- Los servidores escuchan solo en `127.0.0.1` y la telemetría de Gradio está desactivada.
- Las respuestas son informativas; la información oficial está en [upq.mx](https://www.upq.mx).
