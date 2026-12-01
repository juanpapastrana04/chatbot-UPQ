# Asistente Virtual UPQ: chatbot con aprendizaje supervisado

Chatbot que responde preguntas frecuentes de alumnos y aspirantes de la **Universidad Politécnica de Querétaro (UPQ)** con información oficial. Clasifica la pregunta en una de **22 intenciones** con un modelo de aprendizaje supervisado (**TF-IDF + SVM**) y, según su nivel de confianza, responde, pide confirmación o aclaración, o reconoce que no tiene la información.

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
│   ├── corpus_upq.csv              # 704 preguntas: las 500 del banco (filas 1–500) + 204 agregadas
│   ├── fuentes.csv                 # documento oficial de cada intención y su tema
│   ├── preguntas_fuera_de_tema.csv # 40 preguntas ajenas, SOLO para probar los umbrales (no se entrenan)
│   ├── preguntas_trampa.csv        # 91 preguntas trampa, SOLO para evaluar (no se entrenan)
│   ├── pruebas_auditoria.csv       # 39 preguntas de la auditoría, SOLO para evaluar (no se entrenan)
│   ├── resultados_trampa.csv       # resultado de cada pregunta trampa (lo genera evaluar_trampa.py)
│   └── preguntas_pendientes.csv    # preguntas que el chatbot no pudo contestar (se llena al usarlo)
├── notebooks/
│   └── entrenamiento.ipynb         # ciclo de vida completo del modelo
├── models/
│   ├── modelo.pkl                  # SVM calibrado (modelo elegido)
│   ├── vectorizador.pkl            # TF-IDF
│   ├── referencias.pkl             # vectores del corpus (validación por similitud) y vocabulario
│   └── umbrales.json               # umbrales de confianza elegidos en el notebook
├── reportes/
│   ├── informe_auditoria.md        # errores encontrados, corregidos, pendientes y pruebas
│   ├── auditoria_corpus_antes.csv  # hallazgos de auditoria_corpus.py ANTES de corregir
│   ├── auditoria_corpus.csv        # hallazgos de auditoria_corpus.py con el corpus actual
│   ├── cambios_corpus.csv          # cada cambio al corpus con su motivo
│   └── reporte_pruebas.csv         # resultado de cada prueba automática
├── static/logo_upq.svg             # logotipo oficial (descargado de upq.mx, sin modificar)
├── utilidades.py                   # limpieza de texto y decisión (compartido por notebook, app y pruebas)
├── app.py                          # interfaz en Streamlit
├── auditoria_corpus.py             # revisa duplicados, preguntas parecidas entre intenciones, etc.
├── corregir_corpus.py              # aplica las correcciones de la auditoría y las registra
├── agregar_ejemplos.py             # agrega preguntas al corpus sin modificar las 500 del banco
├── pruebas_automaticas.py          # pruebas automáticas (corpus, respuestas, auditoría, trampa)
├── pruebas_banco.py                # pruebas con todo el corpus (detectar confusiones)
├── evaluar_trampa.py               # pruebas con preguntas trampa e indicadores de calidad
├── .streamlit/config.toml          # colores institucionales y servidor local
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

1. Carga y valida el CSV (sin vacíos, sin duplicados, al menos 25 preguntas y una sola respuesta por intención).
2. Limpia el texto (minúsculas, sin acentos ni signos, abreviaturas normalizadas).
3. Separa 80 % entrenamiento / 20 % prueba **por grupos**: las preguntas casi idénticas (similitud ≥ 0.85) forman un grupo y el grupo completo queda en un solo lado, para que el modelo no se evalúe con preguntas que ya vio (`StratifiedGroupKFold`).
4. Compara TF-IDF de palabras contra fragmentos de caracteres.
5. Entrena **SVM** (modelo principal) y **Naive Bayes** (comparativo) con `GridSearchCV` y la misma validación cruzada por grupos.
6. Compara F1, precisión, recall y matrices de confusión, y elige el modelo.
7. Analiza errores y las confusiones entre intenciones parecidas.
8. Elige los umbrales de confianza, de similitud y de las clases de control con validación cruzada.
9. Entrena el modelo final con todo el corpus y guarda los archivos de `models/`.
10. Prueba el flujo completo y las preguntas trampa.

---

## 3. Levantar la interfaz

```bash
streamlit run app.py
```

Abre **http://localhost:8501**. Escribe una pregunta o elige una pregunta frecuente de la pantalla de bienvenida. En la barra lateral puedes iniciar una conversación nueva, activar **“Mostrar detalles técnicos”** (intención, confianza y similitud de cada respuesta) y ver los temas que conoce y los datos del modelo.

**Interfaz:**
- Barra superior con el **logotipo oficial** de la UPQ (SVG de upq.mx, sin deformar) y el nombre **“Asistente Virtual UPQ”**.
- Colores institucionales verificados en la hoja de estilos de upq.mx y en el propio logotipo: **azul #002D72** y **rojo #BA0C2F**.
- Pantalla de bienvenida con preguntas frecuentes por sección (transporte escolar, grupos y horarios, trámites y pagos, vida universitaria).
- Mensajes del usuario a la derecha en azul; respuestas del asistente en tarjeta blanca con borde azul, la **fuente oficial** al pie y, si aplica, un recuadro **“Pendiente de validación oficial”**.
- Indicador “Buscando en la información oficial…” mientras responde.
- Botones para confirmar o elegir entre dos temas cuando la pregunta es ambigua.
- Se adapta a celular (probado a 375 px de ancho, sin desplazamiento horizontal).

---

## 4. Pruebas

```bash
python pruebas_automaticas.py   # todas las pruebas; genera reportes/reporte_pruebas.csv
python evaluar_trampa.py        # solo preguntas trampa e indicadores; genera data/resultados_trampa.csv
python auditoria_corpus.py      # revisión del corpus; genera reportes/auditoria_corpus.csv
```

`reportes/reporte_pruebas.csv` tiene, por cada prueba: conjunto, pregunta, intención esperada, intención detectada, acción, respuesta recuperada, confianza, resultado (OK/FALLA) y descripción del error.

| Conjunto | Qué comprueba | Resultado |
|---|---|---|
| Corpus | Cada una de las 704 preguntas se clasifica en su intención (consistencia; son preguntas de entrenamiento) | **704 / 704** |
| Respuestas | Cada intención recupera su respuesta y ninguna comparte respuesta con otra | **24 / 24** |
| Auditoría (no entrenadas) | Transporte 8/8, grupos 8/8, ambiguas 5/5, fuera de dominio 6/6, ortografía 5/6, datos personales 6/6 | **38 / 39** |
| Trampa (no entrenadas) | Ver la sección 5 | **87 / 90** |

Las preguntas de evaluación que también estén en el corpus se omiten y se avisa (hoy, solo “¿Qué carreras ofrece la UPQ?”, que está en el banco y en las preguntas trampa). Las 4 fallas son **fallbacks seguros** (dice que no tiene la información, no da una respuesta equivocada): “becaz para alumnos”, “¿Cuándo entro?”, “¿Dónde entrego mis papeles?” y “¿Cómo consigo mis horas?”.

---

## 5. Cómo funciona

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
   ├─► clase fuera_de_tema (prob. ≥ 0.27) ................................ → "No cuento con información suficiente…"
   ├─► datos propios: clase datos_personales (≥ 0.27) o "¿cuál es mi…?" ... → "No tengo acceso a expedientes…" + dónde consultarlo
   ├─► afirmación en la pregunta ("¿es cierto que…?") ..................... → "No puedo confirmar lo que mencionas…" + información oficial
   ├─► dos dudas ("¿…y cuánto cuesta?") de temas distintos ................ → responde las dos
   ├─► palabra desconocida + pregunta poco parecida ("iPhone") ............ → "No cuento con información suficiente…"
   ├─► pregunta ambigua (sus palabras no apuntan a un tema) ............... → "¿Te refieres a A o a B?"
   ▼
Confianza entre los 22 temas
   ├─ < 0.26 o similitud < 0.30 ........ → "No cuento con información suficiente…" + se guarda en preguntas_pendientes.csv
   ├─ 0.26 – 0.47 ...................... → "¿Tu pregunta es sobre <tema>?" (o "¿A o B?" si el segundo tema es plausible)
   └─ ≥ 0.47 ........................... → respuesta oficial + fuente
```

**Aclaraciones relacionadas:** solo se ofrece un segundo tema si es plausible (probabilidad ≥ 0.15 y al menos 40 % de la del primero). Así, “¿Dónde puedo consultar los grupos disponibles?” ya no ofrece temas sin relación.

### Datos

- **Corpus:** `data/corpus_upq.csv`, columnas `pregunta`, `intencion` y `respuesta`. Cada intención tiene **una sola respuesta oficial**, y ninguna respuesta se comparte entre intenciones.
  - **Filas 1–500: el banco del equipo.** El texto y el orden de las 500 preguntas no se modificaron; 25 se **reetiquetaron** con su motivo (sección 6).
  - **Filas 501–704: agregadas**, sin borrar ninguna pregunta:
    - `fuera_de_tema` (80) y `datos_personales` (40): clases de control.
    - `transporte_escolar` (27 nuevas + 1 reetiquetada) y `grupos_y_horarios` (14 nuevas + 12 reetiquetadas): intenciones creadas en la auditoría.
    - Variantes en intenciones donde faltaba vocabulario (“cuánto saqué”, “terminar mis horas”, “clave”, “registrarme”).
  - Ninguna pregunta agregada está en los archivos de evaluación (`agregar_ejemplos.py` lo verifica).
- **Intenciones (22 temas):** `informacion_general`, `oferta_educativa`, `requisitos_admision`, `proceso_inscripcion`, `reinscripciones`, `calendario_escolar`, `consulta_calificaciones`, `servicios_escolares`, `solicitud_becas`, `servicio_social`, `estadias_profesionales`, `titulacion`, `ubicacion_instalaciones`, `biblioteca`, `laboratorios`, `contacto_universidad`, `correo_institucional`, `soporte_tecnico`, `actividades_universitarias`, `costos_y_pagos`, **`transporte_escolar`** y **`grupos_y_horarios`**. Más 2 de control: `datos_personales` y `fuera_de_tema`.
- **Respuestas:** solo con información oficial de la UPQ (upq.mx, convocatorias en PDF y portal de transparencia, consultados en noviembre de 2026). Cada intención tiene su documento en `data/fuentes.csv` y la interfaz lo muestra como “Fuente oficial”. Lo que no se pudo verificar en una fuente oficial **no se afirma**: aparece en un apartado **“Pendiente de validación oficial”** con el contacto que puede confirmarlo. El chatbot **nunca** dice tener acceso a datos personales.

### Umbrales

La propuesta inicial (85 % responder, 65–84 % confirmar, menos de 65 % no responder) eran valores de ejemplo. Al probarlos, con 22 intenciones la probabilidad se reparte y el SVM calibrado **nunca** llegó a 85 %: el chatbot no habría respondido nada directo. Todos los umbrales se eligieron con los datos (sección 8 del notebook):

| Umbral | Valor | Regla |
|---|---|---|
| Confirmar | **0.26** | El más alto que conserva al menos el 95 % de los aciertos (validación cruzada). |
| Responder | **0.47** | El más bajo con el que al menos el 90 % de lo que se responde es correcto. |
| Similitud mínima | **0.30** | Conserva el 95 % de los aciertos de prueba. |
| `fuera_de_tema` | **0.27** | El más bajo que marca como ajena a lo sumo el 1 % de las preguntas de los temas. |
| `datos_personales` | **0.27** | Igual, para datos personales. |

La confianza de un tema se calcula solo entre los 22 temas (sin las clases de control), para que una clase de control con probabilidad débil no le quite confianza a un tema real.

### Resultados del modelo

Separación por grupos: 704 preguntas en 698 grupos (6 con dos o más preguntas casi idénticas), **0 grupos compartidos** entre entrenamiento (563) y prueba (141).

| Representación TF-IDF | F1 macro (validación cruzada) |
|---|---|
| Palabras (1–2) | 0.580 |
| **Fragmentos de caracteres (2–5)** | **0.642** |

| Modelo | Hiperparámetro | F1 macro (val. cruzada) | Accuracy (prueba) | Precisión macro | Recall macro | F1 macro (prueba) |
|---|---|---|---|---|---|---|
| **SVM lineal (calibrado)** | C = 10 | **0.643 ± 0.049** | **0.730** | **0.763** | **0.736** | **0.732** |
| Naive Bayes multinomial | alpha = 0.3 | 0.575 ± 0.043 | 0.652 | 0.753 | 0.635 | 0.643 |

**Modelo elegido: SVM.** Mejor F1 en validación cruzada y en prueba con las mismas particiones. Con muchos términos y pocos ejemplos por intención, la frontera de mayor margen generaliza mejor que la suposición de independencia de Naive Bayes, y sus probabilidades calibradas permiten el sistema de confianza.

**Análisis de errores (38 de 141 en prueba):** las confusiones principales son `correo_institucional ↔ soporte_tecnico` (13 de 56 preguntas, 23 %: “perdí la clave de mi cuenta institucional” es de las dos) y `contacto_universidad → informacion_general` (7). `contacto_universidad` obtuvo **F1 = 0.00 en prueba**: sus 6 preguntas de prueba (teléfono, redes sociales) se clasificaron como información general u oferta educativa porque comparten vocabulario genérico (“la universidad”, “la UPQ”). El modelo final, entrenado con todo el corpus, sí las reconoce, pero preguntas nuevas de contacto suelen llegar a la confirmación (“¿Tu pregunta es sobre contacto?”) en lugar de la respuesta directa. Las matrices de confusión están en la sección 6 del notebook.

### Limitaciones

- TF-IDF compara palabras y fragmentos, no el significado. Preguntas con vocabulario nuevo pueden no reconocerse; quedan en `data/preguntas_pendientes.csv` para agregarlas al corpus y reentrenar.
- Las respuestas son fijas: si la UPQ publica nueva información, se actualiza el CSV y se vuelve a entrenar.
- Los datos marcados como “Pendiente de validación oficial” necesitan confirmarse con la UPQ (lista en `reportes/informe_auditoria.md`).

---

## 6. Auditoría del corpus

El detalle está en [`reportes/informe_auditoria.md`](reportes/informe_auditoria.md) y cada cambio en `reportes/cambios_corpus.csv` (88 cambios: 25 reetiquetas, 55 preguntas nuevas y 8 respuestas corregidas). En resumen:

- **Transporte escolar** no existía como intención (una pregunta estaba en becas): se creó con las 6 rutas, horarios, solicitud, sorteo, costo y reglas de la convocatoria oficial.
- **Grupos, horarios y carga académica** estaban repartidos en 4 intenciones: se creó `grupos_y_horarios`.
- **Reetiquetas:** preguntas que pedían lo mismo en intenciones distintas (teléfono, ubicación, kardex), etiquetas cruzadas entre soporte técnico y laboratorios, y una pregunta de reinscripción que estaba en inscripción de nuevo ingreso.
- **Respuestas corregidas:** se quitaron datos no verificados (misión, visión, año de fundación y matrícula, fechas de calificaciones, lista de laboratorios, detalles del correo y canales de soporte) y se marcaron como pendientes de validación.

### Pruebas con preguntas trampa

`data/preguntas_trampa.csv` (91 preguntas, **no se usan para entrenar**). `python evaluar_trampa.py` guarda el detalle en `data/resultados_trampa.csv`.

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

`pruebas_automaticas.py` reporta 87/90 porque omite “¿Qué carreras ofrece la UPQ?” (también está en el banco, así que no es una prueba independiente).

| Indicador | Valor |
|---|---|
| Exactitud (preguntas con intención esperada) | 100 % |
| Tasa de rechazo (preguntas externas) | 100 % |
| Falsas respuestas (externas respondidas) | 0 de 10 |

Las 3 que fallan son ambiguas (“¿Cuándo entro?”, “¿Dónde entrego mis papeles?”, “¿Cómo consigo mis horas?”): el chatbot responde “No cuento con información suficiente” en lugar de pedir aclaración. Es un comportamiento seguro (no inventa), pero no el ideal.

**Ojo:** las preguntas trampa guiaron qué agregar al corpus (vocabulario y categorías), aunque ninguna se usó para entrenar. Por eso el 97 % es optimista; las medidas más independientes son la prueba por grupos del notebook y `data/pruebas_auditoria.csv`.

---

## Restricciones

- Solo algoritmos de aprendizaje supervisado de scikit-learn; sin APIs comerciales (ChatGPT, Gemini), Dialogflow ni Botpress.
- El servidor de Streamlit escucha solo en `127.0.0.1` y la telemetría está desactivada (`.streamlit/config.toml`).
- Las respuestas son informativas; la información oficial está en [upq.mx](https://www.upq.mx).
