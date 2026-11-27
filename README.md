# Asistente UPQ: chatbot de preguntas frecuentes

Chatbot que responde dudas frecuentes de alumnos y aspirantes de la **Universidad Politécnica de Querétaro** (carreras, admisión, costos, becas, trámites, etc.).

Clasifica la intención de la pregunta con **TF-IDF + un modelo de scikit-learn** y devuelve la respuesta oficial de esa intención. Si el modelo no está seguro, responde con un mensaje de respaldo (*fallback*).

Todo se ejecuta **localmente**: no usa APIs comerciales ni servicios en la nube.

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
│   ├── corpus_upq.csv          # corpus final: texto, intencion, respuesta
│   └── corpus_persona_*.csv    # partes del corpus de cada integrante
├── models/
│   ├── modelo.pkl              # clasificador elegido
│   └── vectorizador.pkl        # TF-IDF entrenado
├── notebooks/
│   └── entrenamiento.ipynb     # ciclo de vida del modelo
├── .streamlit/config.toml      # tema visual de la interfaz
├── app.py                      # interfaz de chat (carga, predice, fallback)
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

## 2. Corpus

Archivo: `data/corpus_upq.csv`, codificado en UTF-8, con tres columnas:

| Columna | Contenido | Ejemplo |
|---|---|---|
| `texto` | Cómo lo preguntaría un alumno | `¿Cuánto cuesta la inscripción?` |
| `intencion` | Etiqueta en minúsculas, sin acentos, con guion bajo | `costos` |
| `respuesta` | Respuesta oficial (la misma en todas las filas de esa intención) | `La inscripción cuesta...` |

**Intenciones (12):** `carreras`, `admision`, `costos`, `becas`, `ubicacion`, `contacto`, `horarios`, `calendario_escolar`, `servicio_social`, `estadias`, `titulacion`, `tramites_constancias`.

Cada intención tiene 25 variantes (300 filas en total).

### Unir las partes del equipo

Cada integrante llena su archivo `data/corpus_persona_a.csv`, `_b` o `_c`. Para unirlos en el corpus final:

```bash
python -c "import pandas as pd, glob; pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data/corpus_persona_*.csv'))]).to_csv('data/corpus_upq.csv', index=False)"
```

### Fuentes de las respuestas

Todas las respuestas se tomaron del sitio oficial de la UPQ (upq.mx). Fecha de consulta: **19 de noviembre de 2026**.

| Intención | Fuente(s) en upq.mx |
|---|---|
| carreras | [Menú Carreras](https://www.upq.mx/carreras/informes/ingenieria-mecatronica&1) · [Convocatoria de reinscripción SD2026 (lista de programas)](https://www.upq.mx/storage/pdfs/1786375800_Convocatoria%20Reinscripcio%CC%81n_%20SD2026.pdf) |
| admision | [Servicios Estudiantiles (convocatorias y resultados)](https://www.upq.mx/ServiciosEstudiantiles/) · [Ubicación / Contáctanos](https://www.upq.mx/Institucion/Ubicacion/) |
| costos | [Convocatoria de reinscripción SD2026](https://www.upq.mx/storage/pdfs/1786375800_Convocatoria%20Reinscripcio%CC%81n_%20SD2026.pdf) · [Convocatoria de titulación oct. 2026](https://www.upq.mx/storage/pdfs/1791843421_UPQ-DSE-FO-001-CONVOCATORIA%20DE%20TITULACIO%CC%81N-LICENCIATURA%20-%20OCTUBRE%202026%20(1).pdf) · [Comprobantes de estudio](https://www.upq.mx/storage/pdfs/1762887374_061025_SE_Procedimiento%20de%20Kardex-Comprobante%20de%20Estudio%20(1).pdf) |
| becas | [Calendario escolar sep 2026 – ago 2027](https://www.upq.mx/storage/pdfs/1786047122_UPQ_Calendario%20Escolar_SEP26-AGO27_001.pdf) · [Servicios Estudiantiles](https://www.upq.mx/ServiciosEstudiantiles/) · [Directorio](https://www.upq.mx/Institucion/Directorio/) |
| ubicacion | [Ubicación](https://www.upq.mx/Institucion/Ubicacion/) |
| contacto | [Directorio](https://www.upq.mx/Institucion/Directorio/) · [Ubicación / Contáctanos](https://www.upq.mx/Institucion/Ubicacion/) · [Preguntas frecuentes](https://www.upq.mx/storage/pdfs/1722639662_07%20Preguntas%20frecuentes.pdf) |
| horarios | [Convocatoria de reinscripción SD2026 (carga académica)](https://www.upq.mx/storage/pdfs/1786375800_Convocatoria%20Reinscripcio%CC%81n_%20SD2026.pdf) · [Servicios Estudiantiles (rutas de transporte)](https://www.upq.mx/ServiciosEstudiantiles/) |
| calendario_escolar | [Calendario escolar sep 2026 – ago 2027](https://www.upq.mx/storage/pdfs/1786047122_UPQ_Calendario%20Escolar_SEP26-AGO27_001.pdf) |
| servicio_social | [Preguntas frecuentes](https://www.upq.mx/storage/pdfs/1722639662_07%20Preguntas%20frecuentes.pdf) · [Convocatoria de titulación](https://www.upq.mx/storage/pdfs/1791843421_UPQ-DSE-FO-001-CONVOCATORIA%20DE%20TITULACIO%CC%81N-LICENCIATURA%20-%20OCTUBRE%202026%20(1).pdf) |
| estadias | [Ingeniería Mecatrónica](https://www.upq.mx/carreras/informes/ingenieria-mecatronica&1) · [Directorio](https://www.upq.mx/Institucion/Directorio/) |
| titulacion | [Convocatoria de titulación oct. 2026](https://www.upq.mx/storage/pdfs/1791843421_UPQ-DSE-FO-001-CONVOCATORIA%20DE%20TITULACIO%CC%81N-LICENCIATURA%20-%20OCTUBRE%202026%20(1).pdf) |
| tramites_constancias | [Comprobantes de estudio](https://www.upq.mx/storage/pdfs/1762887374_061025_SE_Procedimiento%20de%20Kardex-Comprobante%20de%20Estudio%20(1).pdf) · [Preguntas frecuentes](https://www.upq.mx/storage/pdfs/1722639662_07%20Preguntas%20frecuentes.pdf) |

> Notas: en la fecha de consulta no había una convocatoria de admisión de licenciatura publicada, por eso `admision` remite a la sección de convocatorias y al correo de captación. Los horarios de atención de oficinas tampoco están publicados; `horarios` remite al SII y al teléfono general.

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
5. Entrena **SVM lineal** y **Regresión logística** con el mismo split.
6. Evalúa cada modelo: precisión, recall, F1, matriz de confusión, validación cruzada de 5 particiones y análisis de errores.
7. Elige el modelo con mayor F1 macro y calcula el umbral de confianza recomendado.
8. Reentrena con todo el corpus y guarda `models/modelo.pkl` y `models/vectorizador.pkl`.

También se puede ejecutar sin abrir Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/entrenamiento.ipynb
```

---

## 4. Levantar la interfaz

```bash
streamlit run app.py
```

Se abre en el navegador en http://localhost:8501.

- Escribe una pregunta o elige una de las sugerencias.
- **Umbral de confianza** (barra lateral): si la confianza del modelo es menor, el bot responde con el mensaje de respaldo. Su valor inicial es el umbral que recomendó el notebook.
- **Mostrar intención y confianza**: muestra debajo de cada respuesta la intención detectada y su probabilidad (útil para la revisión).
- **Nueva conversación**: borra el historial.

---

## 5. Cómo funciona

```
Pregunta del alumno
      │
      ▼
limpiar_texto()          "¿Cuánto cuesta?" → "cuanto cuesta"
      │
      ▼
TF-IDF (vectorizador.pkl) frase → vector de pesos por fragmento de 2-5 letras
      │
      ▼
Clasificador (modelo.pkl) probabilidad de cada intención
      │
      ▼
¿confianza ≥ umbral? ── sí ──► respuesta oficial de la intención
      │
      no
      ▼
mensaje de respaldo (fallback)
```

- **TF-IDF** da más peso a los términos que distinguen una intención (*beca*, *kardex*, *estadía*) y menos a los que aparecen en todas las frases (*que*, *la*, *de*).
- Se usan **fragmentos de caracteres** en lugar de palabras completas: “titulo”, “titularme” y “titulación” comparten el fragmento `titul`, así el modelo reconoce variantes y errores de dedo. Esto subió el F1 de validación cruzada de 0.72 a 0.81.
- **Limpieza compartida:** `app.py` y el notebook usan la misma función `limpiar_texto`; el notebook la importa directamente de `app.py`. Así el texto se procesa igual al entrenar y al predecir.

### Resultados

Corpus de 300 frases, test de 60 frases (20 %), validación cruzada de 5 particiones sobre train.

| Modelo | Accuracy | Precisión (macro) | Recall (macro) | F1 (macro) | F1 validación cruzada |
|---|---|---|---|---|---|
| **SVM lineal** (calibrado) | 0.783 | 0.833 | 0.783 | **0.775** | 0.796 ± 0.035 |
| Regresión logística | 0.767 | 0.830 | 0.767 | 0.760 | 0.812 ± 0.043 |

**Modelo elegido: SVM lineal.** Tuvo el mejor F1 macro en test; en validación cruzada ambos quedan empatados dentro de su desviación estándar. El SVM maximiza el margen entre clases, lo que funciona bien con vectores TF-IDF de muchas dimensiones (~3,700) y pocos ejemplos por intención. Se calibra con `CalibratedClassifierCV` para obtener probabilidades y aplicar el umbral.

**Umbral de confianza:** 0.40. Con ese valor pasa el 96 % de las respuestas correctas de test y el 70 % de las preguntas fuera de tema se van al fallback.

**Principal fuente de error:** palabras genéricas como “upq” o “universidad”, que aparecen sobre todo en `ubicacion` y `contacto` y “jalan” otras preguntas hacia esas intenciones. El análisis completo está en la sección 6.3 del notebook.

---

## Restricciones

- Sin APIs comerciales ni servicios en la nube (Dialogflow, Botpress, etc.).
- Las respuestas son informativas; la información oficial está en [upq.mx](https://www.upq.mx).
