# Checklist de entregables: Chatbot UPQ (Tarea Especial 2/2)

**Entrega:** martes 1 de diciembre, 11:00 a.m. (liga de GitHub/GitLab por Classroom)
**Revisión presencial:** jueves 3 y viernes 4 de diciembre

## Pasos (en orden)

- [x] **Paso 1. Entorno:** entorno virtual + `requirements.txt`
- [x] **Paso 2. Corpus (15%):** 29 intenciones x 30 variantes = 870 filas en `data/corpus_upq.csv` (incluye reinscripción, recursamiento, ETC, reprobar, bajas, credencial, pagos, contraseñas, posgrado, estacionamiento, `mas_detalles` y `autoridades`), con respuesta oficial de la UPQ y costos del portal de transparencia. Además, base de conocimiento con 66 fragmentos oficiales y 221 preguntas fuera de tema (`data/fuera_de_tema.csv`) para la clase de rechazo. **Revisar en equipo** que las variantes y respuestas estén bien.
- [x] **Paso 3. Notebook, carga y limpieza:** `notebooks/entrenamiento.ipynb`
- [x] **Paso 4. TF-IDF:** fragmentos de caracteres (2-5), ajustado solo con train
- [x] **Paso 5. Algoritmos (35%):** 4 algoritmos (SVM lineal, Regresión logística, Naive Bayes, KNN) con `GridSearchCV`, mismo split y misma evaluación
- [x] **Paso 6. Evaluación (20%):** métricas, matrices de confusión, validación cruzada, análisis de errores y justificación (secciones 6 y 7 del notebook) + evaluación del buscador KNN (sección 9)
- [x] **Paso 7. Guardar:** `models/modelo.pkl`, `models/vectorizador.pkl` y `models/buscador.pkl`
- [x] **Paso 8. Interfaz (20%):** `app.py` en **Gradio** (como pide el PDF) con chat, umbral de confianza, búsqueda en documentos y fallback. Extra: `app_web.py` con diseño propio
- [ ] **Paso 9. Documentación:** README listo. **Falta:** poner nombres y usuarios de los integrantes
- [ ] **Paso 10. Repositorio:** subir a GitHub/GitLab, verificar permisos de lectura, mencionar a los integrantes
- [ ] **Paso 11. Defensa (10%):** estudiar `docs/defensa.md` (guion, demo, conceptos y preguntas probables) y practicar la demo

## Ideas para mejorar (opcional)

- Más variantes cortas de `saludo` y `despedida`, y frases que contrasten ETC con recursamiento (principales confusiones, ver sección 6.3 del notebook).
- Conseguir el Reglamento de Estudios y el costo oficial de recursamiento/ETC (no están publicados en línea).
- Que alguien ajeno escriba preguntas nuevas para evaluar el buscador sin sesgo (sección 9.1).

## Notas

- Prohibido: APIs comerciales o servicios en la nube (Botpress, Dialogflow, etc.). Todo se ejecuta local.
- Desempate del concurso: limpieza y documentación del código en el repositorio.
- La información se consultó el 19 y 26 de noviembre de 2026. Si la UPQ publica nuevas convocatorias antes de la entrega, actualizar respuestas/fragmentos y reentrenar.

## Reparto del corpus

| Responsable | Archivo | Intenciones |
|---|---|---|
| Persona A | `data/corpus_persona_a.csv` | `carreras`, `admision`, `costos`, `becas`, `saludo`, `despedida` |
| Persona B | `data/corpus_persona_b.csv` | `ubicacion`, `contacto`, `horarios`, `calendario_escolar`, `transporte` |
| Persona C | `data/corpus_persona_c.csv` | `servicio_social`, `estadias`, `titulacion`, `tramites_constancias`, `facturacion` |

Los tres archivos se unen en `data/corpus_upq.csv` (comando en el README).
