# Checklist de entregables: Chatbot UPQ (Tarea Especial 2/2)

**Entrega:** martes 1 de diciembre, 11:00 a.m. (liga de GitHub/GitLab por Classroom)
**Revisión presencial:** jueves 3 y viernes 4 de diciembre

## Pasos (en orden)

- [x] **Paso 1. Entorno:** entorno virtual + `requirements.txt`
- [x] **Paso 2. Corpus (15%):** 12 intenciones x 25 variantes = 300 filas en `data/corpus_upq.csv`, con respuesta oficial de upq.mx (fuentes en el README). **Revisar en equipo** que las variantes y respuestas estén bien.
- [x] **Paso 3. Notebook, carga y limpieza:** `notebooks/entrenamiento.ipynb`
- [x] **Paso 4. TF-IDF:** fragmentos de caracteres (2-5), ajustado solo con train
- [x] **Paso 5. Dos algoritmos (35%):** SVM lineal y Regresión logística, mismo split y misma evaluación
- [x] **Paso 6. Evaluación (20%):** métricas, matrices de confusión, validación cruzada, análisis de errores y justificación (secciones 6 y 7 del notebook)
- [x] **Paso 7. Guardar:** `models/modelo.pkl` y `models/vectorizador.pkl`
- [x] **Paso 8. Interfaz (20%):** `app.py` con chat, umbral de confianza y fallback
- [ ] **Paso 9. Documentación:** README listo. **Falta:** poner nombres y usuarios de los integrantes
- [ ] **Paso 10. Repositorio:** subir a GitHub/GitLab, verificar permisos de lectura, mencionar a los integrantes
- [ ] **Paso 11. Defensa (10%):** preparar la explicación de por qué elegimos el algoritmo y cómo funciona TF-IDF (secciones 4, 5 y 7 del notebook)

## Ideas para subir la calificación (opcional)

- Agregar la intención `saludo_despedida` (“hola”, “gracias”, “adiós”).
- Agregar variantes que mencionen “upq” o “universidad” en todas las intenciones (es la principal fuente de error; ver sección 6.3 del notebook).
- Más variantes para `costos`, la intención más débil.

## Notas

- Prohibido: APIs comerciales o servicios en la nube (Botpress, Dialogflow, etc.). Todo se ejecuta local.
- Desempate del concurso: limpieza y documentación del código en el repositorio.
- Las respuestas se consultaron el 19 de noviembre de 2026. Si la UPQ publica nuevas convocatorias antes de la entrega, actualizar las respuestas y reentrenar.

## Reparto del corpus

| Responsable | Archivo | Intenciones |
|---|---|---|
| Persona A | `data/corpus_persona_a.csv` | `carreras`, `admision`, `costos`, `becas` |
| Persona B | `data/corpus_persona_b.csv` | `ubicacion`, `contacto`, `horarios`, `calendario_escolar` |
| Persona C | `data/corpus_persona_c.csv` | `servicio_social`, `estadias`, `titulacion`, `tramites_constancias` |

Los tres archivos se unen en `data/corpus_upq.csv` (comando en el README).
