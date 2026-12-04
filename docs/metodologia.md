# Metodología: puntaje, juez y aprendizaje

## Puntaje por tarea

1. Checks deterministas primero (18 tipos: JSON Schema, campos, hechos, estado final del
   entorno simulado, tools llamadas, longitud, viñetas, idioma, etc.).
2. Si algún check falla, no se gasta juez.
3. Juez solo si la tarea tiene rúbrica (no hay verdad programable para tono o fidelidad).
4. `final = 0.7 · checks + 0.3 · juez` cuando hay ambos; solo checks o solo juez si falta uno.
   Pesos fijos en el manifiesto, nunca ajustados después de ver resultados.
5. Aprobada si `final >= 0.7` y la corrida terminó `ok`.

## Control de sesgo del juez

- **Otra familia.** Nunca juzga un modelo de la misma familia base. La familia sale de la
  arquitectura, no de la marca: `deepseek-r1:8b` es Qwen3 (`details.family` de Ollama), así que
  la juzga `llama3.2:3b`, no `qwen3:4b`. Pagos: candidato Claude → juez Gemini Flash-Lite;
  candidato Gemini o DeepSeek → juez Claude Haiku 5.5.
- **Orden aleatorio.** En pares se corre A/B y B/A con semilla; si el veredicto cambia con el
  orden, cuenta como empate y suma a la tasa de inconsistencia posicional (se publica).
- **Rúbrica fija**, salida JSON con la razón antes del puntaje.
- **Etiquetas humanas a ciegas** (`arena label`): muestra estratificada; el etiquetador nunca ve
  el puntaje del juez. Se reporta acuerdo y kappa de Cohen con IC bootstrap. Si kappa < 0,6,
  el juez se marca "no confiable". Sin etiquetas, `judge_agreement.json` dice
  `pending_labels`: no se inventa ningún kappa.
- **Longitud y autopreferencia.** Correlación de Spearman puntaje-longitud y, opcionalmente,
  una corrida con juez de la misma familia para medir cuánto se infla.

## Bucle de aprendizaje (inspirado en ACE, arxiv 2510.04618)

1. Marcas: de checks fallidos en `dev` (automáticas) o de una persona.
2. El Reflector propone 1-3 reglas de hasta 200 caracteres, con evidencia (ids de traza).
   Rechaza tareas `test`: nunca las ve.
3. El Curador deduplica (similitud léxica), descarta contradicciones y limita a 20 reglas.
4. Una persona aprueba (`arena ace approve ID --by NOMBRE`). Nada entra al prompt solo.
5. Antes/después solo en `test`, con IC bootstrap pareado, tareas arregladas y rotas, y costo
   extra estimado. Con pocas tareas el IC es ancho: si cruza 0, se muestra "no concluyente".
6. Contadores ayudó/dañó por regla; las que dañan se proponen para retiro.

La demo evalúa reglas **propuestas** antes de la aprobación humana y lo dice en
`ace.json` (`rules_status_note`). No es una reproducción del paper: es una implementación
propia y mínima.

## Reproducibilidad

`arena eval --record C` graba candidatos y juez. `arena verify --eval DIR --cassette C` rehace
la evaluación sin red y compara el leaderboard bit a bit (excepto fecha de generación y
latencias de reloj). Los ids de corrida son un hash de (evaluación, tarea, modelo).
