# Demo local en vivo ($0)

Un comando levanta la UI con corridas reales grabadas con Ollama. No llama a ninguna API paga y
no necesita claves ni red.

```powershell
make demo
```

Abre <http://127.0.0.1:8000>. Para detener: `Ctrl+C` en la terminal.

Requisitos: Python 3.12, [uv](https://docs.astral.sh/uv/) y `make` (en Windows viene con Git
Bash). La primera vez `uv` instala las dependencias. Si el repo está en una carpeta sincronizada
(Drive, OneDrive), pon el entorno fuera: `UV_PROJECT_ENVIRONMENT=<ruta fuera> make demo`.

Sin `make`, el comando equivalente es:

```powershell
uv run arena web --store runs/web --cassette cassettes/demo.json --leaderboard demo/export/leaderboard.json --ace demo/export/ace.json --mode replay
```

Con `ARENA_REPLAY_SPEED=40` en el entorno, el replay va 40 veces más rápido (así lo usa `make demo`).

## Guion para mostrarla (3 minutos)

1. **Nueva corrida.** El formulario ya trae los modelos grabados (`ollama/qwen3:4b`,
   `ollama/llama3.2:3b`, `ollama/deepseek-r1:8b`) y el modo Replay. Elige la tarea "reservas-001" y
   botón "Correr lado a lado".
2. **Comparador.** Las tres columnas se llenan paso a paso: tool calls, tokens, costo, TTFT y
   latencia. La primera llamada a `crear_reserva` falla a propósito. Punto a mostrar: qwen
   reintenta y confirma con el id real; los otros dos no.
3. **Traza.** "Ver traza completa" en una columna: cada llamada al modelo, los argumentos de cada
   tool y su resultado.
4. **Leaderboard.** Menú "Leaderboard": puntaje con intervalo de confianza, familia de cada
   modelo y su juez (siempre de otra familia). Claude, Gemini y DeepSeek MaaS dicen
   "pendiente de corrida real".
5. **Aprendizaje (ACE).** Menú "Aprendizaje": reglas propuestas desde fallos en `dev`, antes y
   después medido en `test`, con la nota de que no tienen aprobación humana y, si corresponde,
   "no concluyente".

## Variantes

| Comando | Qué hace |
|---|---|
| `make demo` | UI en replay ×40 con la corrida grabada (recomendado para mostrar) |
| `make demo SPEED=1` | Replay con los tiempos reales grabados (minutos por tarea en CPU) |
| `make demo-ollama` | UI que corre los modelos locales en vivo (requiere Ollama y los 3 modelos) |
| `make demo-docker` | Lo mismo que `make demo` dentro de Docker (`docker compose`) |
| `make record` | Regraba la demo completa con Ollama (`arena demo record`, varias horas en CPU) |
| `make video` | Regenera `docs/media/demo.{mp4,gif}` y las capturas con Playwright |

`make demo-docker` necesita el daemon de Docker en marcha (en Windows, Docker Desktop abierto; si
no, falla con `failed to connect to the docker API`). La primera vez descarga `python:3.12-slim` y
`uv`; la imagen pesa unos 470 MB. Abre <http://127.0.0.1:8000> igual que `make demo`.

## Detener y limpiar

- `Ctrl+C` detiene la UI (`make demo` o `make demo-ollama`).
- `docker compose -f infra/docker-compose.yml down` detiene la versión Docker; con `-v` borra
  también los volúmenes de trazas y de modelos.
- Las trazas de la UI quedan en `runs/web/` (ignorado por git); se pueden borrar sin riesgo.
