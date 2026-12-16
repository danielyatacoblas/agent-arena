# Changelog

Formato: [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/). Versionado semántico.

## [0.1.1] - 2026-12-15

### Agregado
- Video de demo en inglés con barra fija (laptop solo CPU, modelos locales, $0), tarjetas de
  inicio (problema y solución) y de cierre (arquitectura y repo), y aviso de replay en cada corrida.
- `docs/showcase.png` de 4736 px con tres paneles iguales y capturas en mayor resolución.

### Cambiado
- CI corre en `main`, `staging` y `develop`, en pull requests y a pedido (`workflow_dispatch`).
- README: sin enlaces pendientes a la plataforma e insignia de cobertura al día.

### Corregido
- En replay, el formulario propone los modelos grabados en el cassette y no modelos pagos sin correr.
- `arena verify` ya no falla al verificar con una versión nueva lo grabado con una anterior.

## [0.1.0] - 2026-12-04

### Agregado
- Capa de proveedores propia: Claude (SDK `anthropic`), Gemini en Vertex (`google-genai`),
  DeepSeek en Vertex MaaS (Chat Completions por `httpx`) y Ollama local, con streaming, TTFT,
  tokens normalizados por tipo y errores normalizados. Variantes de configuración del mismo
  modelo (`ollama/<m>?temperature=..&think=..&label=..`).
- Cassettes: grabar y reproducir sin red, con tiempos; `source` y `replayed` en cada traza.
- Bucle de agente con tools simuladas y fallos inyectados; entornos `reservas`, `inventario`,
  `tickets`.
- 100 tareas en 4 suites (agente, extracción, RAG, instrucciones), 18 tipos de check, BM25 propio.
- Juez LLM de otra familia base, pares en orden A/B y B/A, auditoría con kappa e IC bootstrap,
  etiquetado humano a ciegas.
- Bucle de aprendizaje estilo ACE con aprobación humana y antes/después en `test`.
- Leaderboard (JSON, CSV, Markdown, HTML), `arena verify`, `arena demo record` y `demo export`.
- UI local FastAPI + HTMX + SSE con topes de gasto para modo `live`.
- CI de GitHub Actions solo con mocks y `gitleaks`.
- `make demo`: UI en replay x40 de las corridas reales grabadas, sin red ni gasto (`docs/LOCAL-DEMO.md`).

### Corregido
- `arena demo record`: el Reflector por defecto pasa a `llama3.2:3b` (`qwen3:4b` con `think=false`
  razonaba en texto y agotaba `max_tokens` sin devolver JSON); se detiene si no hay reglas
  propuestas y admite `--from-step` para retomar.
- Las reglas guardan el `source` del Reflector y el reporte ACE lo muestra.
- En replay, la UI muestra el total grabado y no el reloj acelerado.
