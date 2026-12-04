# Costos

Precios en `src/arena/data/pricing.toml` (USD por 1M de tokens), cada uno con fuente, fecha
de consulta (2026-12-03) y `verified`. Las trazas guardan el costo al cerrar cada paso.

| Modelo | Entrada | Salida | Verificado |
|---|---|---|---|
| claude-haiku-5-5 | 0,10 | 0,50 | sí (≤100K tokens de prompt) |
| claude-sonnet-5-5 | 2,00 | 10,00 | sí |
| claude-opus-5-5 | 4,00 | 20,00 | sí |
| gemini-3.5-flash-lite | 0,30 | 2,50 | no: precio de la Gemini API como proxy de Vertex |
| gemini-3.8-flash | 0,75 (1,50 desde 2027-01-01) | 3,75 (7,50) | no |
| gemini-3.1-pro-preview | 2,00 | 12,00 | no |
| deepseek-v4.1-flash-maas | 0,30 | 1,20 | no: agregador de terceros |
| ollama/* | 0 | 0 | local |

Para Ollama, el leaderboard muestra además el costo "equivalente si fuera Claude Haiku 5.5",
rotulado como estimación.

## Estimación de una corrida completa (cálculo propio, del plan)

100 tareas, 1 muestra, 7 candidatos pagos, sin caché: ≈ 4,4 USD en candidatos + ≈ 1 USD de
juez + ≈ 0,5 USD de ACE ≈ 5,5 USD; con margen x1,5, ≈ 8 USD. Modo barato (sin Opus ni Pro):
≈ 1,2 USD. **No se ha ejecutado: requiere OK de gasto.**

## Pendiente de verificar

- Precio de Gemini y DeepSeek en la tabla oficial de Vertex (no legible el 2026-12-03).
- Soporte de tool calling de DeepSeek V4.1 Flash en MaaS y `stream_options.include_usage`.
- Si Vertex MaaS exige reenviar `reasoning_content` (opción `send_reasoning_back`, apagada).
