# Decisiones de diseño

Registro corto, estilo ADR. Fecha de todas: 2026-12-03, salvo que se indique.

## 1. Capa de proveedores propia, sin LiteLLM

**Contexto.** Las trazas son el producto: hace falta normalizar tokens por tipo (entrada sin
caché, caché leída y escrita, salida, razonamiento), primer token y tool calls. Una capa
"compatible OpenAI" aplana esas diferencias. Además LiteLLM tuvo dos compromisos de su
cadena de publicación en 2026 (versiones 1.82.7/1.82.8 en PyPI el 2026-03-24 y ruedas
1.107.0 de PyPI y Docker el 2026-10-21; fuentes en el plan del proyecto).

**Decisión.** Un adaptador fino por proveedor sobre el SDK oficial o HTTP: `anthropic`,
`google-genai`, `httpx` para DeepSeek en Vertex MaaS y para Ollama. Si alguna vez se
agrega LiteLLM, será un extra opcional con versión y hash fijados.

**Consecuencia.** Más código propio (≈ 200 líneas por adaptador) a cambio de control total
de la normalización y menos superficie de supply chain.

## 2. Semántica de `Usage`

- `tokens_in` = entrada sin caché. Gemini y DeepSeek reportan el prompt con caché incluida:
  el adaptador la resta. Ojo: `gen_ai.usage.input_tokens` de OpenTelemetry sí la incluye.
- `tokens_out` = toda la salida facturada, razonamiento incluido. `tokens_reasoning` es la
  parte de razonamiento si el proveedor la separa (Gemini, DeepSeek); Claude y Ollama no.
- `reported=False` cuando el proveedor no mandó usage: el costo queda desconocido (`None`),
  nunca un 0 engañoso.

## 3. Primer token (TTFT)

Primer delta de texto visible o de tool call. El razonamiento no cuenta: así se ve el costo
real de esperar a un modelo que piensa. Claude usa `eager_input_streaming` para que los
argumentos de las tools lleguen en streaming como en los otros proveedores.

## 4. Reintentos

Solo antes de recibir salida. Si el stream se corta después del primer fragmento, el error
no se reintenta: reintentar duplicaría tokens cobrados y falsearía el TTFT.

## 5. `source` obligatorio en cada traza

`ollama:<modelo>`, `synthetic` o `live:<proveedor>:<modelo>`. El replay conserva el origen
de la grabación. La plataforma del portafolio muestra Claude y Gemini como "pendiente de
corrida real" hasta que existan trazas `live:*`.

## 6. Cassettes en el nivel neutral

Se graba lo normalizado (texto, tool calls, usage, tiempos relativos, `source`), no la
petición HTTP. No hay cabeceras ni claves que limpiar y el replay es independiente del SDK.
La clave es el hash de la petición neutral, que excluye la parte nativa (bloques thinking,
thought signatures).

## 7. Variantes del mismo modelo como candidatos

`ollama/qwen3:4b?temperature=0.7&think=false&label=ace`. Cada variante es una fila del
leaderboard; `source` sigue siendo `ollama:qwen3:4b`. Sirve para comparar configuraciones
(prompt base vs reglas ACE, temperatura, con y sin thinking) sin gastar.

## 8. UI con FastAPI + HTMX + SSE

Streamlit y Gradio salen rápido pero se ven genéricos y pelean con el streaming paralelo de
tres columnas. HTMX + SSE da columnas que se llenan en vivo sin build de React, y la misma
salida alimenta el sitio estático.

## 9. Entorno Python fuera de carpetas sincronizadas (2026-12-04)

El repo vive en una carpeta que Google Drive sincroniza. El entorno va en
`UV_PROJECT_ENVIRONMENT=C:\Users\USUARIO\.venvs\agent-arena` para no subir miles de archivos.
