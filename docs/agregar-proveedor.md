# Agregar un proveedor

1. Crea `src/arena/providers/<nombre>.py` con una clase que cumpla `Provider`
   (`providers/base.py`): atributo `name`, `source_for(model)` y
   `async generate(request) -> ProviderResponse`.
2. Traduce los tipos neutrales (`UserMessage`, `AssistantMessage`, `ToolResultsMessage`) al
   formato nativo. Si el proveedor exige devolver algo opaco en el turno siguiente (firmas de
   razonamiento), guárdalo en `AssistantMessage.native` y reenvíalo solo cuando
   `message.provider == name`.
3. Usa streaming. Marca `t_first_token` en el primer delta de texto visible o de tool call.
4. Normaliza `Usage` con la semántica de `docs/decisiones.md` (entrada sin caché, salida con
   razonamiento, `reported=False` si no llegó usage).
5. Mapea errores a `ProviderError` (`rate_limit`, `auth`, `bad_request`, `server`, `network`,
   `bad_response`) y marca `retryable` solo para 429, 5xx y red. No reintentes tras recibir salida.
6. `source`: `live:<proveedor>:<modelo>` si es pago, `ollama:<modelo>` si es local.
7. Agrega el modelo a `src/arena/data/pricing.toml` con `source`, `checked` y `verified`.
8. Regístralo en `providers/registry.py` (`build_provider`) y, si es pago, en `PAID_PROVIDERS`.
9. Tests con un servidor falso (`httpx.MockTransport`) que sirva el streaming real del
   proveedor: texto, tool calls repartidas en fragmentos, usage, errores HTTP, stream cortado.
   Ejemplos: `tests/test_deepseek_vertex.py`, `tests/test_gemini.py`, `tests/test_ollama.py`.
