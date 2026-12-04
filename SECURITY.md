# Seguridad

## Reportar una vulnerabilidad

No abras un issue público. Usa el reporte privado de GitHub
(pestaña **Security → Report a vulnerability**) del repositorio. Respondo en un plazo
razonable y acordamos la divulgación.

## Claves y credenciales

- Nunca van en el repositorio, en cassettes ni en trazas. `.gitignore` excluye `.env`,
  `*credentials*.json` y cuentas de servicio; CI corre `gitleaks` en cada push y PR.
- Claude: `ant auth login` o `ANTHROPIC_API_KEY` en el entorno. Vertex AI (Gemini y
  DeepSeek MaaS): Application Default Credentials. Arena no lee ni guarda esas claves:
  las resuelven los SDK.
- Las cassettes se graban en el nivel neutral (texto, tool calls, tokens, tiempos). No
  guardan peticiones HTTP, cabeceras ni claves. Aun así, revísalas antes de publicarlas:
  pueden contener lo que el modelo respondió.
- Nunca se usa la API hospedada de DeepSeek; DeepSeek solo vía Vertex AI MaaS u Ollama local.

## Gasto

- Ninguna llamada paga sin confirmación explícita (`--yes`). El modo por defecto de la
  demo es replay (sin red). El modo `live` de la UI tiene topes en la aplicación (gasto
  diario, modelos baratos, límite de pasos y de entrada, límite por IP, interruptor de
  apagado). Un presupuesto de la nube solo avisa; no corta el gasto.

## Cadena de suministro

- Dependencias fijadas con hashes en `uv.lock`; `uv sync --locked` en CI; Dependabot semanal.
- Capa de proveedores propia: no depende de LiteLLM, que tuvo dos compromisos de su cadena
  de publicación en 2026 (ver `docs/decisiones.md`).
- Publicación a PyPI prevista con Trusted Publishing (sin tokens de larga vida).
