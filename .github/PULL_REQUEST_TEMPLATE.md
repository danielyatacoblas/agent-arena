## Qué cambia

## Cómo se probó

- [ ] `uv run ruff check .` y `uv run ruff format --check .`
- [ ] `uv run pyright`
- [ ] `uv run pytest` (sin red, sin llamadas pagas)

## Honestidad y seguridad

- [ ] Sin secretos en código, cassettes ni fixtures
- [ ] Las trazas nuevas llevan `source` correcto
- [ ] Si toca precios: `pricing.toml` con fuente y fecha
