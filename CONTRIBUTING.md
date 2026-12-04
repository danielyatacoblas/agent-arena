# Contribuir

Gracias por el interés. Reglas cortas:

1. Abre un issue antes de un cambio grande.
2. Entorno: `uv sync`. Si el proyecto vive en una carpeta sincronizada (Drive, OneDrive),
   pon el entorno fuera: `UV_PROJECT_ENVIRONMENT=<ruta fuera de la carpeta> uv sync`.
3. Antes del PR, todo en verde:
   - `uv run ruff check .` y `uv run ruff format --check .`
   - `uv run pyright`
   - `uv run pytest`
4. Los tests no pueden llamar a la red: `tests/conftest.py` bloquea toda conexión fuera de
   localhost. Prueba proveedores con `MockTransport`, cassettes o `ScriptedProvider`.
5. Honestidad de datos: toda traza lleva `source` (`ollama:<modelo>`, `synthetic` o
   `live:<proveedor>:<modelo>`). No presentes salidas sintéticas o de otro modelo como si
   fueran de Claude o Gemini.
6. Nada de secretos en commits, cassettes ni fixtures.
7. Un proveedor nuevo: implementa `Provider` (`providers/base.py`), normaliza `Usage` con la
   misma semántica (entrada sin caché, salida con razonamiento) y agrega tests con un
   servidor falso de streaming. Guía: `docs/agregar-proveedor.md`.

Al contribuir aceptas licenciar tu aporte bajo Apache-2.0 y seguir el
[código de conducta](CODE_OF_CONDUCT.md).
