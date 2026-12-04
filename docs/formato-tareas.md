# Formato de tareas

Una suite es un YAML en `datasets/suites/<suite>.yaml`:

```yaml
suite: extraccion
tasks:
  - id: extraccion-001
    split: dev            # dev | test
    env: none             # none | reservas | inventario | tickets
    system: Devuelve solo JSON válido.
    prompt: "Extrae nombre y monto de: ..."
    expected: {nombre: "Ana Torres", monto: 120.5}
    checks:
      - type: json_schema
        params: {schema: {type: object, required: [nombre, monto]}}
      - type: field_equals
        params: {path: monto}        # sin value: compara con expected.monto
    rubric: null                     # texto de rúbrica => pasa por el juez
    faults: {crear_reserva: [1]}     # fallos inyectados (solo tareas de agente)
    retrieval: {k: 3}                # solo RAG: el runner recupera y agrega fuentes
```

- El hash de cada suite (`sha256` del contenido canónico) va en el manifiesto de la
  evaluación: si la suite cambia, `arena verify` lo detecta.
- Tipos de check: `json_valid`, `json_schema`, `field_equals`, `contains`, `not_contains`,
  `fact`, `regex`, `max_chars`, `min_chars`, `max_words`, `min_words`, `bullet_count`,
  `no_forbidden_words`, `starts_with`, `language_es`, `env_state`, `tool_called`, `status_ok`.
- Un check que falla por error interno cuenta como no aprobado; nunca rompe la corrida.
- Entornos simulados: estado en memoria, ids correlativos y fallos inyectados deterministas.
  Para crear uno, copia `src/arena/agent/simenv/reservas.py` y regístralo en `ENVIRONMENTS`.
- Corpus RAG: `datasets/corpus/` (documentos ficticios, CC0). El recuperador por defecto es
  BM25 propio; otro motor entra por el entry point `arena.retrievers`.
