# Arquitectura ampliada

## Flujo de una corrida

```mermaid
sequenceDiagram
  participant U as CLI / UI
  participant L as Bucle de agente
  participant P as Proveedor
  participant E as Entorno simulado
  participant S as TraceStore
  U->>L: tarea + modelo (+ playbook)
  loop hasta respuesta final o max_steps
    L->>P: GenerateRequest (system, mensajes, tools)
    P-->>L: ProviderResponse (texto, tool calls, usage, tiempos, source)
    L->>E: ejecutar tool calls (validación + fallos inyectados)
    E-->>L: resultados (JSON) o error
    L-->>U: StepTrace (on_step: SSE en la UI)
  end
  L->>S: RunTrace (JSONL + SQLite)
```

## Contratos

- `providers/base.py`: tipos neutrales (`UserMessage`, `AssistantMessage`, `ToolResultsMessage`,
  `ToolSpec`, `Usage`, `ProviderResponse`) y el protocolo `Provider`. `AssistantMessage.native`
  guarda lo opaco que el proveedor exige devolver (bloques thinking firmados de Claude, thought
  signatures de Gemini, `reasoning_content` de DeepSeek).
- `trace/schema.py`: `StepTrace` (una llamada al modelo) y `RunTrace` (una corrida), con
  `source`, `replayed`, tokens por tipo, costo fijado al cerrar el paso y hash de la petición.
- `evals/models.py`: `EvalTask`, `CheckSpec`, `TaskScore`, `JudgeVerdict`, `PairwiseVerdict`,
  `EvalManifest`, `EvalReport`, `HumanLabel`, `JudgeAgreement`.
- `learn/models.py`: `FeedbackMark`, `Rule`, `Playbook`, `AceReport`.

## Modos de corrida

| Modo | Proveedor | Red | Costo | `source` |
|---|---|---|---|---|
| `fake` | Guionado o sintético | no | 0 | `synthetic` |
| `ollama` | Ollama local | localhost | 0 | `ollama:<modelo>` |
| `replay` | Cassette | no | 0 | el de la grabación (`replayed=true`) |
| `live` | Claude, Gemini, DeepSeek MaaS | sí | pago, requiere `--yes` | `live:<proveedor>:<modelo>` |

## Reproducibilidad

1. `--record` envuelve candidatos y juez con `RecordingProvider`.
2. La clave del cassette es el hash de la petición neutral (sin la parte nativa).
3. `ReplayProvider` comparte la posición de lectura entre candidatos y juez y prueba todos los
   nombres de proveedor grabados para el modelo.
4. Los ids de corrida son un hash de (evaluación, tarea, modelo): el replay los reproduce.
5. `arena verify` rehace la evaluación y compara el leaderboard sin `generated_at` ni latencias
   de reloj. Si una suite cambió, su hash lo delata.

## Integraciones opcionales (v0.2)

Por extras, sin acoplar: leer un `agent.yaml` de Agent Forge; recuperador de ragmark por el
entry point `arena.retrievers`; conversaciones de Bot Gateway como dataset; OTLP a Langfuse;
logs de Inspect AI.
