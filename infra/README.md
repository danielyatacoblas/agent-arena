# Infrastructure

| File | What it is | Status |
|---|---|---|
| `Dockerfile` | Web UI image, replay mode by default, unprivileged user, locked deps | Used locally |
| `docker-compose.yml` | UI + optional local Ollama (`--profile ollama`) | Used locally |
| `cloudrun/service.yaml` | Cloud Run service, scale to zero, 1 instance max, replay only | Template, **not applied** |
| `terraform/main.tf` | Artifact Registry + Cloud Run + budget alert | Template, **not applied** |

```mermaid
flowchart LR
  subgraph Local["Your machine ($0)"]
    UI[arena web<br/>FastAPI + HTMX + SSE] -->|ollama mode| OL[Ollama<br/>qwen3 / llama3.2 / deepseek-r1]
    UI -->|replay mode| CAS[(cassettes/*.json)]
    UI --> TR[(traces: JSONL + SQLite)]
  end
  subgraph Cloud["Optional public demo (template)"]
    CR[Cloud Run<br/>min 0 / max 1] --> CAS2[(baked-in cassettes)]
    BUD[Budget alert 50% / 90%] -.-> CR
  end
  subgraph Platform["Portfolio platform"]
    V[Vercel static site] -->|reads| EXP[(demo/export/*.json)]
  end
```

The public demo is **replay only**: no provider keys in the image, `ARENA_KILL=1` forces replay
even if live mode were enabled by mistake, and the app enforces its own spend caps (a GCP budget
only alerts). Running the demo costs $0; the portfolio platform consumes `demo/export/` as static
files.
