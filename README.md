<div align="center">

# Agent Arena

**Same task, same tools, many models side by side: measure LLM agents with step traces, honest evals and human-approved learning.**

[![CI](https://github.com/danielyatacoblas/agent-arena/actions/workflows/ci.yml/badge.svg)](https://github.com/danielyatacoblas/agent-arena/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/danielyatacoblas/agent-arena?include_prereleases&label=release)](https://github.com/danielyatacoblas/agent-arena/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI + HTMX](https://img.shields.io/badge/UI-FastAPI%20%2B%20HTMX-009688)
![Coverage 95%](https://img.shields.io/badge/coverage-95%25-brightgreen)
![Demo cost $0](https://img.shields.io/badge/demo%20cost-%240-black)

![Agent Arena: side-by-side comparator, leaderboard and ACE before/after](docs/showcase.png)

<img src="docs/media/demo.gif" alt="Demo: side-by-side run, step trace, leaderboard, ACE before/after" width="720">

<sub><a href="docs/media/demo.mp4">Full demo video (MP4, 63 s, English captions)</a> · recorded on a CPU-only laptop, no GPU: real Ollama runs replayed at $0</sub>

</div>

> Portfolio project by [danielyatacoblas](https://github.com/danielyatacoblas). Every result shown comes from local Ollama runs or is labeled `synthetic`; paid providers are marked "pending real run".

**Contents:** [Problem](#1-the-problem) · [Purpose](#2-purpose--objective) · [Solution](#3-the-solution) · [Who it's for](#4-who-its-for) · [Value](#5-why-it-matters) · [Architecture](#6-architecture--tech) · [Infrastructure](#7-infrastructure) · [Quality](#8-quality) · [Try it](#9-try-it) · [Roadmap](#10-roadmap) · [License](#11-license-credits--author) · [Español](#resumen-en-español)

---

## 1. The problem

**Who:** engineers choosing a model for an agent, and teams that must justify that choice.

**What hurts today:**

- Public leaderboards rank models on generic prompts. They do not say how a model behaves with **your** tools, in **your** language, at **your** cost per task.
- Agent failures hide inside the loop: a wrong tool argument, a retry that never happens, an invented id. Final-answer scores miss them.
- LLM-as-judge is convenient but biased (self-preference, position, length), and most projects never measure their own judge.
- Prompt tweaks ship on gut feeling: nobody checks them on held-out tasks with a confidence interval.

## 2. Purpose & objective

**Purpose:** make model selection for agents a measured, reproducible decision instead of a guess.

**Objective for v0.1.0:** a local lab that runs the same task on several providers, records every step, scores with deterministic checks plus a cross-family judge, audits that judge, learns short rules that a human approves, and reproduces its leaderboard bit for bit from recordings.

| Metric | How it is measured |
|---|---|
| Task success | Deterministic checks (18 types) + judge only when there is a rubric; pass if score ≥ 0.7 |
| Cost per task | Tokens by type × list price with source and date (`pricing.toml`) |
| Latency and time to first token | Measured on the stream, per step |
| Judge reliability | Cohen's kappa vs blind human labels, bootstrap CI; "unreliable" below 0.6 |
| Effect of learned rules | Paired bootstrap on `test` tasks the reflector never saw; "inconclusive" if the CI crosses 0 |
| Reproducibility | `arena verify` replays the cassette and compares the leaderboard |

## 3. The solution

| | |
|---|---|
| ![Side-by-side run](docs/screens/side-by-side.png) | ![Step trace](docs/screens/trace.png) |
| **Side by side, live:** three columns fill over SSE, one row per agent step with tool calls, tokens, cost, TTFT and latency. A tool fails on purpose to test recovery. | **Step trace:** every model call, every tool argument and every tool result, with the source of the data. |
| ![Leaderboard](docs/screens/leaderboard.png) | ![ACE before/after](docs/screens/ace.png) |
| **Leaderboard:** mean score with CI, pass rate, model family and judge family, and an estimated "if it were Claude Haiku 5.5" cost for free local runs. Paid providers show "pending real run". | **Learning loop (ACE-style):** rules proposed from `dev` failures, measured on `test`, never added to the prompt without human approval. |

Also: **100 Spanish tasks** in 4 suites (tool-using agent, JSON extraction, RAG over a fictional municipality FAQ, instruction following), a **blind labeling CLI**, **pairwise A/B and B/A judging**, and `arena demo record`, which rebuilds the whole demo with local models at $0.

## 4. Who it's for

| Audience | Use case |
|---|---|
| AI engineers | Pick a model for an agent with numbers from your own tools and language |
| People learning agents | See the think → call tool → observe loop with real costs |
| Teams before production | A regression suite for agents with reproducible, auditable results |
| Recruiters and clients | Evidence of measuring agents, not only building them |

## 5. Why it matters

| You get | Because |
|---|---|
| Comparable numbers across providers | One provider layer normalizes tokens (uncached input, cache read/write, output incl. reasoning), TTFT and tool calls |
| Results you can trust | Cross-family judge, order randomization, kappa vs humans, CIs, "inconclusive" when it is |
| No surprise bills | Paid calls need `--yes`; the demo runs on local Ollama; the web UI has in-app spend caps |
| Honest provenance | Every trace says `ollama:<model>`, `synthetic` or `live:<provider>:<model>` |

### Costs

The demo costs **$0** (local Ollama). Prices with source and date live in [`src/arena/data/pricing.toml`](src/arena/data/pricing.toml) (checked 2026-12-03).

| Operation | Estimated cost | Source |
|---|---|---|
| One comparison of 3 cheap paid models (~2K in / 0.5K out) | ≈ $0.0035 | own calculation with `pricing.toml` |
| Full eval run (100 tasks, 7 paid candidates, judge, ACE) | ≈ $5.5 (≈ $8 with 1.5× margin) | own calculation |
| Demo with Ollama | $0 | local |

Gemini and DeepSeek prices on Vertex AI are **not verified** against Google's official table (marked `verified = false`).

## 6. Architecture & tech

```mermaid
flowchart LR
  CLI[CLI arena] --> RUN
  WEB[Web UI: FastAPI + HTMX + SSE] --> RUN
  RUN[Eval runner] --> LOOP[Agent loop + simulated tools]
  LOOP --> PROV[Own provider layer]
  PROV --> C1[Claude API]
  PROV --> C2[Gemini on Vertex AI]
  PROV --> C3[DeepSeek on Vertex AI MaaS]
  PROV --> C4[Local Ollama]
  PROV -. replay .-> CAS[(Cassettes)]
  LOOP --> TR[(Traces: JSONL + SQLite)]
  TR --> EV[Deterministic checks + cross-family judge]
  EV --> BIAS[Judge audit: kappa vs human labels]
  EV --> FB[Marks from dev failures]
  FB --> ACE[Reflector + Curator] --> HUM{Human approval} --> PB[(playbook.yaml)]
  PB --> LOOP
  EV --> LB[Leaderboard JSON/CSV/MD/HTML + verify]
  LB --> EXP[demo/export for the portfolio platform]
```

### Modules

| Module | Folder | Responsibility |
|---|---|---|
| Providers | `src/arena/providers/` | Adapters, pricing, record/replay cassettes, registry by mode |
| Agent | `src/arena/agent/` | Agent loop, tool validation, simulated environments with injected faults |
| Traces | `src/arena/trace/` | Per-step and per-run schema, JSONL + SQLite store |
| Evals | `src/arena/evals/` | Suites, checks, judge, runner, bias audit, labeling, statistics |
| RAG | `src/arena/rag/` | Corpus, own BM25, context with citations |
| Learning | `src/arena/learn/` | Marks, reflector, curator, playbook, A/B on `test` |
| Leaderboard | `src/arena/leaderboard/` | Ranking with CI, exports, `verify` |
| Demo | `src/arena/demo/` | `demo record` and `demo export` (platform contract) |
| Web | `src/arena/web/` | Local UI, SSE, spend caps for live mode |

### Repository layout

```
agent-arena/
├── src/arena/          Python package (modules above)
├── datasets/suites/    100 tasks in 4 YAML suites, hashed per suite
├── datasets/corpus/    fictional RAG corpus (CC0)
├── datasets/smoke/     smoke task for the CLI and the UI
├── cassettes/          recorded runs for replay and verify (no headers, no keys)
├── demo/export/        output consumed by the portfolio platform
├── infra/              Dockerfile, docker-compose, Cloud Run and Terraform templates
├── docs/               architecture, decisions, methodology, costs, screens, video
├── scripts/            Playwright recording of the demo video
├── tests/              tests with the network blocked outside localhost
└── .github/            CI, Dependabot, issue and PR templates
```

### Stack

Python 3.12 · uv · Pydantic · official `anthropic` and `google-genai` SDKs · httpx · FastAPI · Jinja2 · HTMX · SSE · SQLite · pytest · ruff · pyright (strict) · Playwright (video) · Docker.

### Key decisions

- **Own provider layer, no LiteLLM.** Traces are the product, so token types, TTFT and tool calls must be normalized precisely; LiteLLM also had two supply-chain compromises in 2026. Details: [`docs/decisiones.md`](docs/decisiones.md).
- **Judge family by base architecture.** `deepseek-r1:8b` is Qwen3 under the hood (Ollama `details.family`), so `llama3.2:3b` judges it, never `qwen3:4b`.
- **Cassettes at the normalized level.** Replays need no SDK and contain no HTTP headers or keys.
- **TTFT = first visible text or tool-call delta.** Reasoning does not count, so slow thinkers show their real wait.
- **No retry after partial output.** It would double billed tokens and fake the TTFT.

### Security & privacy

- Keys only in environment variables; never in the repo, cassettes or traces. `gitleaks` runs in CI.
- With Ollama nothing leaves the machine. In `live` mode the prompt and simulated tool results go to the chosen provider.
- The UI binds to `127.0.0.1` by default; live mode has in-app caps (daily and monthly spend, cheap models only, step and input limits, per-IP rate limit, `ARENA_KILL` switch).
- No incoming webhooks. See [`SECURITY.md`](SECURITY.md).

## 7. Infrastructure

| Path | What it is | Status |
|---|---|---|
| [`infra/Dockerfile`](infra/Dockerfile) | Web UI image, replay mode, unprivileged user, locked deps | Built in CI |
| [`infra/docker-compose.yml`](infra/docker-compose.yml) | UI + optional local Ollama (`--profile ollama`) | Local |
| [`infra/cloudrun/service.yaml`](infra/cloudrun/service.yaml) | Cloud Run, scale to zero, max 1 instance, replay only | Template, **not applied** |
| [`infra/terraform/main.tf`](infra/terraform/main.tf) | Artifact Registry + Cloud Run + budget alert | Template, **not applied** |

```mermaid
flowchart LR
  subgraph Local["Your machine ($0)"]
    UI[arena web] -->|ollama mode| OL[Ollama]
    UI -->|replay mode| CAS[(cassettes)]
    UI --> TR[(traces)]
  end
  subgraph Cloud["Optional public demo (template)"]
    CR[Cloud Run min 0 / max 1] --> CAS2[(baked-in cassettes)]
    BUD[Budget alert 50% / 90%] -.-> CR
  end
  subgraph Platform["Portfolio platform"]
    V[Vercel static site] -->|reads| EXP[(demo/export/*.json)]
  end
```

The public demo is replay-only: no provider keys in the image and `ARENA_KILL=1` forces replay. Running it costs $0.

## 8. Quality

- **352 tests**, 95 % coverage, `ruff` and `pyright --strict` clean; tests cannot reach the network (blocked outside localhost).
- CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)): lint, typecheck, tests with coverage, CLI smoke run, Docker build and `gitleaks`. Mocks only, no secrets.

### Results (local Ollama, real outputs)

<!-- RESULTS:START -->
8 `test` tasks per model (2 per suite), seed 0, CPU only, recorded with `arena demo record` on 2026-12-04. Cost is $0 (local); the last column estimates the same tokens at Claude Haiku 5.5 prices.

| Model (config) | Family | Judge (family) | Mean score [95 % CI] | Pass rate | If it were Haiku 5.5 |
|---|---|---|---|---|---|
| `ollama/deepseek-r1:8b` | qwen | `llama3.2:3b` (llama) | 0.76 [0.50, 0.96] | 75 % | $0.0027 |
| `ollama/llama3.2:3b` | llama | `qwen3:4b` (qwen) | 0.72 [0.46, 0.94] | 50 % | $0.0007 |
| `ollama/qwen3:4b?think=false` + ACE rules (8, proposed) | qwen | `llama3.2:3b` (llama) | 0.51 [0.22, 0.81] | 38 % | $0.0075 |
| `ollama/qwen3:4b?think=false` | qwen | `llama3.2:3b` (llama) | 0.30 [0.04, 0.58] | 25 % | $0.0069 |
| Claude Haiku 5.5, Claude Sonnet 5.5, Gemini 3.5 Flash-Lite, DeepSeek V4.1 Flash (MaaS) | | | pending real run | | |

**ACE before/after** (`qwen3:4b`, reflector `llama3.2:3b`, rules proposed from `dev` failures and not yet human-approved): +0.20 mean score, 95 % CI [−0.08, +0.58], **inconclusive** with 8 tasks; fixed `agente-002`, broke none, +1,168 prompt tokens. `arena verify` rebuilds this leaderboard from `cassettes/demo.json` bit for bit.
<!-- RESULTS:END -->

Reproduce without network: `uv run arena verify --eval demo/work/eval-test --cassette cassettes/demo.json`.

## 9. Try it

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), `make`. Optional: [Ollama](https://ollama.com).

```bash
git clone https://github.com/danielyatacoblas/agent-arena
cd agent-arena
make demo            # UI at http://127.0.0.1:8000, replaying real Ollama runs, $0
```

Live walkthrough and how to stop it: [`docs/LOCAL-DEMO.md`](docs/LOCAL-DEMO.md). Other entry points:

```bash
uv run arena run --task datasets/smoke/reservas-001.yaml --fake          # no network at all
uv run arena eval --mode ollama --split test --limit 2 \
  --models "ollama/qwen3:4b,ollama/llama3.2:3b" --judges "ollama/llama3.2:3b,ollama/qwen3:4b" \
  --record cassettes/eval.json --out runs/eval
uv run arena leaderboard --eval runs/eval
uv run arena verify --eval runs/eval --cassette cassettes/eval.json
uv run arena demo record --mode ollama                                    # full demo, local models
```

Providers (paid ones are implemented and tested with mocks; they only run with `--yes`):

| Provider | Status | Enable with |
|---|---|---|
| Claude (Anthropic API) | Mock-tested · live **pending** | `ANTHROPIC_API_KEY` or `ant auth login`, `--mode live --yes` |
| Gemini on Vertex AI | Mock-tested · live **pending** | Google ADC + `ARENA_GCP_PROJECT`, `--mode live --yes` |
| DeepSeek on Vertex AI MaaS | Mock-tested · live **pending** | Google ADC + `ARENA_GCP_PROJECT`, `--mode live --yes` |
| Ollama (local) | Mock-tested · **live tested** | `OLLAMA_HOST`, `--mode ollama` |

DeepSeek's hosted API is never used. Variable names are listed in [`.env.example`](.env.example).

## 10. Roadmap

- **v0.2:** OTLP export to Langfuse; Inspect AI import/export; configurable judge panel; 3 repetitions per task with variance; optional adapters to Agent Forge, ragmark and Bot Gateway; BYOK live demo.
- **v0.3:** more suites (code, multi-turn), cost per successful task over time.

**Known limitations:** paid runs not executed yet; judge kappa pending human labels; demo ACE rules are proposed, not approved; small local models on CPU are slow (minutes per task) and weak at tool use; Vertex prices and DeepSeek V4.1 Flash tool calling on MaaS not verified in official sources.

### Branching strategy (gitflow)

`main` holds releases, `staging` is the pre-release check, `develop` integrates. Work goes in `feature/*`, `test/*`, `docs/*` and `chore/*` (CI, infra, release) branches merged with `--no-ff`; urgent fixes go in `hotfix/*` from `main`, merged back into `staging` and `develop`. This is the real history up to v0.1.1:

```mermaid
gitGraph
  commit id: "bootstrap"
  branch staging
  branch develop
  branch feature/providers-core
  commit id: "providers base + pricing"
  commit id: "Claude, Gemini, DeepSeek MaaS"
  checkout develop
  merge feature/providers-core
  branch feature/ollama-replay
  commit id: "Ollama adapter"
  commit id: "cassettes replay"
  checkout develop
  merge feature/ollama-replay
  branch feature/agent-loop
  commit id: "tool loop + traces"
  commit id: "arena run CLI"
  checkout develop
  merge feature/agent-loop
  branch feature/evals
  commit id: "100 tasks + BM25"
  commit id: "checks + stats"
  commit id: "judge tests"
  checkout develop
  merge feature/evals
  branch feature/ace
  commit id: "reflector + curator"
  checkout develop
  merge feature/ace
  branch feature/leaderboard-demo
  commit id: "leaderboard + verify"
  commit id: "demo record/export"
  checkout develop
  merge feature/leaderboard-demo
  branch feature/web-ui
  commit id: "FastAPI + HTMX UI"
  branch test/web-limits-sse
  commit id: "limits + SSE tests"
  checkout feature/web-ui
  merge test/web-limits-sse
  checkout develop
  merge feature/web-ui
  branch chore/ci
  commit id: "GitHub Actions"
  checkout develop
  merge chore/ci
  branch chore/infra
  commit id: "Docker + Cloud Run"
  checkout develop
  merge chore/infra
  branch docs/readme
  commit id: "README + docs"
  commit id: "video + screens"
  checkout develop
  merge docs/readme
  branch chore/release-0.1.0
  commit id: "release 0.1.0"
  checkout develop
  merge chore/release-0.1.0
  checkout staging
  merge develop
  checkout main
  merge staging
  branch hotfix/reflector-no-rules
  commit id: "fix reflector"
  checkout main
  merge hotfix/reflector-no-rules
  checkout staging
  merge hotfix/reflector-no-rules
  checkout develop
  merge hotfix/reflector-no-rules
  branch docs/gitflow-graph
  commit id: "README gitGraph"
  checkout develop
  merge docs/gitflow-graph
  checkout staging
  merge develop
  checkout main
  merge staging
  checkout develop
  branch docs/local-demo-docker
  commit id: "Docker demo notes"
  checkout develop
  merge docs/local-demo-docker
  checkout staging
  merge develop
  checkout main
  merge staging tag: "v0.1.0"
  checkout develop
  branch feature/demo-video-en
  commit id: "recorded models in form"
  commit id: "English demo video script"
  checkout develop
  merge feature/demo-video-en
  branch chore/ci-triggers
  commit id: "CI triggers"
  checkout develop
  merge chore/ci-triggers
  branch docs/media-en
  commit id: "video + showcase"
  checkout develop
  merge docs/media-en
  branch chore/release-0.1.1
  commit id: "release 0.1.1"
  checkout develop
  merge chore/release-0.1.1
  checkout staging
  merge develop
  checkout main
  merge staging
  branch hotfix/verify-version
  commit id: "verify across versions"
  checkout main
  merge hotfix/verify-version tag: "v0.1.1"
  checkout staging
  merge hotfix/verify-version
  checkout develop
  merge hotfix/verify-version
```

### How to contribute

See [`CONTRIBUTING.md`](CONTRIBUTING.md): `make check` must pass, tests cannot touch the network, every trace needs an honest `source`, and no secrets in commits or cassettes.

## 11. License, credits & author

Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Learning loop inspired by "Agentic Context Engineering" (arXiv 2510.04618); this is an independent minimal implementation, not a reproduction.

**Author:** [danielyatacoblas](https://github.com/danielyatacoblas).

---

## Resumen en español

**Agent Arena** es un laboratorio local para medir agentes de IA: corre la misma tarea, con las
mismas tools simuladas, en varios modelos lado a lado y registra cada paso (tool calls, tokens,
costo, latencia y primer token). Puntúa con checks deterministas y un juez de otra familia de
modelos, audita al juez con etiquetas humanas a ciegas (kappa con intervalo de confianza) y
propone reglas cortas estilo ACE que solo entran al prompt con aprobación humana, medidas en
tareas que el Reflector nunca vio.

- Proveedores propios: Claude, Gemini en Vertex, DeepSeek en Vertex MaaS y Ollama local. Los
  pagos están implementados y probados con mocks; sus filas dicen "pendiente de corrida real".
- 100 tareas en español en 4 suites, 18 tipos de check y BM25 propio.
- Cada traza dice su origen: `ollama:<modelo>`, `synthetic` o `live:<proveedor>:<modelo>`.
- La demo corre a $0 con modelos locales: `make demo` (guion en [`docs/LOCAL-DEMO.md`](docs/LOCAL-DEMO.md)).
- Documentación en español: [decisiones](docs/decisiones.md), [metodología](docs/metodologia.md),
  [arquitectura](docs/arquitectura.md), [costos](docs/costos.md), [formato de tareas](docs/formato-tareas.md).
