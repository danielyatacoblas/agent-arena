## Agent Arena 0.1.0 — same task, same tools, many models, honest numbers

First public release. A local lab to run one agent task side by side on several LLMs, see every
step (tool calls, tokens, cost, latency, time to first token), score it with deterministic checks
plus a judge from a different model family, and improve the agent with short rules a human approves.

### Highlights

- **Own provider layer (no LiteLLM):** Claude, Gemini on Vertex AI, DeepSeek on Vertex AI MaaS and
  local Ollama, with streaming, TTFT and tokens normalized by type. Paid providers are implemented
  and tested with mocks; they only run with an explicit `--yes`.
- **Honest data:** every trace carries `source` (`ollama:<model>`, `synthetic` or
  `live:<provider>:<model>`). Claude, Gemini and DeepSeek MaaS rows say "pending real run".
- **Reproducible:** cassettes record and replay runs offline; `arena verify` rebuilds the
  leaderboard bit for bit.
- **100 Spanish tasks in 4 suites** (tool-using agent, JSON extraction, RAG, instruction following),
  18 deterministic check types, own BM25 retriever.
- **Judge bias controls:** cross-family judge (by base architecture: `deepseek-r1:8b` is Qwen3, so
  `llama3.2:3b` judges it), A/B and B/A ordering, blind human labeling and Cohen's kappa with a
  bootstrap CI.
- **ACE-style learning loop:** rules proposed from `dev` failures, measured on `test`, never added to
  the prompt without human approval; "inconclusive" when the CI crosses 0.
- **Local web UI:** FastAPI + HTMX + SSE, three columns filling live, traces, leaderboard and ACE.
- **`arena demo record`:** the full demo with local models at $0, exported for the portfolio platform.

### Demo results (local Ollama, CPU, 8 test tasks per model)

| Model | Mean score [95 % CI] | Pass rate |
|---|---|---|
| `deepseek-r1:8b` | 0.76 [0.50, 0.96] | 75 % |
| `llama3.2:3b` | 0.72 [0.46, 0.94] | 50 % |
| `qwen3:4b` (no thinking) + 8 proposed ACE rules | 0.51 [0.22, 0.81] | 38 % |
| `qwen3:4b` (no thinking) | 0.30 [0.04, 0.58] | 25 % |

ACE delta +0.20, 95 % CI [−0.08, +0.58]: inconclusive with 8 tasks. Paid models: pending real run.

### Demo video

`demo.mp4` (attached) shows the side-by-side comparator, a step-by-step trace, the leaderboard and
the ACE before/after.

### Known limitations

- Paid runs (Claude, Gemini, DeepSeek MaaS) not executed yet.
- Judge kappa pending human labels; demo ACE rules are proposed, not approved.
- Small local models on CPU: minutes per task and weak tool use.
- Vertex prices for Gemini and DeepSeek not verified against Google's official table.

License: Apache-2.0.
