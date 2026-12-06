# Local model by default, cloud only by explicit choice

Status: accepted (spec #71, constraint 1)

The default install runs on a **Local model** through Ollama and needs no account or API key. A **Cloud provider** is used only when the User selects it, by profile, setting or the `isaac_spawn_subagent` MCP tool. When the local model is missing or down, ISAAC stops and prints the exact `ollama serve` or `ollama pull` command. It does not switch to a cloud model to keep going. `llm_fallback_provider` exists, but it is empty by default, and setting it is itself the explicit choice.

We accept worse answers on hard tasks in exchange for the guarantee that task content never leaves the machine unless the User asked for that. A silent fallback would break S1 the first time the GPU is busy, and the User would not know it happened.

## Consequences

- Error messages, not fallbacks, are the answer to a missing local model (#99).
- Any feature that reaches a cloud service (edge-tts, cloud vision, subagents) must be opt-in and named in `LIMITATIONS.md`. T08 (#81) adds the egress allowlist that enforces this at runtime.
