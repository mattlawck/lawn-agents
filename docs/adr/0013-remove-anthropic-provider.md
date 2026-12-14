# ADR 0013 — Remove the Anthropic provider adapter

- **Status**: Accepted — 2026-12-14
- **Supersedes**: [ADR 0006 — Provider abstraction](./0006-provider-abstraction.md)
  (the `ChatModel` Protocol stays; the second adapter and the
  `models.provider` switch go)
- **Deciders**: Matt

## Context

ADR 0006 kept an `AnthropicChat` adapter beside `GeminiChat` so the
provider could be switched in `config.yaml`. It was never used after
the project moved to Gemini in May 2026, and by December it no longer
worked:

- It forced structured output with `tool_choice: {"type": "tool"}`,
  which Claude Sonnet 5.5 and Opus 5.5 reject with a 400. The example
  config still named `claude-sonnet-4-6` / `claude-opus-4-7`.
- Its tests used a fake client, so nothing caught the breakage. Only a
  paid live call would have.
- It still cost upkeep: the `anthropic` SDK's 0.x → 2.x major upgrade
  (Dependabot #124) existed only because of this code.
- An unused `ANTHROPIC_API_KEY` slot in `.env` is a credential surface
  with no purpose. `Settings.load` exports `.env` into the process
  environment, so a key left there reaches every library and
  subprocess on every run.

Cost was not the deciding factor. At this project's volume (tens of
questions a month), every option is a few dollars a month or less
(December 2026 prices, measured token profile: ~7.1K input, ~2.3K
output including thinking, per question): Gemini 3.8 Flash ~$0.018
per question (~$0.037 from 2027-01-01), Claude Haiku 5.5 ~$0.002,
Sonnet 5.5 ~$0.03, Opus 5.5 ~$0.06.

## Decision

- Delete `AnthropicChat`, its usage logger and error classification,
  `models.provider`, `ANTHROPIC_API_KEY`, and the `anthropic`
  dependency.
- Keep the `ChatModel` Protocol. The orchestrator and planner still
  depend only on it, so another provider is one new class, written
  against that provider's current API rather than repaired from a
  stale one.

## Consequences

- One provider: Gemini via AI Studio. `GEMINI_API_KEY` is required.
- Existing `config.yaml` files must drop `models.provider` (config
  validation rejects unknown keys, so the error says so).
- If Gemini degrades or its price change makes a switch worth it,
  re-adding Claude means: a new adapter using structured outputs
  (`output_config.format`) instead of forced tool choice, current model
  IDs, and one live verification run.
