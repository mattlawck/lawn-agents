# ADR 0012 — Gemini 3.x models, per-role thinking level, model-scoped caches

- **Status**: Accepted — 2026-12-11
- **Deciders**: Matt

## Context

Google deprecated `gemini-2.5-flash`. Since 2026-12-01 every request to
it silently redirects to `gemini-3.5-flash-lite`. Both of our roles
(router and synthesizer) were pinned to `gemini-2.5-flash`, so both have
been running on Flash-Lite since that date. `gemini-2.5-pro` (the
example config's synthesizer) is also deprecated and routes to
`gemini-3.8-flash`.

Most of the migration guide's breaking changes do not touch us.
`GeminiChat` makes only single-turn `generate_content` calls, with no
function calling, chat history, sampling parameters, `candidate_count`,
or prefill. One change does: **Gemini 3.x replaces dynamic thinking with
`thinking_level`, and Flash-Lite defaults to `minimal`**, so the
synthesizer, which reasons across retrieved sources under the never-guess
and claim-support guardrails (ADRs 0003, 0010), quietly lost its
reasoning budget.

### A/B on 2026-12-11

Four real questions per variant, same retrieval, router fixed at
3.5 Flash-Lite. Synthesizer call only:

| Variant | Avg time | Avg thinking tokens | Notable |
|---|---|---|---|
| A. 3.5 Flash-Lite, default (minimal) | ~7 s | 0 | Pre-emergent in December: *"not too early — apply fall pre-emergent now"*, which is wrong because the fall window has closed |
| B. 3.5 Flash-Lite, `medium` | ~9 s | ~1,600 | Better, but frames it only as "too early for spring" |
| C. 3.8 Flash, `medium` | ~38 s | ~3,400 | Correct on both windows ("too early for spring; fall window has passed"); named the label's actives; refused chemical nutsedge advice in December with a correct reason |

The first variant C run also surfaced a latent bug (below).

## Decision

1. **Pin** `router: gemini-3.5-flash-lite` and `synthesizer: gemini-3.8-flash`.
   Do not rely on Google's redirects.
2. **Add per-role `thinking_level`** (`router_thinking_level`,
   `synthesizer_thinking_level` in `ModelsConfig`), passed as
   `ThinkingConfig(thinking_level=...)`. `None` keeps the model default.
   Configured as `minimal` for the router (intent classification) and
   `medium` for the synthesizer. The Anthropic adapter ignores it.
3. **Scope Gemini context caches to the model.** The cache
   `display_name` hashed only the system text, and `caches.list()`
   lookup did not check the model. A cache is bound to one model
   server-side, so after any model change, reusing a cache another
   model had created within the 1 h TTL returned
   `400 … CachedContent (models/X) has to be the same`, and every
   synthesis call refused. The key now hashes `model + system`, and the
   lookup also requires `cached.model == models/<model>`.
4. **Log `thoughts_tokens`** in `llm.gemini_usage`. Thinking tokens bill
   at the output rate and are not part of `candidates_token_count`.

## Consequences

- **Cost.** Per question, measured: about $0.003 on Flash-Lite minimal,
  $0.006 on Flash-Lite medium, and $0.018 on 3.8 Flash at the
  introductory price through 2026-12-31, rising to about $0.037 from
  2027-01-01 ($1.50 / $7.50 per 1M). Thinking tokens are most of it.
  The free tier covers 3.8 Flash.
- **Latency.** The synthesizer goes from ~7 s to ~25–75 s. Acceptable
  for an ad-hoc CLI. If it grates, drop `synthesizer_thinking_level` to
  `low` before changing models.
- **Fallback.** `synthesizer: gemini-3.5-flash-lite` with
  `synthesizer_thinking_level: medium` is the cheap, fast option and
  clearly beats the current default.
- Revisit when Google publishes a successor or the 2027 pricing lands.
