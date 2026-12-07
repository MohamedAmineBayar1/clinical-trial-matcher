# Design Decisions (ADRs)

Short entries documenting non-obvious technical choices and their trade-offs.

---

## ADR-001: Hosted Postgres + pgvector configured solely via `DATABASE_URL`

- **Context:** We need Postgres + `pgvector` for trial metadata and vector search without requiring local Docker during early development.
- **Decision:** Use a hosted Postgres instance with `pgvector` (Neon or Supabase free tier) configured strictly through `DATABASE_URL` in `.env`. Unit tests must never require a database or network; `@pytest.mark.integration` tests skip automatically when `DATABASE_URL` is unset.
- **Trade-off:** Requires internet access for integration tests against the hosted DB, but keeps CI fast (unit-only for now) and allows swapping in a local Docker container in Slice 7 with zero code changes.

## ADR-002: `rank-bm25` in-process vs. Postgres full-text search (`tsvector`)

- **Context:** Hybrid retrieval needs lexical matching alongside `pgvector` semantic search.
- **Decision:** Use `rank-bm25` in Python over the metadata-filtered candidate set rather than Postgres `tsvector` + `ts_rank`.
- **Trade-off:** `rank-bm25` implements true BM25 (TF saturation + document-length normalization) and is trivial to unit-test in memory without a live Postgres instance. It does not scale to millions of rows in memory, which is acceptable here because hard metadata filters + TREC snapshot scope keep the candidate pool small (hundreds to low thousands of trials). Can be migrated to Postgres `pg_search` / `tsvector` later if corpus size grows.

## ADR-003: Thin provider-agnostic LLM interface

- **Context:** We want to switch between Gemini, OpenRouter, and local OpenAI-compatible models (Ollama/vLLM) without touching business logic.
- **Decision:** Define a minimal `LLMClient` / `EmbeddingClient` protocol in `trial_matcher.llm` instead of coupling domain logic to provider SDKs or heavy framework abstractions.
- **Trade-off:** Small amount of adapter boilerplate per provider, in exchange for uniform token/cost/latency tracking, easy mocking in unit tests, and zero lock-in.

## ADR-004: Optional Langfuse tracing (no-op when unconfigured)

- **Context:** Production LLM pipelines benefit from trace observability, but local dev and CI should not fail without tracing credentials.
- **Decision:** Wrap Langfuse calls behind a thin tracer (`LangfuseTracer` + `TracedLLMClient`) that becomes a no-op when `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are unset.
- **Trade-off:** None for local dev/CI; full trace visibility (prompt name/version, model, tokens, latency) when keys are provided.

## ADR-005: Structured output retry with validation-error feedback

- **Context:** Different providers and local models occasionally emit malformed JSON or miss Pydantic schema fields.
- **Decision:** Centralize `execute_structured_with_retries` in `trial_matcher.llm.base` to strip markdown fences, validate against the target Pydantic schema, and feed the `ValidationError` / `JSONDecodeError` back to the model up to `LLM_MAX_RETRIES` times before raising `StructuredOutputError`.
- **Trade-off:** Slightly higher worst-case latency/tokens on retries, in exchange for reliable structured outputs across Gemini, OpenRouter, and local models without duplicating retry logic per adapter.

## ADR-006: Versioned markdown prompts with frontmatter

- **Context:** Prompt changes directly affect accuracy and cost, so they must be diffable in Git and traceable in logs.
- **Decision:** Store prompts in `prompts/<name>_v<N>.md` with a `version` and `description` header, loaded via `load_prompt()` so the version string is logged with every LLM call.
- **Trade-off:** Requires explicit file creation per prompt version, preventing silent prompt drift in Python code.

