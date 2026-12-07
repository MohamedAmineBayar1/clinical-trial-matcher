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
- **Decision:** Wrap Langfuse calls behind a thin tracer that becomes a no-op when `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are unset.
- **Trade-off:** None for local dev/CI; full trace visibility when keys are provided.
