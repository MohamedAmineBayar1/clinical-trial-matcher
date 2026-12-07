# Architecture

> **Notice:** Decision support only, synthetic patient data only. Never use real patient data (PHI).

## Overview

Clinical Trial Matcher matches a synthetic patient description against ClinicalTrials.gov trials and produces criterion-by-criterion eligibility verdicts (`met`, `not_met`, `unknown`) with verbatim evidence quotes and follow-up questions for clinicians.

## High-Level Data Flow

```text
Synthetic Patient Text (later Synthea FHIR)
   │
   ▼
[Patient Normalizer] ──► Structured PatientProfile (age, sex, conditions, meds, labs)
   │
   ├──► [Hard Metadata Filters] (age, sex, condition, status)
   │         │
   │         ▼
   └──► [Hybrid Retrieval] (BM25 + pgvector cosine + RRF -> Top 50)
             │
             ▼
        [LangGraph Criterion Matcher] (per-criterion: met / not_met / unknown + evidence quote)
             │
             ▼
        [Ranker & Question Generator] (score, explanation, questions for "unknown" criteria)
             │
             ▼
        [FastAPI + Streamlit UI] (per-criterion table + safety notice)
```

## Module Boundaries

- `trial_matcher.config`: Environment-based settings (`DATABASE_URL`, LLM provider, optional Langfuse) and model price table (`estimate_cost_usd`).
- `trial_matcher.llm`: Provider-agnostic `LLMClient` / `EmbeddingClient` protocols (`GeminiClient`, `OpenAICompatClient` for OpenRouter/local), shared structured-output retry loop with validation error feedback, versioned prompt loader (`prompts/<name>_v<N>.md`), and optional `LangfuseTracer` (`TracedLLMClient`).
- `trial_matcher.ingest` & `trial_matcher.db` *(Slice 2)*: ClinicalTrials.gov API v2 client, Pydantic eligibility parser, SQLAlchemy + `pgvector` storage.
- `trial_matcher.patient` & `trial_matcher.retrieval` *(Slices 3–4)*: Patient normalization, embedding-only baseline, hard filters + hybrid BM25/pgvector retrieval.
- `trial_matcher.matching` *(Slice 5)*: LangGraph criterion evaluator, ranker, clinician question generator.
- `trial_matcher.eval` *(Slices 3–5)*: TREC `nDCG@10`, hand-labeled criterion accuracy, cost & latency benchmarks.
- `trial_matcher.api` & `trial_matcher.ui` *(Slice 6)*: FastAPI backend and Streamlit UI.
