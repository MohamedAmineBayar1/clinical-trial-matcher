# Clinical Trial Matcher

> **DECISION SUPPORT ONLY — NOT MEDICAL ADVICE.**  
> **SYNTHETIC PATIENT DATA ONLY — DO NOT INPUT REAL PATIENT INFORMATION (PHI).**

Given a synthetic patient description, Clinical Trial Matcher retrieves relevant trials from ClinicalTrials.gov and evaluates each inclusion/exclusion criterion (`met` / `not_met` / `unknown`) with verbatim evidence quotes from the patient profile and follow-up questions for clinicians.

## Stack

- **Python 3.11** managed with **uv**
- **FastAPI** + **Streamlit** (serving & UI)
- **SQLAlchemy** + **Postgres (`pgvector`)**
- **LangGraph** (criterion-by-criterion matching)
- **Langfuse** (optional tracing; no-op when unconfigured)
- **ruff**, **mypy**, **pytest**, **GitHub Actions**

## Quickstart (Local Dev)

1. Install [uv](https://docs.astral.sh/uv/) and Python 3.11:
   ```bash
   uv python install 3.11
   uv sync
   ```
2. Copy `.env.example` to `.env` and fill in your keys:
   ```bash
   cp .env.example .env
   ```
3. Run quality checks and unit tests (no database or network required):
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run mypy src tests
   uv run pytest -m "not integration"
   ```

## Hosted Database Setup (Neon or Supabase)

This project uses a hosted Postgres database with `pgvector` configured solely via `DATABASE_URL` in `.env` (no local Docker required yet).

1. **Create a free-tier Postgres database** on [Neon](https://neon.tech/) or [Supabase](https://supabase.com/).
2. **Enable the `pgvector` extension** in your database's SQL editor:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
3. **Set `DATABASE_URL` in `.env`** using the `postgresql+psycopg://` SQLAlchemy driver scheme:
   ```env
   DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require
   ```
   *(If `DATABASE_URL` is unset, `@pytest.mark.integration` tests are automatically skipped.)*

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Design Decisions](docs/DECISIONS.md)
- [Evaluation](docs/EVAL.md)
