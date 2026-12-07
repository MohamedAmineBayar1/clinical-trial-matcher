# Evaluation

> **Goal:** Build evaluation and a simple embedding-only baseline *before* adding hybrid retrieval or agentic matching, so every added layer is justified by measured gains.

## Metrics

1. **Retrieval (`nDCG@10`)**: Evaluated against TREC Clinical Trials relevance judgments using a fixed snapshot of NCT IDs from ~10–20 selected TREC topics.
2. **Criterion Verdict Accuracy**: Evaluated on ~100 human-verified criteria (`met` / `not_met` / `unknown` + evidence quote validity).
3. **Cost & Latency per Patient**: Wall-clock latency (seconds) and estimated LLM/embedding cost (USD) per patient query.

## Results Log

| Slice | System Variant | TREC `nDCG@10` | Criterion Accuracy | Avg Latency / Patient | Avg Cost / Patient | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Slice 3 | Embedding-only baseline | *TBD* | — | *TBD* | *TBD* | Simple baseline (no filters, no agent) |
| Slice 4 | Hybrid (Filters + BM25 + pgvector) | *TBD* | — | *TBD* | *TBD* | Compare against Slice 3 baseline |
| Slice 5 | Hybrid + LangGraph Criterion Agent | *TBD* | *TBD* | *TBD* | *TBD* | Full pipeline on ~100 hand-labeled criteria |
