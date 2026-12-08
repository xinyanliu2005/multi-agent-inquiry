"""The health library: an LLM-maintained wiki of patient-facing health pages, written
offline from MedlinePlus topic summaries (Karpathy's "LLM wiki" pattern: immutable
sources, model-written pages with an index and a log, a schema, and ingest / query / lint).

Layout (repo root):
    knowledge/SCHEMA.md            rules for pages, for the model and for reviewers
    knowledge/topics.json          the page plan: page id -> MedlinePlus topic ids
    knowledge/sources/medlineplus  one JSON per topic, from NLM's XML (never hand-edited)
    knowledge/wiki/*.md            the pages, plus index.md (catalog) and log.md (history)

Trial status (2026-12-07): build and lint only; no agent reads the library yet.
"""
