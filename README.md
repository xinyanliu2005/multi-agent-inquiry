# multi-agent-inquiry

**Multi-Agent Medical Inquiry Assistant**: a LangGraph hub-and-spoke system where a supervisor routes each patient message to one specialist (symptom inquiry, medical knowledge, report interpretation, general service). English by default; Chinese input also works. A deterministic safety layer short-circuits emergencies. It runs on the **Gemini API** (free tier), FastAPI + SSE, PostgreSQL checkpoints and long-term memory, and a Streamlit UI.

> Not a medical device. It triages, explains, and refers; it never diagnoses or prescribes.
> **Use synthetic data only with a free-tier Gemini key**: Google may use free-tier prompts to improve its products.

## Quickstart

```bash
uv sync --all-extras
cp .env.example .env            # set GEMINI_API_KEY (https://aistudio.google.com/apikey)
docker compose up -d db
uv run python -m inquiry.db.migrate
uv run uvicorn inquiry.api.main:app --reload     # http://localhost:8000/healthz
uv run streamlit run frontend/app.py             # http://localhost:8501
```

Tests: `uv run pytest` (no network), `uv run pytest -m integration` (needs the db), `uv run pytest -m live` (real Gemini API).

## Docs

- [CLAUDE.md](CLAUDE.md): project rules, invariants, status, decision log
- [docs/architecture.md](docs/architecture.md): detailed design
- [docs/langgraph-walkthrough.md](docs/langgraph-walkthrough.md): LangGraph concepts as used here
