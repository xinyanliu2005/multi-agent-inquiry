# multi-agent-inquiry

**Multi-Agent Medical Inquiry Assistant**: a LangGraph hub-and-spoke system where a supervisor routes each patient message to one specialist (symptom inquiry, medical knowledge, report interpretation, general service). English by default; Chinese input also works. A deterministic safety layer short-circuits emergencies. It runs on the **Gemini API** (free tier), FastAPI + SSE, PostgreSQL checkpoints and long-term memory, and a Streamlit UI.

> Not a medical device. It triages, explains, and refers; it never diagnoses or prescribes.
> **Use synthetic data only with a free-tier Gemini key**: Google may use free-tier prompts to improve its products.

![Patient Assistant: AI Results Guide explaining a lab report](docs/images/ui-report.png)

## Quickstart

```bash
uv sync --all-extras
cp .env.example .env            # set GEMINI_API_KEY (https://aistudio.google.com/apikey)
docker compose up -d db
uv run python -m inquiry.db.migrate
uv run uvicorn inquiry.api.main:app --reload     # http://localhost:8000/healthz
uv run streamlit run frontend/app.py             # http://localhost:8501
```

Or run everything in containers (API, UI, Postgres; reads `.env` if present):

```bash
docker compose --profile app up -d --build       # UI http://localhost:8501, API http://localhost:8000
```

Open http://localhost:8501, pick an example prompt or type your own. Things to try:

- **AI Care Navigator:** "I've had a headache and a mild fever for two days." It asks follow-up questions and tells you where to get care.
- **Health record:** open *Your health record* in the sidebar and add an allergy or a medication. Every new conversation starts with it, and if you change it mid-conversation the agent fetches the update (`get_health_record`). Try adding "Ibuprofen (hives)" and asking what to take for a headache.
- **Memory with consent:** "I'm allergic to penicillin." A card asks before saving; the fact then appears in your health record as "From a conversation".
- **AI Health Librarian:** "What is asthma?" The answer cites MedlinePlus.
- **AI Results Guide:** click **+** in the message box, attach a lab report PDF (try the synthetic one: `uv run python -c "import sys; sys.path.insert(0,'tests'); from pdfgen import *; open('sample_cbc.pdf','wb').write(make_pdf(CBC_REPORT))"`), and send. Abnormal values are explained with page numbers.
- **Weight plan:** open *Weight and food* in the sidebar, set up your plan, log your weight, and describe a meal ("2 eggs and toast with butter"). The AI estimates the calories, the app works out what you burnt and your balance, and **Plan tomorrow** asks the AI Nutrition Coach for meal ideas that fit your target and your allergies.
- **Memory across conversations:** after a couple of exchanges, a conversation gets an AI title and a short summary. Start a new one and ask "remember my knee problem?"; your health record page lists what's remembered. **Try again** under a reply asks for a fresh answer.
- **Emergency:** "My dad's face is drooping and his speech is slurred." Instant emergency guidance, no AI call.

Tests: `uv run pytest` (no network), `uv run pytest -m integration` (needs the db), `uv run pytest -m live` (real Gemini API). Evals: `uv run python evals/run_routing.py`, `uv run python evals/run_extraction.py`.

## Docs

- [CLAUDE.md](CLAUDE.md): project rules, invariants, status, decision log
- [docs/architecture.md](docs/architecture.md): detailed design
- [docs/langgraph-walkthrough.md](docs/langgraph-walkthrough.md): LangGraph concepts as used here
