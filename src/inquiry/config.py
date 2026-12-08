"""Settings loaded from the environment (and `.env`). One `Settings` instance per process."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Gemini thinking levels. `minimal` is NOT accepted by gemini-3.8-flash (400), so the
# defaults below only use low/medium/high, which every current Flash model accepts.
ThinkingLevel = Literal["minimal", "low", "medium", "high"]
LLMRole = Literal[
    "supervisor",
    "inquiry",
    "knowledge",
    "report",
    "nutrition",
    "general",
    "extraction",
    "estimate",
    "summary",
    "visit",
    "library",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM (Gemini API) -------------------------------------------------------------
    # Which Gemini service answers. "developer": the Gemini API with GEMINI_API_KEY (the
    # free tier, or the same key on a billing-enabled project). "vertex": Vertex AI on a
    # Google Cloud project, billed, signed in with Application Default Credentials (on
    # Cloud Run, the service's account; locally, `gcloud auth application-default login`).
    # Vertex is the route covered by Google Cloud's HIPAA BAA. It has no Files API, so
    # report PDFs travel inline in each request (total request ≤ 20 MB; base64 adds a
    # third, which MAX_UPLOAD_MB=10 leaves room for). Same model ids on both.
    gemini_backend: Literal["developer", "vertex"] = "developer"
    gemini_api_key: SecretStr | None = None
    vertex_project: str = ""
    vertex_location: str = "global"  # Gemini 3.x models are served from the global endpoint
    # Specialists default to Flash-Lite (2026-11-30): in the answer-quality eval it passed
    # every scenario but one scenario-design miss at 2-4 s a reply, while gemini-3.8-flash
    # was queued 52-280 s or 503 on the free tier (unmeasurable). Flash stays in the chain.
    model_default: str = "gemini-3.5-flash-lite"
    # The router is a cheap classification call. Putting it on Flash-Lite also gives it a
    # separate free-tier quota bucket (limits are per model, per project).
    model_supervisor: str | None = "gemini-3.5-flash-lite"
    model_inquiry: str | None = None
    model_knowledge: str | None = None
    model_report: str | None = None
    model_nutrition: str | None = None
    model_general: str | None = None
    # Report PDF → structured data: a background job where quality beats speed, so the
    # bigger model (hedging moves it to the chain's next model if it's queued).
    model_extraction: str | None = "gemini-3.8-flash"
    # Meal / exercise → structured estimate: short, frequent calls, so the light model.
    model_estimate: str | None = "gemini-3.5-flash-lite"
    # Conversation titles and summaries: background calls after a turn, light model.
    model_summary: str | None = "gemini-3.5-flash-lite"
    model_visit: str | None = None  # doctor summary: the main model (falls back as usual)
    # Health library pages (offline build, `python -m inquiry.library build`): written from
    # MedlinePlus summaries, then checked in code (quotes, numbers, doses) and reviewed.
    model_library: str | None = "gemini-3.5-flash-lite"
    # Semantic search over past-conversation summaries (pgvector). Off without a key.
    memory_search: bool = True
    embedding_model: str = "gemini-embedding-001"
    embedding_dims: int = 768  # fixed when the store's vector table is created
    # Fallback chain, comma-separated, tried in order after the agent's own model on 429,
    # 5xx, timeouts, or an empty/malformed answer, as long as nothing has been streamed
    # to the patient yet. Each free-tier model has its own quota and its own outages, so
    # two light models on separate buckets keep turns alive when one is down.
    # Empty string disables the fallback.
    model_fallback: str = "gemini-3.1-flash-lite,gemini-3.8-flash"

    thinking_supervisor: ThinkingLevel = "low"
    thinking_inquiry: ThinkingLevel = "medium"
    # Eval 2026-12-03 (Flash-Lite, 12 scenarios x 2): low matched medium (22/24 vs 21/24,
    # safety 5.0 both) with 55% fewer thinking tokens; the triage agent stays at medium.
    thinking_knowledge: ThinkingLevel = "low"
    thinking_report: ThinkingLevel = "low"
    thinking_nutrition: ThinkingLevel = "low"
    thinking_general: ThinkingLevel = "low"
    thinking_extraction: ThinkingLevel = "high"
    thinking_estimate: ThinkingLevel = "low"
    thinking_summary: ThinkingLevel = "low"
    thinking_visit: ThinkingLevel = "medium"  # the doctor summary
    thinking_library: ThinkingLevel = "medium"

    # Thinking tokens count toward max_output_tokens on Gemini, so leave headroom.
    llm_max_output_tokens: int = 16384
    # Per-request timeout. Overloaded models can hang; we fail fast and use the fallback.
    llm_timeout_s: float = 40.0  # whole non-streaming call
    llm_first_chunk_timeout_s: float = 30.0  # streaming: first chunk must arrive by then
    # Start the next model alongside a slow one after this long (learned per model after a
    # few calls: 1.25 x its recent 90th percentile). 0 disables hedging.
    llm_hedge_after_s: float = Field(default=8.0, ge=0)
    # 1 = no same-model retry: on the free tier an overloaded model mostly times out again,
    # so failures go straight to MODEL_FALLBACK instead.
    llm_retry_attempts: int = 1

    # --- Database ---------------------------------------------------------------------
    database_url: str = "postgresql://inquiry:inquiry@localhost:5432/inquiry"
    db_pool_min_size: int = 2
    db_pool_max_size: int = 10
    db_pool_timeout_s: float = 10.0

    # --- Documents ----------------------------------------------------------------------
    max_upload_mb: int = 10
    max_pdf_pages: int = 30

    # --- Locale & safety --------------------------------------------------------------
    # English (US) by default. For mainland China use LOCALE=zh-CN, EMERGENCY_NUMBER=120,
    # CRISIS_HOTLINE=12356 (全国统一心理援助热线, all provinces since 2025-05-01).
    locale: str = "en-US"
    emergency_number: str = "911"
    crisis_hotline: str = "988"  # 988 Suicide & Crisis Lifeline (US)

    # --- Graph bounds -----------------------------------------------------------------
    max_hops: int = 2
    max_tool_rounds: int = 4
    recursion_limit: int = 25
    # "shared": every specialist DECLARES the union of all specialist tools (execution is
    # still limited per agent). Guarantees every function call in the shared history is
    # declared in every request. Switch to "per_agent" once `pytest -m live` confirms the
    # Gemini API accepts undeclared function calls in history.
    tool_declarations: Literal["shared", "per_agent"] = "per_agent"
    # Compaction: once a specialist request exceeds this many prompt tokens, older turns are
    # summarized and only the last `context_keep_turns` patient turns are sent verbatim.
    context_compact_tokens: int = Field(default=24000, ge=0)  # 0 = never compact
    context_keep_turns: int = Field(default=4, ge=2)
    # Prune the checkpoints of conversations inactive this many days to their latest one
    # (keeps the conversation; "Try again" stops working there). 0 = never prune.
    checkpoint_prune_days: int = Field(default=30, ge=0)
    # Keep a short, calm reply to a specialist's question with that specialist, skipping
    # the router call (red flags still run first; escalation words still go to the router).
    router_skip_follow_ups: bool = True

    # --- API --------------------------------------------------------------------------
    dev_default_user: str = "dev-user"
    # Authentication. "dev": trust the X-User-Id header (tests, local dev only).
    # "oidc": require a Bearer ID token from OIDC_ISSUER (Auth0) for OIDC_CLIENT_ID.
    auth_mode: Literal["dev", "oidc"] = "dev"
    oidc_issuer: str = ""  # e.g. https://<tenant>.us.auth0.com/
    oidc_client_id: str = ""
    # The React client (web/) signs in through its own Auth0 "Single Page Application"
    # (PKCE, no client secret), so its ID tokens name a second audience. Empty: only the
    # Streamlit client's OIDC_CLIENT_ID is accepted.
    oidc_spa_client_id: str = ""
    # Where the built React client lives (served at "/"); empty = <repo>/web/dist.
    web_dist: str = ""
    # Who may open the answer-quality page: verified emails (oidc) or user ids (dev).
    admin_emails: str = ""
    admin_users: str = "dev-user"
    # Per-user rate limits (0 disables one). A turn costs several model calls on a shared
    # free-tier quota; uploads and meal estimates cost one or more each.
    rate_turns_per_min: int = 10
    rate_turns_per_day: int = 200
    rate_uploads_per_day: int = 20
    rate_estimates_per_min: int = 20
    rate_estimates_per_day: int = 150
    run_lease_s: int = 180  # max time one chat turn may hold a session's run lease

    def model_for(self, role: LLMRole) -> str:
        return getattr(self, f"model_{role}") or self.model_default

    @property
    def llm_configured(self) -> bool:
        if self.gemini_backend == "vertex":
            return bool(self.vertex_project)
        return self.gemini_api_key is not None

    def genai_client_args(self) -> dict[str, object]:
        """Keyword arguments for `genai.Client` (model calls and embeddings alike)."""
        if self.gemini_backend == "vertex":
            return {
                "vertexai": True,
                "project": self.vertex_project,
                "location": self.vertex_location,
            }
        key = self.gemini_api_key.get_secret_value() if self.gemini_api_key else None
        return {"api_key": key}

    @property
    def fallback_models(self) -> tuple[str, ...]:
        return tuple(m.strip() for m in self.model_fallback.split(",") if m.strip())

    def thinking_for(self, role: LLMRole) -> ThinkingLevel:
        return getattr(self, f"thinking_{role}")


@lru_cache
def get_settings() -> Settings:
    return Settings()
