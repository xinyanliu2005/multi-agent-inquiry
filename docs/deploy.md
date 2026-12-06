# Deploying: paid Gemini access and hosting

How to move off the free tier and onto a hosted setup. Everything here is ready to run, but
nothing has been deployed: it needs your Google Cloud account, and it costs money.

**Recommendation:** Google Cloud. Cloud Run serves the API and the UI, Cloud SQL runs Postgres 17
with pgvector, Secret Manager holds the two secrets, and Vertex AI answers. One project, one
bill, and one Business Associate Agreement (BAA) covers the model, the database and the hosting.
No API key exists in production: Cloud Run runs as a service account, and Vertex AI trusts it.

```
 browser ──HTTPS──► Cloud Run: inquiry-api (FastAPI + graph, React client at /)
 browser ──HTTPS──► Cloud Run: inquiry-ui (Streamlit, optional) ──HTTPS──► inquiry-api
                        │ secrets.toml (Secret Manager)              │ DATABASE_URL (Secret Manager)
                        └── Auth0 sign-in                            ├── Cloud SQL socket ──► Postgres 17 + pgvector
                                                                     └── service account ──► Vertex AI (Gemini)
 Cloud Run job inquiry-migrate: runs `python -m inquiry.db.migrate` once per deploy
```

## 1. Paid model access: two routes

| | Gemini API with billing | Vertex AI |
|---|---|---|
| Change | Turn on billing for the API key's project in AI Studio | `GEMINI_BACKEND=vertex`, `VERTEX_PROJECT`, `VERTEX_LOCATION=global` |
| Code | None | Built: `llm/client.py`, `llm/embeddings.py`, `documents/pipeline.py` |
| Sign-in | API key | Application Default Credentials (no key) |
| Report PDFs | Files API, re-uploaded after 48 h | Sent inline with each request (Vertex has no Files API) |
| Data use | Paid-tier prompts aren't used to improve Google's products | Same, under Google Cloud's terms |
| HIPAA BAA | Not covered | Covered under Google Cloud's BAA ([Google's HIPAA page](https://docs.cloud.google.com/security/compliance/hipaa)) |

So the Gemini API with billing buys speed and quota, but still only synthetic data. Real patients
need Vertex AI under a signed BAA.

**What changes on Vertex AI.** Same model ids, same thinking levels, same embeddings
(`gemini-embedding-001` at 768 dimensions, so the 0.77 recall cutoff carries over). Report PDFs
travel inline: Vertex caps a whole request at 20 MB, and base64 adds a third, so the
10 MB `MAX_UPLOAD_MB` fits (startup warns if it's raised past about 14 MB). A report uploaded under
the Gemini API keeps its stored bytes, so switching backends needs no migration: old Files API
references are ignored and the bytes are sent instead. Missing or expired Google credentials
show up as the "not configured" reply, logged as `llm.credentials`.

**Try Vertex AI locally before deploying** (it bills the project):

```bash
gcloud auth application-default login                 # your own account
gcloud services enable aiplatform.googleapis.com --project YOUR_PROJECT
# in .env:  GEMINI_BACKEND=vertex  VERTEX_PROJECT=YOUR_PROJECT  VERTEX_LOCATION=global
uv run pytest -m live                                 # history replay, uploads, embeddings
uv run python evals/run_quality.py                    # pick models with paid-tier numbers
```

**Then choose the models again.** The free tier made Flash unmeasurable (queued 52–280 s or 503),
which is why the specialists run on Flash-Lite. On a paid tier, run the answer-quality eval with
its default `--configs` (Flash-Lite and Flash, each at `low` and `medium`) and pick from the
results. Until then the defaults stay as they are. The free-tier tuning (`LLM_FIRST_CHUNK_TIMEOUT_S`,
hedging, the fallback chain) is harmless on a paid tier, since it only triggers when a model is slow.

## 2. Hosting on Google Cloud

### Before you start

- A Google Cloud project with billing enabled, and `gcloud` installed and signed in
  (`gcloud auth login`). You need Owner or Editor on the project.
- The Auth0 application the UI already uses (domain, client id, client secret).
- Rough cost at pilot scale, before Gemini usage: the API kept warm (1 vCPU, 1 GiB, one
  instance always on) about $45–50 a month after Cloud Run's free tier; the UI scales to zero, so
  a few dollars; Cloud SQL `db-g1-small` about $26–37 a month plus storage. **About $80–100 a
  month.** These are indicative: check [Cloud Run pricing](https://cloud.google.com/run/pricing)
  and [Cloud SQL pricing](https://cloud.google.com/sql/pricing) for your region. `db-g1-small` is
  shared-core and has no SLA; use `DB_TIER=db-custom-1-3840` or larger for production.

### Deploy

```bash
# 1. See the plan: prints every command, changes nothing, works without gcloud
PROJECT=your-project AUTH0_DOMAIN=dev-xxxx.us.auth0.com AUTH0_CLIENT_ID=... deploy/gcp/deploy.sh

# 2. Do it (asks for the Auth0 client secret without echoing it)
APPLY=1 PROJECT=your-project AUTH0_DOMAIN=dev-xxxx.us.auth0.com AUTH0_CLIENT_ID=... \
  AUTH0_SPA_CLIENT_ID=... ADMIN_EMAILS=you@example.com deploy/gcp/deploy.sh
```

[`deploy/gcp/deploy.sh`](../deploy/gcp/deploy.sh) does, in order:

1. Enables the APIs (Cloud Run, Cloud SQL, Secret Manager, Artifact Registry, Cloud Build, Vertex AI).
2. Creates an Artifact Registry repository and two service accounts. The API's account gets
   `aiplatform.user` and `cloudsql.client`. Each account can read only its own secret.
3. Creates Cloud SQL Postgres 17 (Enterprise edition, SSD, daily backups kept 7 days,
   point-in-time recovery, deletion protection), the `inquiry` database, and a user with a random
   password. The password is never printed and goes straight into the `inquiry-database-url`
   secret, a Unix-socket URL (`?host=/cloudsql/<connection name>`).
4. Writes the UI's `secrets.toml` (Auth0 settings, a fresh cookie secret, and the redirect URL,
   which is predictable before the first deploy) into the `inquiry-ui-secrets` secret.
5. Builds both images with Cloud Build ([`cloudbuild.yaml`](../deploy/gcp/cloudbuild.yaml)).
   [`.gcloudignore`](../.gcloudignore) keeps `.env`, `secrets.toml`, virtualenvs and local data
   out of the upload.
6. Runs migrations as a Cloud Run job. The LangGraph store setup enables pgvector, which Cloud
   SQL ships as an extension.
7. Deploys the API: Vertex AI, `AUTH_MODE=oidc`, pool size 5, one instance always warm, up to 3,
   instance-based billing, and a 60-minute request timeout.
8. Deploys the Streamlit UI, unless `STREAMLIT=0`. The React client needs no service of its own:
   the API image builds it and serves it at `/`. Streamlit runs with session affinity for its WebSocket. It scales to zero, and
   `secrets.toml` is mounted under the app user's home.
9. Calls `/healthz` and prints both URLs plus the two Auth0 settings to add (callback and logout URL).

Run it again to ship a new version: existing resources are kept, the images are rebuilt from the
current commit, migrations run, and both services roll over. `RESET_DB_PASSWORD=1` rotates the
database password, and `UPDATE_UI_SECRETS=1` rewrites the sign-in secrets.

### After the first deploy

1. In Auth0, add the URLs the script prints. **React client:** create a Single Page Application
   (pass its id as `AUTH0_SPA_CLIENT_ID`). Set its Allowed Callback URL and Allowed Logout URL to the
   API's address with a trailing `/`, its Allowed Web Origin to the API's address, and turn on
   Refresh Token Rotation. **Streamlit** (unless `STREAMLIT=0`): in the Regular Web Application, add
   the callback (`…/oauth2callback`) and logout URLs.
2. Open the UI URL, sign in, and send a synthetic message. Upload a synthetic report (the
   `tests/pdfgen.py` ones), then open "Answer quality" as an admin.
3. Logs: `gcloud run services logs read inquiry-api --region us-central1`. Lines carry ids,
   kinds and timings, never patient text (invariant 16).

### Why the settings are what they are

- **Instance-based billing (`--no-cpu-throttling`) on the API.** Titles, summaries and report
  extraction run after the response is sent. Request-based billing gives an instance CPU only
  while a request is open, so that work would stall.
- **One instance always warm.** A cold start opens the pool and compiles the graph, which costs
  seconds on a patient's first message. Set `API_MIN_INSTANCES=0` to save about $45 a month on
  a demo.
- **Pool size 5 × up to 3 instances, plus the migration job,** stays well under `db-g1-small`'s
  connection limit. Raise `API_MAX_INSTANCES` together with the database tier.
- **Shutdown.** Cloud Run gives a stopping instance 10 seconds after SIGTERM. The app waits up
  to 30 s for running turns, so a turn longer than 10 s can be cut off during a rollout. The run
  lease expires on its own, and the patient sees an error and can press "Try again". Before
  heavier traffic, move long background work to Cloud Tasks.
- **Public endpoints, app-level sign-in.** Both services allow unauthenticated requests at the
  Cloud Run layer, because Auth0 tokens do the checking (`AUTH_MODE=oidc`; the API verifies the ID
  token on every request). Cloud Run's own IAM sign-in would claim the `Authorization` header the
  app uses. If an organization policy blocks `--allow-unauthenticated`, an admin has to allow it
  for these two services.
- **MedlinePlus limits.** NLM allows 85 requests a minute per IP, and the app caps each process at
  80. Cloud Run instances share egress IPs, so with several API instances lower that cap or add a
  shared cache.

### Before real patient data

- [ ] Accept the Google Cloud BAA (in the console, or through Google's sales team) and use only
      covered services. Cloud Run, Cloud SQL, Secret Manager, Cloud Logging and Vertex AI are on the list;
      confirm against Google's current covered-products list.
- [ ] Auth0's HIPAA BAA add-on (paid plan), or another identity provider under a BAA.
- [ ] `GEMINI_BACKEND=vertex` (the deploy script sets it), so no request goes to the Gemini API.
- [ ] Review Google's [HIPAA implementation guide](https://docs.cloud.google.com/security/compliance/hipaa):
      audit logs (Data Access logs for Cloud SQL and Vertex AI), and customer-managed encryption
      keys and VPC Service Controls if your risk review asks for them.
- [ ] A data-processing review (HIPAA in the US, PIPL for patients in China), a privacy notice,
      and a retention policy (`CHECKPOINT_PRUNE_DAYS`, backups kept 7 days).
- [ ] Replace the shared-core database with a dedicated tier (an SLA), and consider high
      availability (`--availability-type REGIONAL`).

### Remove everything

These commands delete data permanently. Run them yourself, one at a time:

```bash
gcloud run services delete inquiry-ui --region us-central1
gcloud run services delete inquiry-api --region us-central1
gcloud run jobs delete inquiry-migrate --region us-central1
gcloud sql instances patch inquiry-db --no-deletion-protection && gcloud sql instances delete inquiry-db
gcloud secrets delete inquiry-database-url && gcloud secrets delete inquiry-ui-secrets
gcloud artifacts repositories delete inquiry --location us-central1
```

## 3. What has been checked, and what hasn't

- **Checked here:** the Vertex client sends requests to
  `aiplatform.googleapis.com/…/projects/<project>/locations/global/publishers/google/models/<model>`
  and sends PDFs as inline base64 with no upload call (a test over a mocked transport, with
  injected credentials); unusable credentials become a config error, including on streamed
  turns; an old Files API reference is ignored after a switch; and the deploy script passes
  `bash -n` and prints the full plan in a dry run.
- **Not checked (needs your project):** a live Vertex AI call, a Cloud Build run, and the deploy
  itself. The first `APPLY=1` run and `uv run pytest -m live` with `GEMINI_BACKEND=vertex` are
  those checks.
