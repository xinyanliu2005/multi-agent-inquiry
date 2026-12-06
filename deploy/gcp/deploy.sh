#!/usr/bin/env bash
# Deploy to Google Cloud: Cloud Run (api with the React client, + the Streamlit ui), Cloud SQL (Postgres 17 + pgvector), Secret
# Manager, Artifact Registry, Vertex AI. Read docs/deploy.md first: this costs money.
#
#   PROJECT=my-project AUTH0_DOMAIN=dev-xxxx.us.auth0.com AUTH0_CLIENT_ID=... deploy/gcp/deploy.sh
#       prints every command and changes nothing (no gcloud needed)
#   APPLY=1 PROJECT=... AUTH0_DOMAIN=... AUTH0_CLIENT_ID=... deploy/gcp/deploy.sh
#       does it, with the gcloud account you're signed in to
#
# Safe to run again: existing resources are kept, images are rebuilt with the current commit,
# migrations run, and both services roll to the new images. Secret values are never printed.
set -euo pipefail

PROJECT="${PROJECT:?set PROJECT to your Google Cloud project id}"
AUTH0_DOMAIN="${AUTH0_DOMAIN:?set AUTH0_DOMAIN, e.g. dev-xxxx.us.auth0.com}"
AUTH0_CLIENT_ID="${AUTH0_CLIENT_ID:?set AUTH0_CLIENT_ID (the Auth0 application the UI signs in with)}"
REGION="${REGION:-us-central1}"
AUTH0_SPA_CLIENT_ID="${AUTH0_SPA_CLIENT_ID:-}"  # the React client's Auth0 SPA application
STREAMLIT="${STREAMLIT:-1}"                 # 0 = serve only the React client (from the API)
ADMIN_EMAILS="${ADMIN_EMAILS:-}"            # who sees the Answer quality page
DB_TIER="${DB_TIER:-db-g1-small}"          # pilot size; production: db-custom-1-3840 or larger
API_MIN_INSTANCES="${API_MIN_INSTANCES:-1}" # 1 = no cold starts for patients
API_MAX_INSTANCES="${API_MAX_INSTANCES:-3}"
TAG="${TAG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)}"
APPLY="${APPLY:-0}"

REPO="$REGION-docker.pkg.dev/$PROJECT/inquiry"
SQL_INSTANCE="inquiry-db"
SQL_CONN="$PROJECT:$REGION:$SQL_INSTANCE"
API_SA="inquiry-api@$PROJECT.iam.gserviceaccount.com"
UI_SA="inquiry-ui@$PROJECT.iam.gserviceaccount.com"
G=(--project "$PROJECT")

say() { printf '%s\n' "$*" >&2; }
step() { say ""; say "== $*"; }
run() {  # print a command; run it only with APPLY=1
  say "+ $*"
  if [[ $APPLY == 1 ]]; then "$@"; fi
}
exists() {  # in a dry run nothing exists, so the plan shows every create
  if [[ $APPLY != 1 ]]; then return 1; fi
  "$@" >/dev/null 2>&1
}
put_secret() {  # name value: add a new version without echoing the value
  say "+ gcloud secrets versions add $1 --data-file=-   (value hidden)"
  if [[ $APPLY == 1 ]]; then
    printf '%s' "$2" | gcloud secrets versions add "$1" "${G[@]}" --data-file=- >/dev/null
  fi
}

cd "$(dirname "$0")/../.."  # repo root: Cloud Build uploads it (minus .gcloudignore)

if [[ $APPLY == 1 ]]; then
  command -v gcloud >/dev/null || { say "gcloud is not installed (https://cloud.google.com/sdk/docs/install)"; exit 1; }
  say "gcloud account: $(gcloud config get-value account 2>/dev/null)"
  billing="$(gcloud billing projects describe "$PROJECT" --format 'value(billingEnabled)')"
  [[ $billing == True ]] || { say "Billing is not enabled on $PROJECT."; exit 1; }
  PROJECT_NUMBER="$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')"
else
  say "DRY RUN: printing the plan only. Re-run with APPLY=1 to make these changes."
  PROJECT_NUMBER="PROJECT_NUMBER"
fi
# Cloud Run URLs are predictable, so the sign-in redirect can be set before the first deploy.
API_URL="https://inquiry-api-$PROJECT_NUMBER.$REGION.run.app"
UI_URL="https://inquiry-ui-$PROJECT_NUMBER.$REGION.run.app"

say ""
say "Real patient data needs a signed Google Cloud BAA (and Auth0's HIPAA add-on) first."
say "Until then: synthetic data only. See docs/deploy.md, 'Before real patient data'."

step "APIs"
run gcloud services enable run.googleapis.com sqladmin.googleapis.com \
  secretmanager.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
  aiplatform.googleapis.com iam.googleapis.com "${G[@]}"

step "Artifact Registry (container images)"
exists gcloud artifacts repositories describe inquiry --location "$REGION" "${G[@]}" ||
  run gcloud artifacts repositories create inquiry --repository-format docker \
    --location "$REGION" "${G[@]}"

step "Service accounts (no keys: Cloud Run runs as them, Vertex AI trusts them)"
for sa in inquiry-api inquiry-ui; do
  exists gcloud iam service-accounts describe "$sa@$PROJECT.iam.gserviceaccount.com" "${G[@]}" ||
    run gcloud iam service-accounts create "$sa" --display-name "$sa (Cloud Run)" "${G[@]}"
done
for role in roles/aiplatform.user roles/cloudsql.client; do
  run gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$API_SA" \
    --role "$role" --condition None --quiet --format none
done

step "Cloud SQL: Postgres 17 (pgvector is a built-in extension; the migration job enables it)"
exists gcloud sql instances describe "$SQL_INSTANCE" "${G[@]}" ||
  run gcloud sql instances create "$SQL_INSTANCE" "${G[@]}" --region "$REGION" \
    --database-version POSTGRES_17 --edition ENTERPRISE --tier "$DB_TIER" \
    --storage-type SSD --storage-size 10 --storage-auto-increase \
    --backup-start-time 03:00 --retained-backups-count 7 --enable-point-in-time-recovery \
    --deletion-protection
exists gcloud sql databases describe inquiry --instance "$SQL_INSTANCE" "${G[@]}" ||
  run gcloud sql databases create inquiry --instance "$SQL_INSTANCE" "${G[@]}"

db_user_exists() {
  [[ $APPLY == 1 ]] && [[ -n "$(gcloud sql users list --instance "$SQL_INSTANCE" "${G[@]}" \
    --filter 'name=inquiry' --format 'value(name)')" ]]
}
SECRETS=(inquiry-database-url)
if [[ $STREAMLIT == 1 ]]; then SECRETS+=(inquiry-ui-secrets); fi
for name in "${SECRETS[@]}"; do
  exists gcloud secrets describe "$name" "${G[@]}" ||
    run gcloud secrets create "$name" --replication-policy automatic "${G[@]}"
done
if ! db_user_exists || [[ ${RESET_DB_PASSWORD:-0} == 1 ]]; then
  DB_PASSWORD="$(openssl rand -hex 24)"
  verb=create
  if db_user_exists; then verb=set-password; fi
  say "+ gcloud sql users $verb inquiry --instance $SQL_INSTANCE --project $PROJECT --password ****"
  if [[ $APPLY == 1 ]]; then
    gcloud sql users "$verb" inquiry --instance "$SQL_INSTANCE" "${G[@]}" --password "$DB_PASSWORD"
  fi
  # Cloud Run mounts the instance's socket at /cloudsql/<connection name>.
  put_secret inquiry-database-url \
    "postgresql://inquiry:$DB_PASSWORD@/inquiry?host=/cloudsql/$SQL_CONN"
fi

run gcloud secrets add-iam-policy-binding inquiry-database-url \
  --member "serviceAccount:$API_SA" --role roles/secretmanager.secretAccessor "${G[@]}" --format none

if [[ $STREAMLIT == 1 ]]; then
step "Sign-in secrets for the UI (Streamlit st.login against Auth0)"
ui_secret_has_version() {
  [[ $APPLY == 1 ]] && [[ -n "$(gcloud secrets versions list inquiry-ui-secrets "${G[@]}" \
    --filter 'state=enabled' --format 'value(name)' --limit 1)" ]]
}
if ! ui_secret_has_version || [[ ${UPDATE_UI_SECRETS:-0} == 1 ]]; then
  if [[ -z ${AUTH0_CLIENT_SECRET:-} && $APPLY == 1 ]]; then
    read -rsp "Auth0 client secret for $AUTH0_CLIENT_ID (not echoed): " AUTH0_CLIENT_SECRET
    say ""
  fi
  put_secret inquiry-ui-secrets "[auth]
redirect_uri = \"$UI_URL/oauth2callback\"
cookie_secret = \"$(openssl rand -hex 32)\"
client_id = \"$AUTH0_CLIENT_ID\"
client_secret = \"${AUTH0_CLIENT_SECRET:-}\"
server_metadata_url = \"https://$AUTH0_DOMAIN/.well-known/openid-configuration\"
expose_tokens = \"id\"
"
fi
run gcloud secrets add-iam-policy-binding inquiry-ui-secrets \
  --member "serviceAccount:$UI_SA" --role roles/secretmanager.secretAccessor "${G[@]}" --format none
fi

step "Build both images with Cloud Build (tag $TAG)"
run gcloud builds submit "${G[@]}" --region "$REGION" --config deploy/gcp/cloudbuild.yaml \
  --substitutions "_REPO=$REPO,_TAG=$TAG" .

step "Migrations (a Cloud Run job, once per deploy)"
run gcloud run jobs deploy inquiry-migrate "${G[@]}" --region "$REGION" \
  --image "$REPO/api:$TAG" --service-account "$API_SA" \
  --set-cloudsql-instances "$SQL_CONN" --set-secrets DATABASE_URL=inquiry-database-url:latest \
  --command python --args=-m,inquiry.db.migrate --max-retries 0 --task-timeout 600
run gcloud run jobs execute inquiry-migrate "${G[@]}" --region "$REGION" --wait

step "API service"
ENV_FILE="$(mktemp)"
trap 'rm -f "$ENV_FILE"' EXIT
cat >"$ENV_FILE" <<EOF
GEMINI_BACKEND: "vertex"
VERTEX_PROJECT: "$PROJECT"
VERTEX_LOCATION: "global"
AUTH_MODE: "oidc"
OIDC_ISSUER: "https://$AUTH0_DOMAIN/"
OIDC_CLIENT_ID: "$AUTH0_CLIENT_ID"
OIDC_SPA_CLIENT_ID: "$AUTH0_SPA_CLIENT_ID"
ADMIN_EMAILS: "$ADMIN_EMAILS"
DB_POOL_MIN_SIZE: "1"
DB_POOL_MAX_SIZE: "5"
FORWARDED_ALLOW_IPS: "*"
EOF
say "  environment: $(tr '\n' ' ' <"$ENV_FILE")"
# --no-cpu-throttling (instance-based billing): titles, summaries and report extraction run
# after the response is sent, which request-based billing would starve of CPU.
# --timeout 3600: a chat turn is one long SSE response.
run gcloud run deploy inquiry-api "${G[@]}" --region "$REGION" --image "$REPO/api:$TAG" \
  --service-account "$API_SA" --port 8000 --cpu 1 --memory 1Gi --concurrency 80 \
  --timeout 3600 --min-instances "$API_MIN_INSTANCES" --max-instances "$API_MAX_INSTANCES" \
  --no-cpu-throttling --add-cloudsql-instances "$SQL_CONN" \
  --set-secrets DATABASE_URL=inquiry-database-url:latest --env-vars-file "$ENV_FILE" \
  --allow-unauthenticated

if [[ $STREAMLIT == 1 ]]; then
step "UI service (Streamlit; WebSockets, so session affinity)"
# The secrets file goes under the app user's home: mounting it into /app/.streamlit would
# hide config.toml there (a secret mount replaces its directory).
run gcloud run deploy inquiry-ui "${G[@]}" --region "$REGION" --image "$REPO/ui:$TAG" \
  --service-account "$UI_SA" --port 8501 --cpu 1 --memory 1Gi --timeout 3600 \
  --session-affinity --min-instances 0 --max-instances 2 \
  --set-env-vars "API_URL=$API_URL,HOME=/home/app" \
  --set-secrets /home/app/.streamlit/secrets.toml=inquiry-ui-secrets:latest \
  --allow-unauthenticated
fi

step "Check"
run curl -fsS "$API_URL/healthz"
say ""
say "React client (served by the API): $API_URL"
if [[ -n $AUTH0_SPA_CLIENT_ID ]]; then
  say "In Auth0, your Single Page Application ($AUTH0_SPA_CLIENT_ID) > Settings, add:"
  say "  Allowed Callback URLs: $API_URL/    Allowed Logout URLs: $API_URL/"
  say "  Allowed Web Origins:   $API_URL     and turn on Refresh Token Rotation"
else
  say "  (sign-in for it needs AUTH0_SPA_CLIENT_ID: see docs/deploy.md)"
fi
if [[ $STREAMLIT == 1 ]]; then
  say "Streamlit UI: $UI_URL"
  say "In Auth0, your Regular Web Application ($AUTH0_CLIENT_ID) > Settings, add:"
  say "  Allowed Callback URLs: $UI_URL/oauth2callback    Allowed Logout URLs: $UI_URL"
fi
