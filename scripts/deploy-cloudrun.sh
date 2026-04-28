#!/usr/bin/env bash
set -euo pipefail

visibility="${1:-public}"
service_name="${SERVICE_NAME:-my-agent-service}"
env_file="${ENV_FILE:-.env}"

if [[ -f "$env_file" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$env_file"
  set +a
fi

GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
GOOGLE_CLOUD_LOCATION="${GOOGLE_CLOUD_LOCATION:-$(gcloud config get-value run/region 2>/dev/null || true)}"
GOOGLE_CLOUD_LOCATION="${GOOGLE_CLOUD_LOCATION:-us-central1}"

if [[ -z "${GOOGLE_CLOUD_PROJECT:-}" || "$GOOGLE_CLOUD_PROJECT" == "(unset)" ]]; then
  echo "Missing GOOGLE_CLOUD_PROJECT. Add it to .env or run: gcloud config set project <project-id>" >&2
  exit 1
fi

if [[ -z "${GEMINI_API_KEY:-${GOOGLE_API_KEY:-}}" && -z "${GOOGLE_GENAI_USE_VERTEX:-${USE_VERTEX_AI:-}}" ]]; then
  echo "Missing image generation credentials. Set GEMINI_API_KEY/GOOGLE_API_KEY, or configure Vertex AI env vars." >&2
  exit 1
fi

runtime_env_file="$(mktemp)"
chmod 600 "$runtime_env_file"
cleanup() {
  rm -f "$runtime_env_file"
}
trap cleanup EXIT

{
  printf 'GOOGLE_CLOUD_PROJECT: "%s"\n' "$GOOGLE_CLOUD_PROJECT"
  printf 'GOOGLE_CLOUD_LOCATION: "%s"\n' "$GOOGLE_CLOUD_LOCATION"
  [[ -n "${GEMINI_API_KEY:-}" ]] && printf 'GEMINI_API_KEY: "%s"\n' "$GEMINI_API_KEY"
  [[ -n "${GOOGLE_API_KEY:-}" ]] && printf 'GOOGLE_API_KEY: "%s"\n' "$GOOGLE_API_KEY"
  [[ -n "${GOOGLE_GENAI_USE_VERTEX:-}" ]] && printf 'GOOGLE_GENAI_USE_VERTEX: "%s"\n' "$GOOGLE_GENAI_USE_VERTEX"
  [[ -n "${USE_VERTEX_AI:-}" ]] && printf 'USE_VERTEX_AI: "%s"\n' "$USE_VERTEX_AI"
  [[ -n "${GOOGLE_GENAI_USE_VERTEXAI:-}" ]] && printf 'GOOGLE_GENAI_USE_VERTEXAI: "%s"\n' "$GOOGLE_GENAI_USE_VERTEXAI"
  [[ -n "${GEMINI_IMAGE_EDIT_MODEL:-}" ]] && printf 'GEMINI_IMAGE_EDIT_MODEL: "%s"\n' "$GEMINI_IMAGE_EDIT_MODEL"
} > "$runtime_env_file"

auth_flag="--allow-unauthenticated"
if [[ "$visibility" == "private" ]]; then
  auth_flag="--no-allow-unauthenticated"
elif [[ "$visibility" != "public" ]]; then
  echo "Unknown visibility '$visibility'. Use 'public' or 'private'." >&2
  exit 1
fi

gcloud run deploy "$service_name" \
  --source . \
  --project "$GOOGLE_CLOUD_PROJECT" \
  --region "$GOOGLE_CLOUD_LOCATION" \
  --port 8080 \
  --memory "${CLOUD_RUN_MEMORY:-2Gi}" \
  --cpu "${CLOUD_RUN_CPU:-2}" \
  --concurrency "${CLOUD_RUN_CONCURRENCY:-1}" \
  --timeout "${CLOUD_RUN_TIMEOUT:-900}" \
  --max-instances "${CLOUD_RUN_MAX_INSTANCES:-1}" \
  --env-vars-file "$runtime_env_file" \
  "$auth_flag"
