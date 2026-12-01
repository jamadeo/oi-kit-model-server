#!/usr/bin/env bash
# Smoke-test a running oi-kit-model-server.
# Usage: scripts/smoke.sh [base_url] [model_id]
set -euo pipefail

BASE="${1:-http://127.0.0.1:8080}"
MODEL="${2:-qwen3.5-9b}"

echo "== healthz"
curl -fsS "$BASE/healthz"
echo

echo "== models"
curl -fsS "$BASE/v1/models" | python3 -m json.tool

echo "== non-streaming chat"
curl -fsS "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: pong\"}],\"max_tokens\":16,\"temperature\":0}" \
  | python3 -m json.tool

echo "== streaming chat (first + last chunks)"
curl -fsSN "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":[{\"role\":\"user\",\"content\":\"Count 1 to 3, comma separated.\"}],\"max_tokens\":24,\"temperature\":0}" \
  | grep '^data:' | sed -n '1p;$p'

echo "== streaming tool call"
curl -fsSN "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in San Francisco? Use the get_weather tool.\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get current weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"max_tokens\":128,\"temperature\":0}" \
  | grep -o '"tool_calls".*' | head -1

echo "OK"
