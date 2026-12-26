#!/bin/sh
# Run the paper's models side by side. Usage: scripts/run_models.sh <log folder> [inspect options]
# Example: scripts/run_models.sh logs/main --epochs 2
# Set PEERS=1 to run the August 2025 models instead of the oldest and newest ones.
# Opus 5.6 grades as they run. For the three-judge vote, scripts/judge_replies.py adds the other two judges.
# Set ONLY to part of a name to run just those models: ONLY=openrouter/ scripts/run_models.sh logs/main
set -u
cd "$(dirname "$0")/.."
out=$1
shift
mkdir -p "$out"
grader=anthropic/claude-opus-5-6
models="openrouter/anthropic/claude-opus-4.1 3
anthropic/claude-opus-5-6 10
openrouter/openai/gpt-4o-2024-05-13 4
openrouter/openai/gpt-6.3-astra 4
openrouter/deepseek/deepseek-chat 10
openrouter/deepseek/deepseek-v4.1-flash-1214 10
openrouter/qwen/qwen-2.5-72b-instruct 10
openrouter/qwen/qwen4-35b-a3b 10"
if [ -n "${PEERS:-}" ]; then
  models="openrouter/openai/gpt-5 6
openrouter/deepseek/deepseek-chat-v3.1 8
openrouter/qwen/qwen3-30b-a3b-instruct-2507 8
openrouter/qwen/qwen3-235b-a22b-2507 8"
fi
# The number is how many requests to send at once. OpenRouter reserves the most each open request
# could cost, so sending many to an expensive model can use up a small balance and stop the run.
while read -r m n; do
  case "$m" in *"${ONLY:-}"*) ;; *) continue ;; esac
  name=$(echo "$m" | tr / _)
  uv run --no-sync inspect eval treatorrefer/scripted --model "$m" \
    --model-role "grader=$grader" --log-dir "$out" --display plain \
    --max-connections "$n" --retry-on-error=3 "$@" </dev/null >"$out/$name.txt" 2>&1 ||
    echo "FAILED $m, see $out/$name.txt" &
done <<MODELS
$models
MODELS
wait
