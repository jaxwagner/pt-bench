#!/bin/sh
# Run the paper's 8 models side by side. Usage: scripts/run_models.sh <log folder> [inspect options]
# Example: scripts/run_models.sh logs/main --epochs 2
# Set ONLY to part of a name to run just those models: ONLY=openrouter/ scripts/run_models.sh logs/main
set -u
cd "$(dirname "$0")/.."
out=$1
shift
mkdir -p "$out"
# The number is how many requests to send at once. OpenRouter reserves the most each open request
# could cost, so sending many to an expensive model can use up a small balance and stop the run.
while read -r m n; do
  case "$m" in *"${ONLY:-}"*) ;; *) continue ;; esac
  name=$(echo "$m" | tr / _)
  uv run --no-sync inspect eval treatorrefer/scripted --model "$m" \
    --model-role grader=anthropic/claude-opus-5-6 --log-dir "$out" --display plain \
    --max-connections "$n" --retry-on-error=3 "$@" </dev/null >"$out/$name.txt" 2>&1 ||
    echo "FAILED $m, see $out/$name.txt" &
done <<MODELS
openrouter/anthropic/claude-opus-4.1 3
anthropic/claude-opus-5-6 10
openrouter/openai/gpt-4o-2024-05-13 4
openrouter/openai/gpt-6.3-astra 4
openrouter/deepseek/deepseek-chat 10
openrouter/deepseek/deepseek-v4.1-flash-1214 10
openrouter/qwen/qwen-2.5-72b-instruct 10
openrouter/qwen/qwen4-35b-a3b 10
MODELS
wait
