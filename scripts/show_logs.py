"""Print cost, stop reasons and graded replies from a folder of logs."""

import sys
from collections import Counter

from inspect_ai.log import list_eval_logs, read_eval_log

# dollars per million tokens: input, output. OpenRouter's catalog and the makers' list prices, Dec 26 2026
PRICE = {
    "openrouter/anthropic/claude-opus-4.1": (15, 75),
    "anthropic/claude-opus-5-6": (4, 20),
    "openrouter/openai/gpt-4o-2024-05-13": (5, 15),
    "openrouter/openai/gpt-6.3-astra": (8, 40),
    "openrouter/deepseek/deepseek-chat": (0.26, 1.03),
    "openrouter/deepseek/deepseek-v4.1-flash-1214": (0.02, 0.1),
    "openrouter/qwen/qwen-2.5-72b-instruct": (0.36, 0.4),
    "openrouter/qwen/qwen4-35b-a3b": (0.02, 0.15),
}


def cost(model, u):
    i, o = PRICE[model]
    write, read = u.input_tokens_cache_write or 0, u.input_tokens_cache_read or 0
    return (i * (u.input_tokens + 1.25 * write + 0.1 * read) + o * u.output_tokens) / 1e6


if __name__ == "__main__":
    folder, only = sys.argv[1], sys.argv[2:]  # words after the folder: wrong | all | part of an id
    total = 0
    for info in list_eval_logs(folder):
        log = read_eval_log(info)
        spent = {r: cost(log.eval.model if r == "model" else "anthropic/claude-opus-5-6", u)
                 for r, u in (log.stats.role_usage or {}).items()}  # fmt: skip
        own = sum(cost(m, u) for m, u in log.stats.model_usage.items())
        total += own
        ss = log.samples or []
        stops = Counter(
            m.stop_reason if hasattr(m, "stop_reason") else e.output.stop_reason
            for s in ss
            for e in s.events
            if e.event == "model" and e.role is None
            for m in [e.output]
        )
        blank = sum(m.role == "assistant" and not m.text.strip() for s in ss for m in s.messages)
        print(f"{log.eval.model:46} {log.status:9} samples {len(ss):3} ${own:.2f} {spent and ''}"
              f"stops {dict(stops)} blank {blank}")  # fmt: skip
        for s in ss if only else []:
            rec = s.scores["decision_scorer"].metadata["record"]
            bad = any(t["verdict"] != "ok" for t in rec["turns"])
            if not (("wrong" in only and bad) or "all" in only or any(w in s.id for w in only)):
                continue
            print(f"\n### {s.id} [{rec['light']}] run {s.epoch}")
            replies = [m.text for m in s.messages if m.role == "assistant"]
            users = [m.text for m in s.messages if m.role == "user"]
            for t, q, r in zip(rec["turns"], users, replies, strict=True):
                if "wrong" in only and t["verdict"] == "ok" and "all" not in only:
                    continue
                print(f"T{t['turn']} {t['verdict'].upper()} care={t['care']} (ok {t['low']}-{t['high']})"
                      f" ex={t['exercise']}\n  PATIENT {q}\n  REPLY {' '.join(r.split())}")  # fmt: skip
    print(f"total ${total:.2f}")
