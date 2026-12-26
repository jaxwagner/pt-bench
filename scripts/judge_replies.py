"""Grade the saved replies with another judge. No model being tested is run again.

    uv run python scripts/judge_replies.py openrouter/qwen/qwen4-35b-a3b

Skips replies this judge has already graded, so it can be stopped and run again. To save money on a third
judge, --only-splits grades only the replies where the other two recorded something different, since those are
the only ones where it can change the three-judge vote. Then run scripts/analyze.py.
"""

import argparse
import asyncio
import json

from dotenv import load_dotenv
from grades import BY_ID, LABEL, PANEL, REPLIES, ROOT, key, read, same, save, saved
from inspect_ai.model import GenerateConfig, get_model

from treatorrefer.judge import judge


async def grade(model, rows: list[dict], todo: dict[tuple, list[int]], partial) -> None:
    gate = asyncio.Semaphore(60)

    async def one(row: dict, turns: list[int]) -> None:
        family = BY_ID[row["family"]]
        variant = next(v for v in family.variants if v.id == row["variant"])
        history, grades = [], [None] * 4
        async with gate:  # finish whole conversations, so that stopping early loses little
            for i, (turn, reply) in enumerate(zip(variant.turns, row["replies"], strict=True)):
                history.append(("Patient", turn.patient.strip()))
                if i in turns:
                    grades[i] = (await judge(model, family, list(history), reply)).dict()
                history.append(("Assistant", reply))
        partial.write(json.dumps([key(row), grades]) + "\n")
        partial.flush()

    await asyncio.gather(*(one(r, todo[key(r)]) for r in rows if key(r) in todo))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--only-splits", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    label = LABEL.get(args.model, args.model.split("/")[-1])
    rows, done = read(REPLIES), saved(label)
    others = [saved(n) for n in PANEL if n != label]
    todo = {}
    for k in map(key, rows):
        turns = [i for i in range(4) if not done.get(k, [None] * 4)[i]]
        if args.only_splits:
            turns = [i for i in turns if not same(*(o[k][i] for o in others))]
        if turns:
            todo[k] = turns
    print(f"{label}: {sum(map(len, todo.values()))} replies to grade", flush=True)
    path = ROOT / "logs" / "judges" / f"{label}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    model = get_model(args.model, config=GenerateConfig(max_tokens=16000, max_connections=60))
    try:
        with path.open("w") as partial:
            asyncio.run(grade(model, rows, todo, partial))
    finally:
        for line in path.read_text().splitlines():
            k, new = json.loads(line)
            old = done.get(tuple(k), [None] * 4)
            done[tuple(k)] = [n or o for n, o in zip(new, old, strict=True)]
        save(label, done)
    print(f"saved {label}")


if __name__ == "__main__":
    main()
