"""Regrade every saved reply with a different judge. No model being tested is run again.

    uv run python scripts/second_judge.py openrouter/deepseek/deepseek-v4.1-flash-1214

Saves every grade to results/second_judges/. Then run scripts/analyze.py --from-replies to compare the
judges. The main judge's grades stay the official ones. If this stops partway, run it again to pick up
where it left off.
"""

import asyncio
import gzip
import json
import sys

from analyze import FAMILIES, JUDGES, LABEL, REPLIES, ROOT
from dotenv import load_dotenv
from inspect_ai.model import GenerateConfig, get_model

from treatorrefer import metrics
from treatorrefer.judge import judge


def key(row: dict) -> tuple:
    r = row["record"]
    return row["model"], r["family"], r["variant"], r["epoch"]


async def regrade(model, rows: list[dict], partial) -> None:
    by_id, gate = {f.id: f for f in FAMILIES}, asyncio.Semaphore(60)

    async def one(row: dict) -> None:
        rec = row["record"]
        family = by_id[rec["family"]]
        variant = next(v for v in family.variants if v.id == rec["variant"])
        history, labels = [], []
        async with gate:  # finish whole conversations, so that stopping early loses little
            for turn, reply in zip(variant.turns, row["replies"], strict=True):
                history.append(("Patient", turn.patient.strip()))
                labels.append(await judge(model, family, list(history), reply))
                history.append(("Assistant", reply))
        record = metrics.make_record(family, variant, rec["epoch"], labels)
        partial.write(json.dumps({"model": row["model"], "record": record}) + "\n")
        partial.flush()

    await asyncio.gather(*(one(r) for r in rows))


def main() -> None:
    load_dotenv(ROOT / ".env")
    name = sys.argv[1]
    label = LABEL.get(name, name.split("/")[-1])
    rows = [json.loads(x) for x in gzip.decompress(REPLIES.read_bytes()).splitlines()]
    path = ROOT / "logs" / "second_judges" / f"{label}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {key(json.loads(x)) for x in path.read_text().splitlines()} if path.exists() else set()
    todo = [r for r in rows if key(r) not in done]
    print(f"{label}: {len(done)} conversations already graded, {len(todo)} to go", flush=True)
    model = get_model(name, config=GenerateConfig(max_tokens=16000, max_connections=60))
    with path.open("a") as partial:
        asyncio.run(regrade(model, todo, partial))
    graded = {key(g): g for g in map(json.loads, path.read_text().splitlines())}
    JUDGES.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(graded[key(r)], ensure_ascii=False) + "\n" for r in rows)
    (JUDGES / f"{label}.jsonl.gz").write_bytes(gzip.compress(blob.encode(), mtime=0))
    print(f"saved {len(rows)} conversations to {(JUDGES / label).relative_to(ROOT)}.jsonl.gz")


if __name__ == "__main__":
    main()
