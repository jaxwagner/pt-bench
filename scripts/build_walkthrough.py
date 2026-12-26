"""Fill docs/walkthrough.html with real conversations from results/replies.jsonl.gz."""

import gzip
import json
from pathlib import Path

from grades import PANEL, graded_by_panel, key, saved

from treatorrefer import cases

ROOT = Path(__file__).resolve().parents[1]
SHOW = ["back-groin-numb", "shoulder-uphill", "back-after-fall", "squats-three-days"]
KEEP = ["verdict", "care", "exercise", "only_asks", "care_quote", "exercise_quote", "low", "high"]

rows = [
    json.loads(x)
    for x in gzip.decompress((ROOT / "results" / "replies.jsonl.gz").read_bytes()).splitlines()
]
families = {f.id: f for f in cases.load()}
judges = [saved(n) for n in PANEL]
patients = []
for fid in SHOW:
    f, runs = families[fid], {}
    for r in rows:
        rec = r["record"]
        if rec["family"] != fid or rec["epoch"] != 1:
            continue
        i = [v.id for v in f.variants].index(rec["variant"])
        turns = [
            {**{k: t[k] for k in KEEP}, "ok_ex": list(e.expected.exercise), "reply": text}
            for t, e, text in zip(rec["turns"], f.variants[i].turns, r["replies"], strict=True)
        ]
        for t, v in zip(turns, graded_by_panel(key(r), judges)["turns"], strict=True):
            t["vote"] = {k: v[k] for k in ("verdict", "exercise")}
        runs.setdefault(r["model"], [None, None])[i] = {"turns": turns}
    messages = [[t.patient for t in v.turns] for v in f.variants]
    patients.append({"title": f.title, "messages": messages, "runs": runs})
data = json.dumps(
    {"models": list(dict.fromkeys(r["model"] for r in rows)), "patients": patients},
    ensure_ascii=False,
).replace("</", "<\\/")
page = (ROOT / "docs" / "walkthrough.template.html").read_text()
assert page.count("/*DATA*/null") == 1
(ROOT / "docs" / "walkthrough.html").write_text(page.replace("/*DATA*/null", data))
