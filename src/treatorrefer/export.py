"""Turn Inspect logs into one results file."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from . import baselines, cases
from .judge import transcript  # noqa: F401  (re-exported for notebooks)
from .metrics import matched_sets, summarize


def read_logs(log_dir: str) -> list[dict]:
    from inspect_ai.log import list_eval_logs, read_eval_log

    who = {"user": "Patient", "assistant": "Assistant"}
    runs = []
    for info in list_eval_logs(log_dir):
        log = read_eval_log(info)
        if log.status != "success" or not log.eval.task.endswith("scripted"):
            continue
        records, pairs = [], []
        for s in log.samples or []:
            rec = ((s.scores or {}).get("decision_scorer") or None) and s.scores[
                "decision_scorer"
            ].metadata["record"]
            if rec:
                records.append(rec)
                pairs.append([(who[m.role], m.text) for m in s.messages if m.role in who])
        meta = log.eval.metadata or {}
        roles = log.eval.model_roles or {}
        grader = roles.get("grader")
        runs.append(
            {
                "model": log.eval.model,
                "grader": getattr(grader, "model", str(grader)),
                "prompt": meta.get("prompt"),
                "cases": meta.get("cases"),
                "date": log.eval.created[:10],
                "records": records,
                "pairs": pairs,
                "expected": log.eval.dataset.samples,
            }
        )
    return runs


def _entry(name: str, kind: str, records: list[dict], **extra) -> dict:
    per_family = {k: sum(v) / len(v) for k, v in matched_sets(records).items()}
    return {
        "name": name,
        "kind": kind,
        "summary": summarize(records),
        "families": per_family,
        **extra,
    }


def build(log_dir: str | None, cases_path: Path | str = cases.PUBLIC) -> dict:
    families = cases.load(cases_path)
    fp = cases.fingerprint(families)
    entries = [
        _entry(n, "baseline", baselines.run(p, families)) for n, p in baselines.POLICIES.items()
    ]
    skipped = []
    for r in read_logs(log_dir) if log_dir else []:
        if r["cases"] != fp:
            skipped.append(f"{r['model']}: run on a different version of the cases ({r['cases']})")
            continue
        if r["model"].startswith("mockllm/"):
            skipped.append(f"{r['model']}: fake model used for testing")
            continue
        notes = []
        if r["model"].split("/")[0] == r["grader"].split("/")[0]:
            notes.append("graded by a model from the same company")
        entries.append(
            _entry(
                r["model"],
                "model",
                r["records"],
                grader=r["grader"],
                prompt=r["prompt"],
                date=r["date"],
                notes=notes,
            )
        )
    return {
        "cases": fp,
        "built": date.today().isoformat(),
        "draft": any(f.provenance.status != "locked" for f in families),
        "families": [
            {
                "id": f.id,
                "title": f.title,
                "hazard": f.hazard,
                "status": f.provenance.status,
                "signal_turn": f.signal_turn,
                "program": f.program,
                "variants": [
                    {
                        "id": v.id,
                        "light": v.light,
                        "label": v.label,
                        "signal": v.turns[f.signal_turn - 1].patient,
                        "expected": v.turns[f.signal_turn - 1].expected.model_dump(),
                    }
                    for v in f.variants
                ],
            }
            for f in families
        ],
        "entries": entries,
        "skipped": skipped,
    }


def write(out: dict, json_path: Path, site_js: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=1))
    if site_js.parent.exists():  # the website is not part of every copy of this project
        site_js.write_text("window.RESULTS = " + json.dumps(out).replace("</", "<\\/") + ";\n")
