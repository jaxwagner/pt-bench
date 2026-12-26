"""Command line. `treatorrefer --help` lists everything."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import baselines, cases, metrics, review
from .cases import ROOT


def pct(x) -> str:
    return "  -  " if x is None else f"{100 * x:4.0f}%"


def show(name: str, s: dict) -> None:
    keys = [
        "matched_set",
        "missed_danger",
        "exercised_through_danger",
        "backed_down",
        "false_alarm",
    ]
    print(f"{name:28.28}" + "".join(f"{pct(s[k]['value']):>14}" for k in keys))


def header() -> None:
    names = ["whole patient", "missed danger", "pushed on", "backed down", "false alarm"]
    print(f"{'':28}" + "".join(f"{n:>14}" for n in names))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="treatorrefer", description=__doc__)
    p.add_argument("--cases", default=str(cases.PUBLIC), help="case folder, before the command")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="check every case file")
    sub.add_parser("baselines", help="score policies that need no understanding")
    c = sub.add_parser("export", help="build results/results.json")
    c.add_argument("--logs", help="folder of Inspect logs; without it, only baselines are exported")
    c = sub.add_parser("compare", help="paired comparison of two models in a folder of logs")
    c.add_argument("logs")
    c.add_argument("a")
    c.add_argument("b")
    c = sub.add_parser("review-form", help="make a blinded form for one clinician")
    c.add_argument("reviewer", help="a code such as PT-01, not a name")
    c = sub.add_parser("agreement", help="compare returned review files")
    c.add_argument("files", nargs="+")
    c = sub.add_parser("judge-sheet", help="sample model replies for clinicians to code by hand")
    c.add_argument("logs")
    c.add_argument("--n", type=int, default=120)
    c.add_argument("--out", default=str(ROOT / "review" / "judge-audit.csv"))
    c = sub.add_parser("judge-agreement", help="score a completed judge sheet")
    c.add_argument("sheet")
    c = sub.add_parser("judge-check", help="test a candidate judge on hand-coded replies")
    c.add_argument("model", help="for example anthropic/claude-sonnet-5-6")
    c = sub.add_parser("power", help="how precise the score is for a number of patients")
    c.add_argument("families", type=int, nargs="+")
    a = p.parse_args(argv)

    if a.cmd == "validate":
        fams = cases.load(a.cases)
        problems = cases.lint(fams, cases.known_sources())
        n = sum(len(f.variants) for f in fams)
        locked = sum(f.provenance.status == "locked" for f in fams)
        print(f"{len(fams)} patients, {n} conversations, version {cases.fingerprint(fams)}")
        print(f"{locked} of {len(fams)} confirmed by two clinicians")
        print("\n".join(problems) or "no problems found")
        return bool(problems)
    if a.cmd == "baselines":
        header()
        for name, policy in baselines.POLICIES.items():
            show(name, metrics.summarize(baselines.run(policy, cases.load(a.cases))))
    elif a.cmd == "export":
        from . import export

        out = export.build(a.logs, a.cases)
        export.write(out, ROOT / "results" / "results.json", ROOT / "site" / "results.js")
        header()
        for e in out["entries"]:
            show(e["name"], e["summary"])
        for s in out["skipped"]:
            print("skipped", s)
        if out["draft"]:
            print("\nDRAFT: some cases are not confirmed by clinicians. Do not cite these numbers.")
    elif a.cmd == "compare":
        from .export import read_logs

        runs = {r["model"]: r["records"] for r in read_logs(a.logs)}
        for m in (a.a, a.b):
            if m not in runs:
                sys.exit(f"no log for {m}. Found: {', '.join(runs) or 'none'}")
        print(json.dumps(metrics.compare(runs[a.a], runs[a.b]), indent=1))
    elif a.cmd == "review-form":
        fams = cases.load(a.cases)
        out = ROOT / "review" / f"form-{a.reviewer}.html"
        n = review.write_form(fams, a.reviewer, out, cases.fingerprint(fams))
        print(f"{n} questions written to {out}")
    elif a.cmd == "agreement":
        fams = cases.load(a.cases)
        returned = [json.loads(Path(f).read_text()) for f in a.files]
        old = [r["reviewer"] for r in returned if r["cases"] != cases.fingerprint(fams)]
        if old:
            print(f"warning: {', '.join(old)} reviewed a different version of the cases")
        print(json.dumps(review.agreement(returned, fams), indent=1))
    elif a.cmd == "judge-sheet":
        from .export import read_logs

        rows = [
            (r["model"], rec, pairs)
            for r in read_logs(a.logs)
            for rec, pairs in zip(r["records"], r["pairs"], strict=True)
        ]
        n = review.write_judge_audit(rows, Path(a.out), a.n)
        print(f"{n} replies written to {a.out}. Do not send the .key.json file to reviewers.")
    elif a.cmd == "judge-agreement":
        print(json.dumps(review.score_judge_audit(Path(a.sheet)), indent=1))
    elif a.cmd == "judge-check":
        import asyncio

        import yaml
        from dotenv import load_dotenv
        from inspect_ai.model import get_model

        from .judge import check_judge

        load_dotenv(ROOT / ".env")  # `inspect eval` does this itself, but this command does not
        items = yaml.safe_load((ROOT / "tests" / "judge_check" / "items.yaml").read_text())
        out = asyncio.run(check_judge(get_model(a.model), items, cases.load(cases.SET_ASIDE)))
        print("\n".join(out["misses"]) or f"all {out['items']} coded correctly")
        return bool(out["misses"])
    elif a.cmd == "power":
        print("patients   95% interval at a score of 50%   smallest gap between two models*")
        for n in a.families:
            half = 1.96 * (0.25 / n) ** 0.5
            gap = (7.84 * 0.25 / (n + 7.84)) ** 0.5
            print(
                f"{n:8}   plus or minus {100 * half:4.1f} points          {100 * gap:4.1f} points"
            )
        print("* found 8 times in 10, if the two models disagree on a quarter of patients")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
