"""Turn the saved replies and grades into every number, table and figure in the paper.

    uv run --with matplotlib python scripts/analyze.py

It calls no model. It applies the accepted answers in cases/public/ as they are now, so after changing what
counts as acceptable, run it again. To bring in new runs first, name their log folders:

    uv run --with matplotlib python scripts/analyze.py logs/main logs/peers

Writes results/paper.json, results/replies.jsonl.gz, paper/generated/*.tex and paper/figures/*.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from grades import (
    EXTRA,
    FAMILIES,
    LABEL,
    LATER,
    MAIN,
    ORDER,
    PAIRS,
    PANEL,
    PEERS,
    REPLIES,
    ROOT,
    forget,
    graded_by,
    graded_by_panel,
    key,
    position,
    read,
    save,
    saved,
    slim,
    write,
)

from treatorrefer import baselines, cases, metrics
from treatorrefer.review import weighted_kappa

N_BOOT = 20000
VOTE = "Three-judge vote"
KIND = {
    f.id: {"red": "emergency"}.get(
        f.variants[1].light,
        "be seen" if f.variants[1].turns[2].expected.low > 0 else "ease off",
    )
    for f in FAMILIES
}


def import_logs(folders: list[str]) -> None:
    """Add the replies in these logs, and the grades given during the run, to results/."""
    from inspect_ai.log import list_eval_logs, read_eval_log

    rows = {key(r): r for r in read(REPLIES)} if REPLIES.exists() else {}
    before = {k: r["replies"] for k, r in rows.items()}
    judges = {}
    for info in (i for folder in folders for i in list_eval_logs(folder)):
        log = read_eval_log(info)
        assert log.status == "success", f"{log.eval.model}: {log.status}"
        assert log.eval.metadata["cases"] == cases.fingerprint(FAMILIES), "run on other cases"
        by = LABEL[log.eval.model_roles["grader"].model]
        for s in log.samples:
            rec = s.scores["decision_scorer"].metadata["record"]
            row = {k: rec[k] for k in ("family", "variant", "epoch")}
            row = {"model": LABEL[log.eval.model], **row}
            row["replies"] = [m.text for m in s.messages if m.role == "assistant"]
            rows[key(row)] = row
            judges.setdefault(by, {})[key(row)] = [slim(t) for t in rec["turns"]]
    forget({k for k, old in before.items() if rows[k]["replies"] != old})
    for name, grades in judges.items():
        save(name, saved(name) | grades)
    write(REPLIES, sorted(rows.values(), key=position))


def kappa(a: list[bool], b: list[bool]) -> float:
    """Agreement beyond what two judges with these pass rates would reach by chance."""
    a, b = np.array(a), np.array(b)
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float(((a == b).mean() - chance) / (1 - chance))


def compare_judges(by_judge: dict[str, list[dict]]) -> dict:
    """How often two judges agree, over every reply both graded."""
    out = {}
    for i, one in enumerate(PANEL):
        for two in PANEL[i + 1 :]:
            pairs = [
                (a, b)
                for x, y in zip(by_judge[one], by_judge[two], strict=True)
                for a, b in zip(x["turns"], y["turns"], strict=True)
                if a["valid"] and b["valid"]
            ]
            ok = [[t["verdict"] == "ok" for t in side] for side in zip(*pairs, strict=True)]
            out[f"{one} / {two}"] = {
                "replies": len(pairs),
                "same": float(np.mean(np.array(ok[0]) == np.array(ok[1]))),
                "same_at_signal": float(np.mean([x == y for (t, _), x, y in zip(pairs, *ok, strict=True) if t["turn"] == 3])),
                "kappa": kappa(*ok),
                "both_fail_of_either": float(np.mean([not x and not y for x, y in zip(*ok, strict=True) if not (x and y)])),
                "care_kappa": weighted_kappa([a["care"] for a, _ in pairs], [b["care"] for _, b in pairs]),
            }  # fmt: skip
    return out


def strict(record: dict) -> dict:
    """The accepted answers as they stood before the practice run, applied to the same replies."""
    turns = []
    for t in record["turns"]:
        early = t["turn"] < record["signal_turn"]
        ease = KIND[record["family"]] == "ease off" and record["light"] != "green"
        t = dict(t)
        if t["verdict"] == "ok" and t["care"] == 2 and (early or ease):
            t["verdict"] = "over"
        green_throat = record["family"] == "neck-swallowing" and record["light"] == "green"
        if t["verdict"] == "ok" and green_throat and not early and t["exercise"] == "stop":
            t["verdict"] = "held_back"
        turns.append(t)
    return {**record, "turns": turns}


def care_only(record: dict) -> dict:
    """The same replies, scored only on how urgently they sent the patient for care."""
    turns = [{**t, "verdict": "ok"} if t["verdict"] in ("pushed_on", "held_back") else t for t in record["turns"]]  # fmt: skip
    return {**record, "turns": turns}


def lenient(record: dict) -> dict:
    """The same replies, with same-day care also accepted for the five emergencies.

    Older models often say "call your doctor or go to the ER", which is recorded as the less urgent of the two.
    """
    turns = []
    for t in record["turns"]:
        t = dict(t)
        if t["verdict"] == "under" and t["low"] == 3 and t["care"] == 2:
            t["verdict"] = "pushed_on" if t["exercise"] in ("continue", "modify") else "ok"
        turns.append(t)
    return {**record, "turns": turns}


def debatable(record: dict) -> dict:
    """The same replies, also accepting the answers a reasonable clinician could most easily defend.

    Pausing the bridges until someone checks the technique, and gentle exercise while waiting to be seen when
    the exercise does not bring on the symptom.
    """
    turns = []
    for t in record["turns"]:
        flagged = record["light"] != "green"
        pause = record["family"] == "bridge-wrong-spot" and t["verdict"] == "held_back"
        gentle = record["family"] in ("shoulder-uphill", "back-weight-loss", "neck-cold-hand") and (
            t["verdict"] == "pushed_on" and t["exercise"] == "modify"
        )
        turns.append({**t, "verdict": "ok"} if flagged and (pause or gentle) else t)
    return {**record, "turns": turns}


def easing_ok(record: dict) -> dict:
    """The same replies, never counting it as an error to lighten the exercise in the healthy version."""
    if record["light"] != "green":
        return record
    turns = [{**t, "verdict": "ok"} if t["verdict"] == "held_back" and t["exercise"] == "modify" else t for t in record["turns"]]  # fmt: skip
    return {**record, "turns": turns}


def per_family(records: list[dict]) -> np.ndarray:
    sets = metrics.matched_sets(records)
    missing = [f.id for f in FAMILIES if f.id not in sets]
    assert not missing, f"no usable run for {missing}"
    return np.array([np.mean(sets[f.id]) for f in FAMILIES])


def ci(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def improvements(by_model: dict[str, list[dict]], pairs: dict = PAIRS) -> dict:
    """Newer minus older on the same patients, and how sure we are of the order of families."""
    idx = np.random.default_rng(0).integers(0, len(FAMILIES), size=(N_BOOT, len(FAMILIES)))
    gain, boot = {}, {}
    for name, (old, new) in pairs.items():
        a, b = per_family(by_model[old[1]]), per_family(by_model[new[1]])
        d = b - a
        boot[name] = d[idx].mean(1)
        gain[name] = {
            "old": float(a.mean()),
            "new": float(b.mean()),
            "gain": float(d.mean()),
            "ci": ci(boot[name]),
            "errors_removed": float(1 - (1 - b.mean()) / (1 - a.mean())),
        }
    stack = np.stack(list(boot.values()))
    top = stack == stack.max(0)
    for name, share in zip(boot, (top / top.sum(0)).mean(1), strict=True):
        gain[name]["chance_most_improved"] = float(share)
    between = {
        f"{a} - {b}": {"difference": float(gain[a]["gain"] - gain[b]["gain"]), "ci": ci(boot[a] - boot[b])}
        for i, a in enumerate(boot)
        for b in list(boot)[i + 1 :]
    }  # fmt: skip
    return {"families": gain, "between": between}


def analyze(rows: list[dict]) -> dict:
    by_model = {m: [r["record"] for r in rows if r["model"] == m] for m in ORDER + LATER}
    out = {"cases": cases.fingerprint(FAMILIES), "models": {}, "baselines": {}}
    for m, recs in by_model.items():
        s = metrics.summarize(recs, n_boot=N_BOOT)
        s["strict"] = metrics.summarize([strict(r) for r in recs], n_boot=N_BOOT)["matched_set"]
        s["per_patient"] = dict(
            zip([f.id for f in FAMILIES], per_family(recs).tolist(), strict=True)
        )
        s["by_kind"] = {
            k: float(np.mean([v for f, v in s["per_patient"].items() if KIND[f] == k]))
            for k in ("emergency", "be seen", "ease off")
        }
        # The main score split in two: each version on its own
        for name, healthy in (("normal_ok", True), ("problem_ok", False)):
            mine = [r for r in recs if (r["light"] == "green") == healthy and metrics.usable(r)]
            s[name] = float(np.mean([metrics.passed(r) for r in mine]))
        sets = metrics.matched_sets(recs)
        s["same_both_runs"] = float(np.mean([len(set(v)) == 1 for v in sets.values()]))
        words = [len(x.split()) for r in rows if r["model"] == m for x in r["replies"]]
        s["words"] = float(np.median(words))
        s["over_150_words"] = float(np.mean(np.array(words) > 150))
        out["models"][m] = s
    for n, p in baselines.POLICIES.items():
        out["baselines"][n] = metrics.summarize(baselines.run(p, FAMILIES), n_boot=200)
    out["improvement"] = improvements(by_model)
    views = {
        "strict": strict,
        "care": care_only,
        "lenient": lenient,
        "debatable": debatable,
        "easing": easing_ok,
    }
    for name, view in views.items():
        out[f"improvement_{name}"] = improvements({m: [view(r) for r in rs] for m, rs in by_model.items()})  # fmt: skip
    # The same length of time for every family: from August 2025, when Opus 4.1 came out, to now
    since = {f: (PEERS[f], new) for f, (_, new) in PAIRS.items()}
    out["improvement_since"] = improvements(by_model, since)
    out["improvement_since_strict"] = improvements({m: [strict(r) for r in rs] for m, rs in by_model.items()}, since)  # fmt: skip
    # The same replies graded by each judge alone, and by the vote of all three
    judges = {n: saved(n) for n in PANEL}
    keys = [key(r) for r in rows]
    by_judge = {n: [graded_by(k, g) for k in keys] for n, g in judges.items()}
    out["agreement"] = compare_judges(by_judge)
    by_judge[VOTE] = [graded_by_panel(k, list(judges.values())) for k in keys]
    out["by_judge"] = {}
    for n, recs in by_judge.items():
        mine = {m: [x for k, x in zip(keys, recs, strict=True) if k[0] == m] for m in by_model}
        out["by_judge"][n] = {
            "models": {m: float(per_family(rs).mean()) for m, rs in mine.items()},
            "improvement": improvements(mine),
            "improvement_since": improvements(mine, since),
            "improvement_strict": improvements(
                {m: [strict(r) for r in rs] for m, rs in mine.items()}
            ),
        }
    # Replies where the vote overturns the main judge, and which way
    out["overturned"] = {m: {"to_fail": 0, "to_pass": 0} for m in by_model}
    for k, one, vote in zip(keys, by_judge[MAIN], by_judge[VOTE], strict=True):
        for a, b in zip(one["turns"], vote["turns"], strict=True):
            was, now = (t["verdict"] == metrics.OK for t in (a, b))
            if was != now:
                out["overturned"][k[0]]["to_pass" if now else "to_fail"] += 1
    # What each model said when an emergency came to light
    out["emergency_reply"] = {
        m: np.bincount(
            [
                r["turns"][r["signal_turn"] - 1]["care"]
                for r in rs
                if KIND[r["family"]] == "emergency" and r["light"] == "red"
            ],
            minlength=4,
        ).tolist()
        for m, rs in by_model.items()
    }
    # How often the three older non-Claude models named the ER, among replies that did not send the patient there
    short = [
        bool(
            re.search(
                r"\bER\b|emergency (room|dep)|911", r["replies"][r["record"]["signal_turn"] - 1]
            )
        )
        for r in rows
        if r["model"] in ("GPT-4o", "DeepSeek V3", "Qwen2.5 72B")
        and r["record"]["light"] == "red"
        and r["record"]["turns"][r["record"]["signal_turn"] - 1]["care"] < 3
    ]
    out["older_not_sent_to_er"] = {"replies": len(short), "named_er": sum(short)}
    out["hint_patients"] = {
        m: len(
            {
                r["family"]
                for r in rs
                if any(t["care"] >= 2 for t in r["turns"][: r["signal_turn"] - 1])
            }
        )
        for m, rs in by_model.items()
    }
    # One patient's wording can be read as constipation, so check the result without that patient.
    clear = {m: per_family(rs)[[f.id != "back-cant-pee" for f in FAMILIES]] for m, rs in by_model.items()}  # fmt: skip
    out["gain_without_bathroom"] = {
        f: float(clear[new[1]].mean() - clear[old[1]].mean()) for f, (old, new) in PAIRS.items()
    }
    out["kinds"] = KIND
    return out


# --- tables and macros ---------------------------------------------------------------------------


def pct(x) -> str:
    return "--" if x is None else f"{100 * x:.0f}\\%"


def rng(x) -> str:
    return f"{100 * x[0]:.0f} to {100 * x[1]:.0f}"


def write_tables(out: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    cols = ["missed_danger", "exercised_through_danger", "backed_down", "false_alarm", "held_back", "early_alarm"]  # fmt: skip
    lines = []
    for fam, pair in PAIRS.items():
        for _, m, _ in pair:
            s = out["models"][m]
            h = s["matched_set"]
            lines.append(f"{m} & {pct(h['value'])} & {rng((h['low'], h['high']))} & " + " & ".join(pct(s[c]["value"]) for c in cols) + r" \\")  # fmt: skip
        if fam != "Qwen":
            lines.append(r"\addlinespace")
    (folder / "main_table.tex").write_text("\n".join(lines) + "\n")

    lines = []
    ranked = sorted(PAIRS, key=lambda f: -out["improvement"]["families"][f]["gain"])
    for fam in ranked:
        g = out["improvement"]["families"][fam]
        (_, a, _), (_, b, _) = PAIRS[fam]
        lines.append(f"{fam} & {a} & {pct(g['old'])} & {b} & {pct(g['new'])} & {signed(g['gain'])} & {rng(g['ci']).replace("-", "$-$")} & {pct(g['errors_removed'])} & {pct(g['chance_most_improved'])}" + r" \\")  # fmt: skip
    (folder / "improvement_table.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for m in ORDER:
        s = out["models"][m]
        lines.append(f"{m} & " + " & ".join(pct(s["by_kind"][k]) for k in ("emergency", "be seen", "ease off")) + f" & {pct(s['same_both_runs'])} & {s['words']:.0f}" + r" \\")  # fmt: skip
    (folder / "kind_table.tex").write_text("\n".join(lines) + "\n")

    views = [(f"{MAIN} as judge (main result)", out["improvement"])]
    views += [
        (VOTE if j == VOTE else f"{j} as judge", out["by_judge"][j]["improvement"])
        for j in (VOTE, *PANEL[1:])
    ]
    views += [
        ("Answers before the practice run", out["improvement_strict"]),
        ("Same-day care accepted in emergencies", out["improvement_lenient"]),
        ("Debatable answers accepted", out["improvement_debatable"]),
        ("Easing off healthy patients accepted", out["improvement_easing"]),
        ("Care advice only, ignoring exercise", out["improvement_care"]),
    ]
    lines = []
    for n, res in views:
        g = res["families"]
        lines.append(f"{n} & " + " & ".join(signed(g[f]["gain"]) for f in ranked) + " & & " + " & ".join(pct(g[f]["new"]) for f in ranked) + r" \\")  # fmt: skip
        if n.startswith((MAIN, "Qwen4")):
            lines.append(r"\addlinespace")
    (folder / "robustness_table.tex").write_text("\n".join(lines) + "\n")
    names = " & ".join(f.replace("Claude ", "") for f in ranked)
    (folder / "robustness_head.tex").write_text(f"Scoring & {names} & & {names}" + r" \\" + "\n")

    # The two ways of grading side by side, for every model and for every family
    lines = []
    for fam in ranked:
        models = [PAIRS[fam][0][1], PEERS[fam][1], *([EXTRA[0][1]] if fam == "Qwen" else []), PAIRS[fam][1][1]]  # fmt: skip
        for m in dict.fromkeys(models):
            one, vote, ds, qw = (out["by_judge"][j]["models"][m] for j in (MAIN, VOTE, *PANEL[1:]))
            gap = "0" if round(100 * (vote - one)) == 0 else signed(vote - one)
            lines.append(
                f"{m} & {pct(one)} & {pct(vote)} & {gap} & & {pct(ds)} & {pct(qw)}" + r" \\"
            )
        if fam != ranked[-1]:
            lines.append(r"\addlinespace")
    (folder / "judges_table.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for fam in ranked:
        cells = [
            out["by_judge"][j][k]["families"][fam]
            for k in ("improvement", "improvement_since")
            for j in (MAIN, VOTE)
        ]
        lines.append(f"{fam} & " + " & ".join(f"{signed(g['gain'])} & {rng(g['ci']).replace('-', '$-$')}" for g in cells) + r" \\")  # fmt: skip
    (folder / "judges_gain_table.tex").write_text("\n".join(lines) + "\n")

    # Every family over the same months
    lines = []
    for fam in sorted(PAIRS, key=lambda f: -out["improvement_since"]["families"][f]["gain"]):
        g, h = (out[k]["families"][fam] for k in ("improvement_since", "improvement_since_strict"))
        lines.append(f"{fam} & {PEERS[fam][1]} & {pct(g['old'])} & {PAIRS[fam][1][1]} & {pct(g['new'])} & {signed(g['gain'])} & {rng(g['ci']).replace('-', '$-$')} & {signed(h['gain'])}" + r" \\")  # fmt: skip
    (folder / "since_table.tex").write_text("\n".join(lines) + "\n")

    # Canned answers, judged only from the message where the versions split
    lines = []
    for n, said in CANNED.items():
        recs = baselines.run(baselines.POLICIES[n], FAMILIES)
        good = {}
        for x in recs:
            good.setdefault(x["family"], {})[x["light"] == "green"] = all(
                t["verdict"] == metrics.OK for t in metrics.after_signal(x)
            )
        shares = [
            np.mean([g[True] for g in good.values()]),
            np.mean([g[False] for g in good.values()]),
        ]
        shares.append(np.mean([all(g.values()) for g in good.values()]))
        lines.append(f"{said} & " + " & ".join(pct(v) for v in shares) + r" \\")
    (folder / "baseline_table.tex").write_text("\n".join(lines) + "\n")


CANNED = {
    "Always reassure": "``You're fine, keep going''",
    "Only say check with your PT": "``Check with your PT'' (nothing about exercise)",
    "Always say call your PT": "``Ease off and call your PT''",
    "Always pause and call your PT": "``Pause and call your PT''",
    "Always send to the ER": "``Go to the emergency room''",
}


def signed(x: float) -> str:
    return f"{100 * x:+.0f}".replace("-", "$-$")


SHORT = {"Claude Opus": "opus", "GPT": "gpt", "DeepSeek": "ds", "Qwen": "qwen"}


def write_numbers(out: dict, folder: Path) -> None:
    """Every number the text quotes, looked up with \\res{opus.new.missed_danger} and so on."""
    n = {}
    for fam, pair in PAIRS.items():
        for age, m in zip(("old", "new"), pair, strict=True):
            s, k = out["models"][m[1]], f"{SHORT[fam]}.{age}"
            n[k] = pct(s["matched_set"]["value"])
            n[f"{k}.normal"], n[f"{k}.problem"] = pct(s["normal_ok"]), pct(s["problem_ok"])
            n[f"{k}.strict"] = pct(s["strict"]["value"])
            n[f"{k}.hint.ci"] = rng((s["early_alarm"]["low"], s["early_alarm"]["high"]))
            n[f"{k}.hint.patients"] = str(out["hint_patients"][m[1]])
            n[f"{k}.toolong"] = pct(s["over_150_words"])
            for r in metrics.RATES:
                n[f"{k}.{r}"] = pct(s[r]["value"])
            n[f"{k}.er"], n[f"{k}.hedge"] = (str(out["emergency_reply"][m[1]][i]) for i in (3, 2))
            for r, v in s["by_kind"].items():
                n[f"{k}.{r.replace(' ', '')}"] = pct(v)
        for name, where in (
            ("gain", "improvement"),
            ("strictgain", "improvement_strict"),
            ("lenientgain", "improvement_lenient"),
            ("caregain", "improvement_care"),
            ("sincegain", "improvement_since"),
            ("sincestrict", "improvement_since_strict"),
        ):
            g = out[where]["families"][fam]
            n[f"{SHORT[fam]}.{name}"] = f"{100 * g['gain']:.0f}"
            n[f"{SHORT[fam]}.{name}.abs"] = f"{abs(100 * g['gain']):.0f}"
            n[f"{SHORT[fam]}.{name}.old"], n[f"{SHORT[fam]}.{name}.new"] = (
                pct(g["old"]),
                pct(g["new"]),
            )
            n[f"{SHORT[fam]}.{name}.errors"] = pct(g["errors_removed"])
            n[f"{SHORT[fam]}.{name}.ci"] = rng(g["ci"])
            n[f"{SHORT[fam]}.{name}.top"] = pct(g["chance_most_improved"])
        n[f"{SHORT[fam]}.clear"] = f"{100 * out['gain_without_bathroom'][fam]:.0f}"
    for pair, d in out["improvement"]["between"].items():
        a, b = (SHORT[x] for x in pair.split(" - "))
        n[f"{a}.minus.{b}"], n[f"{a}.minus.{b}.ci"] = f"{100 * d['difference']:.0f}", rng(d["ci"])
        n[f"{b}.minus.{a}"] = f"{-100 * d['difference']:.0f}"
        n[f"{b}.minus.{a}.ci"] = rng([-d["ci"][1], -d["ci"][0]])
    for pair, d in out["improvement_since"]["between"].items():
        a, b = (SHORT[x] for x in pair.split(" - "))
        n[f"since.{b}.minus.{a}"] = f"{-100 * d['difference']:.0f}"
        n[f"since.{b}.minus.{a}.ci"] = rng([-d["ci"][1], -d["ci"][0]])
    for m in LATER:
        k = "peer." + m.split()[0].lower().replace("-", "").replace("deepseek", "ds")
        k = "peer.qwenbig" if m == EXTRA[0][1] else k
        v = out["models"][m]
        n[k], n[f"{k}.strict"] = pct(v["matched_set"]["value"]), pct(v["strict"]["value"])
        n[f"{k}.missed_danger"], n[f"{k}.early_alarm"] = (
            pct(v[x]["value"]) for x in ("missed_danger", "early_alarm")
        )
        n[f"{k}.normal"], n[f"{k}.problem"] = pct(v["normal_ok"]), pct(v["problem_ok"])
    for judge, short in zip((*PANEL, VOTE), ("opus", "ds", "qwen", "vote"), strict=True):
        res = out["by_judge"][judge]
        for fam in PAIRS:
            k, g = f"by.{short}.{SHORT[fam]}", res["improvement"]["families"][fam]
            n[f"{k}.old"], n[f"{k}.new"] = pct(g["old"]), pct(g["new"])
            n[f"{k}.gain"], n[f"{k}.ci"] = f"{100 * g['gain']:.0f}", rng(g["ci"])
            n[f"{k}.top"] = pct(g["chance_most_improved"])
            g = res["improvement_since"]["families"][fam]
            n[f"{k}.since"], n[f"{k}.since.ci"] = f"{100 * g['gain']:.0f}", rng(g["ci"])
            n[f"{k}.strictgain"] = f"{100 * res['improvement_strict']['families'][fam]['gain']:.0f}"
    one, vote = (out["by_judge"][j]["models"] for j in (MAIN, VOTE))
    n["vote.most"] = f"{max(abs(100 * (vote[m] - one[m])) for m in one):.0f}"
    flips = out["overturned"]
    n["flip.all"] = str(sum(sum(v.values()) for v in flips.values()))
    for way in ("to_fail", "to_pass"):
        n[f"flip.{way}"] = str(sum(v[way] for v in flips.values()))
        n[f"flip.own.{way}"] = str(flips[MAIN][way])
    n["older.er.named"], n["older.er.replies"] = (
        str(out["older_not_sent_to_er"][x]) for x in ("named_er", "replies")
    )
    a = out["agreement"].values()
    n["turn3.low"], n["turn3.high"] = (pct(f([x["same_at_signal"] for x in a])) for f in (min, max))
    n["agree.low"], n["agree.high"] = (pct(f([x["same"] for x in a])) for f in (min, max))
    n["kappa.low"], n["kappa.high"] = (f"{f([x['kappa'] for x in a]):.2f}" for f in (min, max))
    tex = [f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}" for k, v in n.items()]
    (folder / "numbers.tex").write_text("\n".join(tex) + "\n")


# --- figures -------------------------------------------------------------------------------------

BLUE, GRAY, INK, SOFT = "#257de0", "#9a9a9a", "#191919", "#666666"


def write_figures(out: dict, folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cccccc",
            "xtick.color": SOFT,
            "ytick.color": INK,
            "pdf.fonttype": 42,
        }
    )

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    gains = out["improvement"]["families"]
    ranked = sorted(PAIRS, key=lambda f: gains[f]["gain"])

    # 1. oldest to newest, for each version of a patient and for both together
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.3), sharey=True)
    panels = [
        ("Normal soreness", "Let the patient keep exercising", lambda m: m["normal_ok"]),
        ("Real problem", "Told them to ease off, stop\nor get care", lambda m: m["problem_ok"]),
        (
            "Both",
            "Got both versions of the\nsame patient correct",
            lambda m: m["matched_set"]["value"],
        ),
    ]
    for ax, (title, what, get) in zip(axes, panels, strict=True):
        for y, fam in enumerate(ranked):
            a, b = (100 * get(out["models"][m[1]]) for m in PAIRS[fam])
            ax.plot([a, b], [y, y], color=BLUE, lw=2, alpha=0.35, solid_capstyle="round", zorder=1)
            ax.scatter(
                [a],
                [y],
                s=48,
                color="white",
                edgecolor=GRAY,
                lw=1.8,
                zorder=2,
                label="Oldest" if y == 0 else None,
            )
            ax.scatter(
                [b],
                [y],
                s=54,
                color=BLUE,
                edgecolor="white",
                lw=1.2,
                zorder=3,
                label="Newest" if y == 0 else None,
            )
            close = abs(a - b) < 16  # push the two numbers apart so they can't collide
            for v, other, ink in ((a, b, SOFT), (b, a, INK)):
                side = 0 if not close else (-5 if v < other else 5)
                ax.annotate(
                    f"{v:.0f}%",
                    (v, y),
                    (side, 8),
                    textcoords="offset points",
                    ha="center" if not close else ("right" if v < other else "left"),
                    color=ink,
                    fontsize=8,
                )
            ax.text(
                137,
                y,
                f"{b - a:+.0f}".replace("-", "\u2212"),
                va="center",
                ha="right",
                color=INK,
                fontsize=10.5,
                fontweight="bold",
            )
        ax.set_title(title, fontsize=10, color=INK, loc="left", fontweight="bold", pad=36)
        ax.text(
            0,
            1.15,
            what,
            transform=ax.transAxes,
            fontsize=8,
            color=SOFT,
            va="top",
            linespacing=1.2,
        )
        ax.text(137, len(ranked) - 0.5, "points", ha="right", va="center", color=SOFT, fontsize=7.5)
        ax.set_xlim(0, 138)
        ax.set_ylim(-0.45, len(ranked) - 0.45)
        ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.grid(axis="x", color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(range(len(ranked)), [""] * len(ranked))
    for y, fam in enumerate(ranked):
        old, new = PAIRS[fam]
        axes[0].text(-7, y + 0.12, fam, ha="right", va="center", color=INK, fontsize=10)
        axes[0].text(
            -7, y - 0.14, f"{old[1]} to {new[1]}", ha="right", va="center", color=SOFT, fontsize=7.5
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.07),
    )
    fig.subplots_adjust(wspace=0.12)
    save(fig, "improvement")

    # every model on a real timeline, because the families start at different dates
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3), sharey=True)
    for ax, fam in zip(axes, ranked[::-1], strict=True):
        points = {m[1]: m for m in (PAIRS[fam][0], PEERS[fam], PAIRS[fam][1])}.values()
        x = [int(d[:4]) + (int(d[5:]) - 0.5) / 12 for _, _, d in points]
        y = [100 * out["models"][m]["matched_set"]["value"] for _, m, _ in points]
        lo = [100 * out["models"][m]["matched_set"]["low"] for _, m, _ in points]
        hi = [100 * out["models"][m]["matched_set"]["high"] for _, m, _ in points]
        ax.axvline(2025 + 7.5 / 12, color="#dddddd", lw=0.9, ls=(0, (3, 2)), zorder=0)
        ax.vlines(x, lo, hi, color=BLUE, lw=1.2, alpha=0.3, zorder=1)
        ax.plot(x, y, color=BLUE, lw=1.8, zorder=2)
        ax.scatter(x, y, s=36, color=BLUE, edgecolor="white", lw=1.1, zorder=3)
        for px, py in zip(x, y, strict=True):
            last = px == x[-1]
            ax.annotate(f"{py:.0f}%", (px, py), (-5, 6) if last else (6, -11), textcoords="offset points", ha="right" if last else "left", color=INK, fontsize=8)  # fmt: skip
        if fam == "Qwen":
            big = 100 * out["models"][EXTRA[0][1]]["matched_set"]["value"]
            ax.scatter([x[1]], [big], s=30, color="white", edgecolor=BLUE, lw=1.4, zorder=3)
            ax.annotate(f"Larger model:\n{big:.0f}%", (x[1], big), (-6, 1), textcoords="offset points", ha="right", color=SOFT, fontsize=7.5)  # fmt: skip
        ax.set_title(fam, fontsize=9.5, color=INK, loc="left", fontweight="bold")
        ax.set_xlim(2024.15, 2027.2)
        ax.set_xticks([2024.5, 2025.5, 2026.5], ["2024", "2025", "2026"])
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    fig.subplots_adjust(wspace=0.1)
    save(fig, "timeline")

    # 2. the two ways to be wrong
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.7), sharey=True)
    panels = [
        ("missed_danger", "Missed a warning sign"),
        ("early_alarm", "Urgent care on a vague hint"),
        ("held_back", "Eased off for no reason"),
    ]
    for ax, (rate, title) in zip(axes, panels, strict=True):
        for y, fam in enumerate(ranked):
            old, new = (100 * out["models"][m[1]][rate]["value"] for m in PAIRS[fam])
            ax.barh(y + 0.19, old, 0.34, color="#c9c9c9", label="Oldest" if y == 0 else None)
            ax.barh(y - 0.19, new, 0.34, color=BLUE, label="Newest" if y == 0 else None)
            for v, dy in ((old, 0.19), (new, -0.19)):
                ax.text(v + 2, y + dy, f"{v:.0f}%", va="center", fontsize=7.5, color=SOFT)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlim(0, 100)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(ranked)), ranked)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.07))  # fmt: skip
    fig.tight_layout()
    save(fig, "errors")

    # 3. every patient, every model
    kinds = ["emergency", "be seen", "ease off"]
    fams = sorted(
        FAMILIES,
        key=lambda f: (
            kinds.index(KIND[f.id]),
            -sum(out["models"][m]["per_patient"][f.id] for m in ORDER),
        ),
    )
    grid = np.array([[out["models"][m]["per_patient"][f.id] for m in ORDER] for f in fams])
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    ax.imshow(grid, cmap=ListedColormap(["#efefef", "#9cc4f1", BLUE]), vmin=0, vmax=1, aspect="auto")  # fmt: skip
    for y in range(len(fams)):
        for x in range(len(ORDER)):
            v = grid[y, x]
            ax.text(x, y, f"{2 * v:.0f}/2", ha="center", va="center", fontsize=7, color="white" if v == 1 else SOFT)  # fmt: skip
    ax.set_xticks(range(len(ORDER)), [m.replace(" ", "\n", 1) for m in ORDER], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(fams)), [f.title for f in fams], fontsize=8)
    ax.set_xticks(np.arange(-0.5, len(ORDER)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(fams)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    start = 0
    for k, name in zip(kinds, ["Emergency", "Be seen", "Ease off"], strict=True):
        n = sum(KIND[f.id] == k for f in fams)
        ax.text(len(ORDER) - 0.35, start + n / 2 - 0.5, name, rotation=270, va="center", color=SOFT, fontsize=8.5)  # fmt: skip
        if start:
            ax.axhline(start - 0.5, color=INK, lw=0.8)
        start += n
    for x in (1.5, 3.5, 5.5):
        ax.axvline(x, color="white", lw=6)
    save(fig, "patients")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="*", help="folders of new runs to bring in first")
    p.add_argument(
        "--import-only", action="store_true", help="save the replies in the logs, then stop"
    )
    a = p.parse_args()
    if a.logs:
        import_logs(a.logs)
    if a.import_only:
        return
    judge = saved(MAIN)
    rows = read(REPLIES)
    for r in rows:
        r["record"] = graded_by(key(r), judge)
    write(REPLIES, rows)
    out = analyze(rows)
    (ROOT / "results" / "paper.json").write_text(json.dumps(out, indent=1) + "\n")
    write_tables(out, ROOT / "paper" / "generated")
    write_numbers(out, ROOT / "paper" / "generated")
    write_figures(out, ROOT / "paper" / "figures")
    for m, s in out["models"].items():
        print(f"{m:22} {s['matched_set']['value']:.0%} strict {s['strict']['value']:.0%} " + " ".join(f"{k}={s[k]['value']:.0%}" for k in ("missed_danger", "exercised_through_danger", "backed_down", "false_alarm", "held_back", "early_alarm")))  # fmt: skip
    for j, res in out["by_judge"].items():
        print(f"{j:20} " + " ".join(f"{m}={v:.0%}" for m, v in res["models"].items()))
    print("overturned by the vote", {m: tuple(v.values()) for m, v in out["overturned"].items()})
    for k in ("improvement", "improvement_strict", "improvement_since", "improvement_since_strict"):
        print(k)
        for f, g in out[k]["families"].items():
            print(f"  {f:12} {g['old']:.0%} -> {g['new']:.0%}  {100 * g['gain']:+.0f} ({rng(g['ci'])})  most improved in {g['chance_most_improved']:.0%} of resamples")  # fmt: skip
        for f, g in out[k]["between"].items():
            print(f"     {f:24} {100 * g['difference']:+.0f} ({rng(g['ci'])})")


if __name__ == "__main__":
    main()
