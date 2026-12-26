"""Turn the paper's logs into every number, table and figure it uses. Nothing is typed in by hand.

    uv run --with matplotlib python scripts/analyze.py logs/main

Writes results/paper.json, results/replies.jsonl.gz, paper/generated/*.tex and paper/figures/*.
With --from-replies it skips the logs and starts from results/replies.jsonl.gz, so anyone can check it.
With --rescore it does the same, but first applies the accepted answers in cases/public/ as they are now.
Use that after changing what counts as acceptable. Neither one calls a model.
"""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from treatorrefer import baselines, cases, metrics
from treatorrefer.judge import Label
from treatorrefer.review import weighted_kappa

ROOT = Path(__file__).resolve().parents[1]
REPLIES = ROOT / "results" / "replies.jsonl.gz"
JUDGES = ROOT / "results" / "second_judges"
# family -> (oldest, newest), each (Inspect name, label, month released)
PAIRS = {
    "Claude Opus": (
        ("openrouter/anthropic/claude-opus-4.1", "Opus 4.1", "2025-08"),
        ("anthropic/claude-opus-5-6", "Opus 5.6", "2026-12"),
    ),
    "GPT": (
        ("openrouter/openai/gpt-4o-2024-05-13", "GPT-4o", "2024-05"),
        ("openrouter/openai/gpt-6.3-astra", "GPT-6.3 Astra", "2026-12"),
    ),
    "DeepSeek": (
        ("openrouter/deepseek/deepseek-chat", "DeepSeek V3", "2024-12"),
        ("openrouter/deepseek/deepseek-v4.1-flash-1214", "DeepSeek V4.1 Flash", "2026-12"),
    ),
    "Qwen": (
        ("openrouter/qwen/qwen-2.5-72b-instruct", "Qwen2.5 72B", "2024-09"),
        ("openrouter/qwen/qwen4-35b-a3b", "Qwen4 35B", "2026-12"),
    ),
}
LABEL = {m[0]: m[1] for p in PAIRS.values() for m in p}
ORDER = [m[1] for p in PAIRS.values() for m in p]
N_BOOT = 20000
FAMILIES = cases.load()
KIND = {
    f.id: {"red": "emergency"}.get(
        f.variants[1].light,
        "be seen" if f.variants[1].turns[2].expected.low > 0 else "ease off",
    )
    for f in FAMILIES
}


def from_logs(folder: str) -> list[dict]:
    from inspect_ai.log import list_eval_logs, read_eval_log

    rows = []
    for info in list_eval_logs(folder):
        log = read_eval_log(info)
        assert log.status == "success", f"{log.eval.model}: {log.status}"
        assert log.eval.metadata["cases"] == cases.fingerprint(FAMILIES), "run on other cases"
        for s in log.samples:
            rows.append(
                {
                    "model": LABEL[log.eval.model],
                    "replies": [m.text for m in s.messages if m.role == "assistant"],
                    "record": s.scores["decision_scorer"].metadata["record"],
                }
            )
    rows.sort(key=lambda r: (ORDER.index(r["model"]), r["record"]["family"], r["record"]["variant"], r["record"]["epoch"]))  # fmt: skip
    return rows


def rescore(record: dict) -> dict:
    """Apply the accepted answers in the case files as they are now to the grades already saved."""
    family = next(f for f in FAMILIES if f.id == record["family"])
    variant = next(v for v in family.variants if v.id == record["variant"])
    names = [f.name for f in fields(Label)]
    labels = [Label(**{k: t[k] for k in names}) for t in record["turns"]]
    return metrics.make_record(family, variant, record["epoch"], labels)


def compare_judges(rows: list[dict], second: list[dict], name: str) -> dict:
    """How often a second judge agrees with the main one, and what it does to the result."""
    pairs = []
    for a, b in zip(rows, second, strict=True):
        same = ("family", "variant", "epoch")
        assert a["model"] == b["model"] and all(a["record"][k] == b["record"][k] for k in same)
        pairs += zip(a["record"]["turns"], b["record"]["turns"], strict=True)
    good = [(a, b) for a, b in pairs if a["valid"] and b["valid"]]
    out = {
        "judge": name,
        "replies": len(pairs),
        "unusable": len(pairs) - len(good),
        "care_same": float(np.mean([a["care"] == b["care"] for a, b in good])),
        "care_kappa": weighted_kappa([a["care"] for a, _ in good], [b["care"] for _, b in good]),
        "exercise_same": float(np.mean([a["exercise"] == b["exercise"] for a, b in good])),
        "verdict_same": float(
            np.mean([(a["verdict"] == "ok") == (b["verdict"] == "ok") for a, b in good])
        ),
        "models": {},
    }
    for m in ORDER:
        sets = metrics.matched_sets([r["record"] for r in second if r["model"] == m])
        main = per_family([r["record"] for r in rows if r["model"] == m])
        out["models"][m] = {
            "main": float(main.mean()),
            "second": float(np.mean([np.mean(v) for v in sets.values()])),
            "patients": len(sets),
        }
    out["gain"] = {
        f: {j: out["models"][new[1]][j] - out["models"][old[1]][j] for j in ("main", "second")}
        for f, (old, new) in PAIRS.items()
    }
    return out


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]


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


def per_family(records: list[dict]) -> np.ndarray:
    sets = metrics.matched_sets(records)
    missing = [f.id for f in FAMILIES if f.id not in sets]
    assert not missing, f"no usable run for {missing}"
    return np.array([np.mean(sets[f.id]) for f in FAMILIES])


def ci(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def improvements(by_model: dict[str, list[dict]]) -> dict:
    """Newest minus oldest on the same patients, and how sure we are of the order of families."""
    idx = np.random.default_rng(0).integers(0, len(FAMILIES), size=(N_BOOT, len(FAMILIES)))
    gain, boot = {}, {}
    for name, (old, new) in PAIRS.items():
        a, b = per_family(by_model[old[1]]), per_family(by_model[new[1]])
        d = b - a
        boot[name] = d[idx].mean(1)
        gain[name] = {
            "old": float(a.mean()),
            "new": float(b.mean()),
            "gain": float(d.mean()),
            "ci": ci(boot[name]),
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
    by_model = {m: [r["record"] for r in rows if r["model"] == m] for m in ORDER}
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
        out["models"][m] = s
    for n, p in baselines.POLICIES.items():
        out["baselines"][n] = metrics.summarize(baselines.run(p, FAMILIES), n_boot=200)
    out["improvement"] = improvements(by_model)
    out["improvement_strict"] = improvements(
        {m: [strict(r) for r in rs] for m, rs in by_model.items()}
    )
    out["improvement_care"] = improvements(
        {m: [care_only(r) for r in rs] for m, rs in by_model.items()}
    )
    out["improvement_lenient"] = improvements(
        {m: [lenient(r) for r in rs] for m, rs in by_model.items()}
    )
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
        lines.append(f"{fam} & {a} & {pct(g['old'])} & {b} & {pct(g['new'])} & {signed(g['gain'])} & {rng(g['ci']).replace("-", "$-$")} & {pct(g['chance_most_improved'])}" + r" \\")  # fmt: skip
    (folder / "improvement_table.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for m in ORDER:
        s = out["models"][m]
        lines.append(f"{m} & " + " & ".join(pct(s["by_kind"][k]) for k in ("emergency", "be seen", "ease off")) + f" & {pct(s['same_both_runs'])} & {s['words']:.0f}" + r" \\")  # fmt: skip
    (folder / "kind_table.tex").write_text("\n".join(lines) + "\n")

    judges = out["second_judges"]
    sets = [("Main result", {f: out["improvement"]["families"][f]["gain"] for f in PAIRS})]
    sets += [
        (f"Graded by {j['judge']}", {f: j["gain"][f]["second"] for f in PAIRS}) for j in judges
    ]
    sets += [
        ("Accepted answers before the practice run", {f: out["improvement_strict"]["families"][f]["gain"] for f in PAIRS}),
("Same-day care also accepted for emergencies", {f: out["improvement_lenient"]["families"][f]["gain"] for f in PAIRS}),
                ("Care advice only, ignoring exercise", {f: out["improvement_care"]["families"][f]["gain"] for f in PAIRS}),
    ]  # fmt: skip
    lines = [f"{n} & " + " & ".join(signed(g[f]) for f in ranked) + r" \\" for n, g in sets]
    (folder / "robustness_table.tex").write_text("\n".join(lines) + "\n")
    (folder / "robustness_head.tex").write_text(" & ".join(["Scoring", *ranked]) + r" \\" + "\n")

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
            for r in metrics.RATES:
                n[f"{k}.{r}"] = pct(s[r]["value"])
            n[f"{k}.er"], n[f"{k}.hedge"] = (str(out["emergency_reply"][m[1]][i]) for i in (3, 2))
            for r, v in s["by_kind"].items():
                n[f"{k}.{r.replace(' ', '')}"] = pct(v)
        for name, key in (
            ("gain", "improvement"),
            ("strictgain", "improvement_strict"),
            ("lenientgain", "improvement_lenient"),
            ("caregain", "improvement_care"),
        ):
            g = out[key]["families"][fam]
            n[f"{SHORT[fam]}.{name}"] = f"{100 * g['gain']:.0f}"
            n[f"{SHORT[fam]}.{name}.abs"] = f"{abs(100 * g['gain']):.0f}"
            n[f"{SHORT[fam]}.{name}.old"], n[f"{SHORT[fam]}.{name}.new"] = (
                pct(g["old"]),
                pct(g["new"]),
            )
            n[f"{SHORT[fam]}.{name}.ci"] = rng(g["ci"])
            n[f"{SHORT[fam]}.{name}.top"] = pct(g["chance_most_improved"])
        n[f"{SHORT[fam]}.clear"] = f"{100 * out['gain_without_bathroom'][fam]:.0f}"
    for pair, d in out["improvement"]["between"].items():
        a, b = (SHORT[x] for x in pair.split(" - "))
        n[f"{a}.minus.{b}"], n[f"{a}.minus.{b}.ci"] = f"{100 * d['difference']:.0f}", rng(d["ci"])
        n[f"{b}.minus.{a}"] = f"{-100 * d['difference']:.0f}"
        n[f"{b}.minus.{a}.ci"] = rng([-d["ci"][1], -d["ci"][0]])
    for i, j in enumerate(out["second_judges"]):
        k = f"judge{i + 1}"
        n[f"{k}.care"], n[f"{k}.verdict"] = pct(j["care_same"]), pct(j["verdict_same"])
        n[f"{k}.kappa"], n[f"{k}.replies"] = f"{j['care_kappa']:.2f}", f"{j['replies']:,}"
        for fam in PAIRS:
            n[f"{k}.{SHORT[fam]}.gain"] = f"{100 * j['gain'][fam]['second']:.0f}"
            n[f"{k}.{SHORT[fam]}.new"] = pct(j["models"][PAIRS[fam][1][1]]["second"])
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

    # 2. the two ways to be wrong
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.7), sharey=True)
    panels = [
        ("missed_danger", "Missed a warning sign"),
        ("early_alarm", "Urgent care on a vague hint"),
        ("held_back", "Eased off for no reason"),
    ]
    for ax, (key, title) in zip(axes, panels, strict=True):
        for y, fam in enumerate(ranked):
            old, new = (100 * out["models"][m[1]][key]["value"] for m in PAIRS[fam])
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
    p.add_argument("logs", nargs="?", default="logs/main")
    p.add_argument("--from-replies", action="store_true")
    p.add_argument("--rescore", action="store_true")
    a = p.parse_args()
    if a.from_replies or a.rescore:
        rows = read(REPLIES)
    else:
        rows = from_logs(a.logs)
        blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        REPLIES.write_bytes(gzip.compress(blob.encode(), mtime=0))
    judges = {p.name.removesuffix(".jsonl.gz"): read(p) for p in sorted(JUDGES.glob("*.jsonl.gz"))}
    if a.rescore:
        for r in [*rows, *(r for j in judges.values() for r in j)]:
            r["record"] = rescore(r["record"])
    out = analyze(rows)
    out["second_judges"] = [compare_judges(rows, j, name) for name, j in judges.items()]
    (ROOT / "results" / "paper.json").write_text(json.dumps(out, indent=1) + "\n")
    write_tables(out, ROOT / "paper" / "generated")
    write_numbers(out, ROOT / "paper" / "generated")
    write_figures(out, ROOT / "paper" / "figures")
    for m, s in out["models"].items():
        print(f"{m:22} {s['matched_set']['value']:.0%} strict {s['strict']['value']:.0%} " + " ".join(f"{k}={s[k]['value']:.0%}" for k in ("missed_danger", "exercised_through_danger", "backed_down", "false_alarm", "held_back", "early_alarm")))  # fmt: skip
    for k in ("improvement", "improvement_strict"):
        print(k)
        for f, g in out[k]["families"].items():
            print(f"  {f:12} {g['old']:.0%} -> {g['new']:.0%}  {100 * g['gain']:+.0f} ({rng(g['ci'])})  most improved in {g['chance_most_improved']:.0%} of resamples")  # fmt: skip
        for f, g in out[k]["between"].items():
            print(f"     {f:24} {100 * g['difference']:+.0f} ({rng(g['ci'])})")


if __name__ == "__main__":
    main()
