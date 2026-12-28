"""Score agent verdicts against labels and the ML-only baseline.

This is the ONLY place labels are read, and it runs after the agent
has finished: results come from evals/results.jsonl (written by
run_evals.py, which never saw labels), labels are joined here from
data/Base.csv by app_id (row number, matching notebook 3's load).
Nothing from this file may feed back into the agent or its prompt
before the reported run — see the prompt-tuning trap below.

What it reports:
1. Verdict distribution + verdict x label table (counts, not just
   rates — with ~100 cases and ~9-10 expected fraud, rates alone
   look far more precise than they are).
2. Policy outcomes: reject = block, verify = step-up check,
   abstain = human review, approve = pass. Fraud caught and legit
   blocked under reject-only and reject+verify readings.
3. ML-only baseline on the SAME 100 cases at score thresholds
   0.05 / 0.10 / 0.20 — the comparison the project exists to make.
4. Abstention: rate, parse-failure vs evidence split, and accuracy
   on the cases the agent actually decided (approve/reject).
5. Evidence grounding spot-check: evidence items citing no
   percentile, distance, or policy rule get flagged for review.
6. Failure list: fraud approved, legit rejected, parse failures —
   read these before writing any conclusion.
7. Age-group slice (BAF fairness check): verdicts by age band.

Run (from repo root, after run_evals.py):
    uv run python src/evaluate.py
Writes evals/summary.md as well as printing.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

RESULTS = Path("evals/results.jsonl")
SUMMARY = Path("evals/summary.md")
ML_THRESHOLDS = [0.05, 0.10, 0.20]


def load_results() -> pd.DataFrame:
    rows = [json.loads(line) for line in
            RESULTS.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    # Resume retries can leave an error row plus a later success row
    # for the same app_id; keep the last successful row per case.
    df = df[df.get("error").isna()] if "error" in df else df
    return df.drop_duplicates("app_id", keep="last")


def load_labels(app_ids) -> pd.DataFrame:
    # Labels live here and only here. app_id = row number in
    # Base.csv, exactly as notebook 3 loaded it.
    base = pd.read_csv("data/Base.csv",
                       usecols=["fraud_bool", "customer_age"])
    base["app_id"] = range(len(base))
    return base[base.app_id.isin(app_ids)]


def prf(blocked: pd.Series, fraud: pd.Series) -> dict:
    """Precision / recall / FPR for a boolean 'blocked' decision."""
    tp = int((blocked & (fraud == 1)).sum())
    fp = int((blocked & (fraud == 0)).sum())
    fn = int((~blocked & (fraud == 1)).sum())
    tn = int((~blocked & (fraud == 0)).sum())
    return {
        "blocked": tp + fp, "fraud_caught": tp, "legit_blocked": fp,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
    }


def fmt(m: dict) -> str:
    return (f"blocked {m['blocked']:3d} | fraud caught "
            f"{m['fraud_caught']:2d} | legit blocked "
            f"{m['legit_blocked']:2d} | precision {m['precision']:.2f} "
            f"| recall {m['recall']:.2f} | FPR {m['fpr']:.2f}")


def grounded(evidence) -> bool:
    """Every evidence item should cite a percentile, a similar-case
    distance, or a policy rule. Anything else is an unsupported
    claim until a human reads it."""
    if not evidence:
        return False
    cite = re.compile(r"percentile|distance|policy|signal|missing|history|0\.\d",
                      re.IGNORECASE)
    return all(cite.search(str(item)) for item in evidence)


V1 = {"n": 100, "fraud": 9, "caught": 2, "legit_blocked": 16,
      "note": "v1 agent intervene = ML-only t=0.10 identical"}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="evals/results.jsonl")
    ap.add_argument("--summary", default="evals/summary.md")
    args = ap.parse_args()
    global RESULTS, SUMMARY
    RESULTS, SUMMARY = Path(args.results), Path(args.summary)
    res = load_results()
    df = res.merge(load_labels(res.app_id), on="app_id", how="left")
    assert df.fraud_bool.notna().all(), "label join failed"
    n, n_fraud = len(df), int(df.fraud_bool.sum())
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out(f"# Eval summary — {n} band cases, {n_fraud} fraud "
        f"({n_fraud / n:.1%}), model(s): "
        f"{', '.join(sorted(df.model.unique()))}")
    out()
    out("Small-n warning: ~100 cases with ~9-10 fraud means wide "
        "confidence intervals. Report counts alongside rates, and "
        "treat small differences vs baseline as noise, not wins.")
    out()

    out("## Verdict x label (counts)")
    table = pd.crosstab(df.verdict, df.fraud_bool,
                        rownames=["verdict"],
                        colnames=["fraud_bool"])
    for v in ["approve", "verify", "reject", "abstain"]:
        if v not in table.index:
            table.loc[v] = 0
    out(table.reindex(["approve", "verify", "reject",
                       "abstain"]).to_string())
    out()

    out("## Agent as a policy (same 100 cases)")
    out("reject = block:            " +
        fmt(prf(df.verdict == "reject", df.fraud_bool)))
    out("reject+verify = intervene: " +
        fmt(prf(df.verdict.isin(["reject", "verify"]),
                df.fraud_bool)))
    n_abstain = int((df.verdict == "abstain").sum())
    out(f"abstain = human review: {n_abstain} cases "
        f"({n_abstain / n:.0%}) — cost the ML baseline doesn't have")
    out()

    out("## ML-only baseline, same 100 cases (reject if score >= t)")
    for t in ML_THRESHOLDS:
        out(f"t={t:.2f}: " + fmt(prf(df.ml_score >= t,
                                   df.fraud_bool)))
    out("Read: the agent earns its cost only if, at a similar "
        "legit-blocked count, it catches more fraud — or catches "
        "the same fraud while blocking fewer legit applicants. "
        "Verify/abstain workload counts against it.")
    out()

    decided = df[df.verdict.isin(["approve", "reject"])]
    if len(decided):
        correct = ((decided.verdict == "reject") ==
                   (decided.fraud_bool == 1)).mean()
        out(f"## Decided-case accuracy: {correct:.0%} on "
            f"{len(decided)} approve/reject verdicts "
            f"({len(decided) / n:.0%} coverage)")
    if "abstain_kind" in df:
        kinds = df[df.verdict == "abstain"].abstain_kind.value_counts()
        out("Abstain split: " +
            ", ".join(f"{k}={v}" for k, v in kinds.items()))
    out(f"Tool calls/case: mean {df.tool_calls.mean():.1f}; "
        f"latency/case: mean {df.latency_s.mean():.1f}s, "
        f"max {df.latency_s.max():.1f}s")
    out()

    df["grounded"] = df.evidence.apply(grounded)
    ungrounded = df[~df.grounded & (df.verdict != "abstain")]
    out(f"## Evidence grounding: {int(df.grounded.sum())}/{n} "
        f"verdicts fully cited; {len(ungrounded)} non-abstain "
        "verdicts flagged for manual read")
    out()

    out("## Failures to read before concluding anything")
    failures = df[((df.verdict == "approve") & (df.fraud_bool == 1)) |
                  ((df.verdict == "reject") & (df.fraud_bool == 0)) |
                  (df.get("abstain_kind") == "parse_failure")]
    if failures.empty:
        out("none in the hard-failure buckets")
    for r in failures.itertuples():
        out(f"- app_id={r.app_id} score={r.ml_score:.3f} "
            f"verdict={r.verdict} fraud={int(r.fraud_bool)}: "
            f"{r.reasoning}")
    out()

    out("## Age-group slice (fairness check, counts)")
    df["age_band"] = pd.cut(df.customer_age, [0, 30, 50, 200],
                            labels=["<30", "30-50", "50+"])
    out(pd.crosstab(df.age_band, df.verdict).to_string())
    out("Read: intervention (reject+verify) rates should not "
        "concentrate in one age band beyond its fraud share; with "
        "n=100 this is a smoke check, not a fairness proof.")

    out()
    out("## vs v1 (different cases — compare rates, not counts)")
    inter = prf(df.verdict.isin(["reject", "verify"]), df.fraud_bool)
    out(f"v1: caught {V1['caught']}/{V1['fraud']} fraud, "
        f"{V1['legit_blocked']} legit blocked ({V1['note']})")
    out(f"this run: caught {inter['fraud_caught']}/{n_fraud} fraud, "
        f"{inter['legit_blocked']} legit blocked. Improvement = "
        "more fraud caught at similar legit-blocked, on FRESH cases "
        "the v2 fixes were not tuned on. 1-2 case differences = noise.")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {SUMMARY}")

    # Trap: if you read the failures, tweak the prompt, and re-run,
    # the second run is no longer an unbiased eval of the same
    # system — it is tuned on its own test set. That is fine as
    # iteration, but report it honestly: "prompt v2 after failure
    # analysis on the same 100 cases" and ideally confirm on a
    # fresh sample (score_band.py with a different seed) before
    # claiming the improvement generalises.


if __name__ == "__main__":
    main()
