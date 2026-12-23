"""Score the test split and sample ambiguous-band cases for the agent.

Notebook 2 didn't persist scores, so this retrains the identical
recipe (same split, sentinel handling, seed, early stopping) and
writes data/band_cases.json: app_id + ML score for band cases
(0.02 <= score < 0.50). Labels are deliberately NOT written — the
agent and its demo must never see them. The eval harness later joins
labels from the database on the scoring side only.

app_id is the row number, matching notebook 3's load.

Run: uv run python src/score_band.py
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

LOW, HIGH = 0.02, 0.50
SENTINEL_COLS = ["prev_address_months_count",
                 "current_address_months_count", "credit_risk_score",
                 "bank_months_count", "session_length_in_minutes",
                 "device_distinct_emails_8w"]


def main() -> None:
    df = pd.read_csv("data/Base.csv")
    df["app_id"] = range(len(df))
    train, val, test = (df[df.month <= 4], df[df.month == 5],
                        df[df.month >= 6])
    cat_cols = df.select_dtypes("str").columns.tolist()
    feature_cols = [c for c in df.columns
                    if c not in ("fraud_bool", "month", "app_id")]

    def prep(part):
        X = part[feature_cols].copy()
        for c in SENTINEL_COLS:
            X[c] = X[c].replace(-1, np.nan)
        for c in cat_cols:
            X[c] = X[c].astype("category")
        return X

    model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05,
                               num_leaves=63, random_state=42)
    model.fit(prep(train), train.fraud_bool,
              eval_X=prep(val), eval_y=val.fraud_bool,
              eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    print("best iteration:", model.best_iteration_,
          "(notebook 2 got 155; close match = same recipe)")

    scores = model.predict_proba(prep(test))[:, 1]
    band = test.assign(score=scores)
    band = band[(band.score >= LOW) & (band.score < HIGH)]
    print(f"test band: {len(band)} cases "
          f"({len(band) / len(test):.2%} of test; notebook 2: 8.96%)")

    # Stratified by score so the demo/eval set spans the band, not
    # just its low edge. Fixed seed: the golden set must be stable.
    sample = (band.assign(decile=pd.qcut(band.score, 10,
                                         duplicates="drop"))
              .groupby("decile", observed=True)
              .apply(lambda g: g.sample(min(10, len(g)),
                                        random_state=42),
                     include_groups=False)
              .reset_index(drop=True))
    cases = [{"app_id": int(r.app_id), "score": round(float(r.score), 4)}
             for r in sample.itertuples()]
    with open("data/band_cases.json", "w") as f:
        json.dump(cases, f, indent=2)
    print(f"wrote {len(cases)} band cases to data/band_cases.json "
          "(gitignored with data/; no labels in the file)")


if __name__ == "__main__":
    main()
