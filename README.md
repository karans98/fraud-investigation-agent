# fraud-investigation-agent

**Does an LLM agent improve fraud decisions?** ML scores every application. An LLM agent investigates only the ambiguous ones gathering evidence via MCP tools, citing it, and recommending approve / reject / verify / abstain. Evals measure whether that second layer beats ML-only thresholding on the same cases.

Short answer from the first eval run: **not yet.** On 100 ambiguous-band cases the agent matched, but did not beat, the ML-only baseline at equal cost. Details below — the machinery works; the tool evidence turned out to be largely neutral inside the band.

## Architecture

```
1M applications (BAF)
        │
        ▼
LightGBM scorer ── score < 0.02 ──► auto-approve (outside band)
        │          score > 0.50 ──► auto-reject/verify (outside band)
        ▼
Ambiguous band (0.02–0.50, ~9% of applications)
        │
        ▼
LangGraph agent ── MCP tools (read-only, label-walled) ──► Postgres + pgvector
        │            get_application
        │            velocity_device_evidence (train-cohort percentiles)
        │            similar_cases (train split only)
        │            policy_lookup
        ▼
Structured verdict: approve / reject / verify / abstain + cited evidence
        │
        ▼
Deterministic policy guardrail enforces the approve boundary
```

Design principle: **the classifier decides what's suspicious; the agent decides what to do about it — and the evals check whether that second layer earns its cost.**

## Data

[Bank Account Fraud dataset (BAF), NeurIPS 2022](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) — 1,000,000 synthetic account-opening applications, 1.1% fraud. Features are interpretable (velocity, device, housing, income, credit risk score, session behaviour), which matters because the agent has to reason over evidence and cite it; anonymised feature columns would invite hallucinated explanations.

Chronological split by month — never shuffled, because fraud rate drifts over time (dips to 0.87% in month 2, rises to 1.47% by month 7) and a random split would leak the future into training:

| Split | Months | Rows |
|---|---|---|
| Train | 0–4 | 675,666 |
| Val | 5 | 119,323 |
| Test | 6–7 | 205,011 |

Missing values are encoded as `-1` sentinels, and missingness itself is signal: `prev_address_months_count` is missing for 71% of applications, with fraud at 1.42% when missing vs 0.31% when present. Sentinels are converted to NaN so LightGBM learns a default direction — missingness stays explicit rather than being imputed away.

## ML baseline

LightGBM, thresholds chosen on val, measured on test:

- **Test PR-AUC 0.180** (random ≈ 0.011), ROC-AUC 0.890. PR-AUC is the headline metric under 1.1% prevalence; ROC-AUC flatters.
- At a 1% false-positive budget: **28.5% recall, 23.2% precision**. ML alone either misses most fraud or floods reviewers — that gap is the reason for the agent layer.
- Calibration is under-confident (actual fraud above predicted, especially in the top decile), consistent with training on lower-fraud months and testing on higher-fraud months. Scores are treated as ranking, not literal probabilities.

**Ambiguous band: score 0.02–0.50.** On test this is 8.96% of applications at 9.4% fraud density, capturing 59.9% of all fraud. Small enough for an agent to investigate, dense enough for the question to be testable.

## Data layer and label wall

Postgres + pgvector (Docker). Applications and labels live in separate tables; the agent connects only as a read-only `agent_ro` role that **cannot read the labels table — enforced by database grants, not by prompts**. The agent physically cannot peek at the answer.

`similar_cases` searches 16-feature z-scored profile vectors (scaler fit on train only, missing values at the centre) and is restricted to the train split, so it never retrieves future cases. BAF has no raw device/email IDs, so velocity/device evidence comes from aggregated features expressed as **train-cohort percentiles** — a raw velocity number means nothing to an LLM, but "99.2nd percentile vs train" is citable evidence. Percentiles are mid-rank and sentinel-aware, so common values (e.g. `device_fraud_count = 0`) and missing values can't masquerade as extreme evidence.

## Agent

Explicit LangGraph state graph (investigate → tools loop → structured verdict), max 6 tool calls enforced in routing. Tools are served by an MCP server (`src/mcp_server.py`) running as a subprocess under `agent_ro`, so the label wall holds end to end.

- **Structured verdict** (approve / reject / verify / abstain) with cited evidence, so evals can score it mechanically.
- **Policy** (`policy_lookup`, keyword match over policy text — v1; RAG over policy docs is a planned upgrade): percentiles ≥0.99 are strong signals; reject needs two independent strong signals; one strong signal → verify.
- **Deterministic guardrail:** the LLM investigates and cites; code enforces the approve boundary. Approve only if ML score < 0.10 with no strong signal in cited evidence; a score ≥0.10 approve is overridden to verify — the score uses 29 features, the tools show only a few, so neutral tool evidence doesn't erase a high score. Overrides are appended to the reasoning, so they're auditable in the results.
- **Abstention is a real verdict.** If the model skips its evidence tools, the graph abstains deterministically (no evidence, no verdict). A structured-output parse failure also abstains, but labelled distinctly so evals don't conflate formatting failure with judgement.
- **Model:** Gemini `gemini-3.5-flash-lite` via `GOOGLE_API_KEY` (environment only, never committed), with local Ollama `llama3.1` as fallback. Note the lite model ignores temperature, so verdicts are non-deterministic across runs — the model name is recorded per eval row.
- A percentile-direction error found in demo runs (low velocity percentile read as a risk signal) was fixed in the system prompt before the eval run; percentile direction is now stated explicitly.

## Evals — first run

100 test-split band cases (9 fraud, 9.0%), sampled across the score range, labels joined only after the run. Full output in `evals/summary.md`, per-case verdicts in `evals/results.jsonl`.

| Verdict | Legit | Fraud |
|---|---|---|
| Approve | 75 | 7 |
| Verify | 16 | 2 |
| Reject | 0 | 0 |
| Abstain | 0 | 0 |

Agent as a policy (reject+verify = intervene): blocked 18, **caught 2 of 9 fraud, 16 legit blocked**.
ML-only on the same 100 cases at threshold 0.10: blocked 18, **caught 2 of 9, 16 legit blocked**. Identical.
ML-only at threshold 0.05 catches 7 of 9 but blocks 33 legit applicants.

Evidence grounding: 99/100 verdicts fully cited. Mean 4.6 tool calls and 14.3s latency per case.

What the run showed:

- **The agent matched ML-only; it did not beat it at equal cost.** Verify verdicts were effectively "score ≥ 0.10" via the guardrail, and everything below approved — the agent layer reproduced the threshold it was meant to improve on.
- **Tool evidence was largely neutral within the band**, including for the 7 missed fraud cases (scores 0.033–0.093). Velocity/device percentiles don't separate fraud from legit once you're inside the band — the ML score already extracted what signal they had.
- **The LLM defaulted to verify-everything** (it wanted to verify nearly every legit case too); the deterministic guardrail, not LLM judgement, drove the final verdicts. Without the guardrail there would be no triage value; with it, low-score cases approve by code.
- Small-n caveat: 100 cases with 9 fraud means wide confidence intervals. Counts are reported alongside rates, and 1–2 case differences vs baseline are noise, not wins.

## Known flaws and next steps

- **Moderate signals forced to approve:** the guardrail only checks for strong signals (≥0.99), so cases with moderate evidence (0.95–0.99, e.g. `device_distinct_emails_8w` at the 0.9846 percentile — including one missed fraud case) were overridden to approve. Fix: moderate signal blocks the forced approve.
- **Richer tools:** the strongest EDA signals were missing-history fields (`prev_address_months_count`, `bank_months_count`), which the current tools don't surface. Adding a missing-history evidence tool is the most promising way to give the agent information the score hasn't already used up.
- **Eval hygiene:** this 100-case set becomes a validation set the moment fixes are tuned on it. Improvements get confirmed on a fresh sample from the band, not re-reported on the same cases.
- **Stronger model / determinism:** a model that respects temperature 0 would make verdicts reproducible and separate judgement quality from sampling luck.

## How to run

```bash
# 1. Data: download Base.csv from Kaggle (sgpjesus/bank-account-fraud-dataset-neurips-2022)
#    into data/ (gitignored, never committed)

# 2. Database (Postgres + pgvector)
docker compose up -d        # or an existing fraud-pg container on localhost:5544

# 3. Notebooks, in order
#    notebooks/01_eda.ipynb        — drift, sentinels, split/metric plan
#    notebooks/02_baseline.ipynb   — LightGBM baseline, band definition
#    notebooks/03_data_layer.ipynb — schema, label wall, embeddings

# 4. Sample band cases (retrains the notebook-2 recipe, writes data/band_cases.json)
uv run python src/score_band.py

# 5. Agent demo (3 cases: lowest / middle / highest band score)
export GOOGLE_API_KEY=your-key-here   # env only; omit to use local Ollama llama3.1
uv run python src/agent.py --demo

# 6. Full eval (100 cases, resumable — re-run the same command if it stops)
uv run python src/run_evals.py --limit 5   # smoke-check first
uv run python src/run_evals.py
uv run python src/evaluate.py              # writes evals/summary.md
```

## Repo structure

```
notebooks/
  01_eda.ipynb          drift, sentinel missingness, split + metric plan
  02_baseline.ipynb     LightGBM baseline, calibration, ambiguous band
  03_data_layer.ipynb   Postgres+pgvector, label wall, profile vectors
src/
  mcp_server.py         MCP tools under read-only agent_ro
  score_band.py         retrain baseline recipe, sample band cases (no labels)
  agent.py              LangGraph agent + policy guardrail
  run_evals.py          run agent over band cases, incremental results
  evaluate.py           join labels post-run, compare vs ML-only baseline
evals/
  results.jsonl         per-case verdicts, evidence, latency, model
  summary.md            eval summary vs ML-only baseline
docker-compose.yml      Postgres + pgvector
```
