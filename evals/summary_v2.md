# Eval summary — 100 band cases, 10 fraud (10.0%), model(s): gemini:gemini-3.5-flash-lite

Small-n warning: ~100 cases with ~9-10 fraud means wide confidence intervals. Report counts alongside rates, and treat small differences vs baseline as noise, not wins.

## Verdict x label (counts)
fraud_bool   0  1
verdict          
approve     75  4
verify      14  5
reject       0  0
abstain      1  1

## Agent as a policy (same 100 cases)
reject = block:            blocked   0 | fraud caught  0 | legit blocked  0 | precision nan | recall 0.00 | FPR 0.00
reject+verify = intervene: blocked  19 | fraud caught  5 | legit blocked 14 | precision 0.26 | recall 0.50 | FPR 0.16
abstain = human review: 2 cases (2%) — cost the ML baseline doesn't have

## ML-only baseline, same 100 cases (reject if score >= t)
t=0.05: blocked  40 | fraud caught 10 | legit blocked 30 | precision 0.25 | recall 1.00 | FPR 0.33
t=0.10: blocked  17 | fraud caught  6 | legit blocked 11 | precision 0.35 | recall 0.60 | FPR 0.12
t=0.20: blocked   7 | fraud caught  5 | legit blocked  2 | precision 0.71 | recall 0.50 | FPR 0.02
Read: the agent earns its cost only if, at a similar legit-blocked count, it catches more fraud — or catches the same fraud while blocking fewer legit applicants. Verify/abstain workload counts against it.

## Decided-case accuracy: 95% on 79 approve/reject verdicts (79% coverage)
Abstain split: evidence=1, parse_failure=1
Tool calls/case: mean 5.0; latency/case: mean 23.9s, max 1156.4s

## Evidence grounding: 99/100 verdicts fully cited; 0 non-abstain verdicts flagged for manual read

## Failures to read before concluding anything
- app_id=988078 score=0.092 verdict=approve fraud=1: The application exhibits elevated velocity metrics above the 0.80 train percentile range, while similar cases show close proximity within 0.0596 distance. Since neutral or moderate tool evidence accompanies an ambiguous ML score, policy dictates step-up verification rather than approval. [Guardrail: score < 0.10 and no strong/moderate signal in cited evidence, overridden to approve.]
- app_id=837964 score=0.060 verdict=approve fraud=1: The tool evidence shows typical or low velocity percentiles without strong risk signals. Given the ambiguous ML score and neutral tool evidence, policy dictates a verification step rather than approval or rejection. [Guardrail: score < 0.10 and no strong/moderate signal in cited evidence, overridden to approve.]
- app_id=940360 score=0.070 verdict=approve fraud=1: The application exhibits a moderate-to-high velocity_4w percentile of 0.8063 alongside an unusually low velocity_24h percentile of 0.0000. Similar cases show close neighbors with a distance of 0.0567. Since the tool evidence is mixed and neutral without multiple strong signals, policy rules dictate a verification step-up rather than approval or rejection. [Guardrail: score < 0.10 and no strong/moderate signal in cited evidence, overridden to approve.]
- app_id=987472 score=0.179 verdict=abstain fraud=0: Structured verdict failed to parse (ReadError); abstaining. Parse failure, not thin evidence.
- app_id=877580 score=0.057 verdict=approve fraud=1: The velocity metrics show unusually low percentiles near 0.0011 and 0.0172, while device metrics and history remain typical without any strong fraud signals. Because the evidence is neutral and does not present strong risk indicators or clear conflicts, policy dictates a verification step rather than approval or rejection. [Guardrail: score < 0.10 and no strong/moderate signal in cited evidence, overridden to approve.]

## Age-group slice (fairness check, counts)
verdict   abstain  approve  verify
age_band                          
<30             1       22       9
30-50           1       46       9
50+             0       11       1
Read: intervention (reject+verify) rates should not concentrate in one age band beyond its fraud share; with n=100 this is a smoke check, not a fairness proof.

## vs v1 (different cases — compare rates, not counts)
v1: caught 2/9 fraud, 16 legit blocked (v1 agent intervene = ML-only t=0.10 identical)
this run: caught 5/10 fraud, 14 legit blocked. Improvement = more fraud caught at similar legit-blocked, on FRESH cases the v2 fixes were not tuned on. 1-2 case differences = noise.
