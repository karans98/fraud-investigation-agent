# Eval summary — 100 band cases, 9 fraud (9.0%), model(s): gemini:gemini-3.5-flash-lite

Small-n warning: ~100 cases with ~9-10 fraud means wide confidence intervals. Report counts alongside rates, and treat small differences vs baseline as noise, not wins.

## Verdict x label (counts)
fraud_bool   0  1
verdict
approve     75  7
verify      16  2
reject       0  0
abstain      0  0

## Agent as a policy (same 100 cases)
reject = block:            blocked   0 | fraud caught  0 | legit blocked  0 | precision nan | recall 0.00 | FPR 0.00
reject+verify = intervene: blocked  18 | fraud caught  2 | legit blocked 16 | precision 0.11 | recall 0.22 | FPR 0.18
abstain = human review: 0 cases (0%) — cost the ML baseline doesn't have

## ML-only baseline, same 100 cases (reject if score >= t)
t=0.05: blocked  40 | fraud caught  7 | legit blocked 33 | precision 0.17 | recall 0.78 | FPR 0.36
t=0.10: blocked  18 | fraud caught  2 | legit blocked 16 | precision 0.11 | recall 0.22 | FPR 0.18
t=0.20: blocked   6 | fraud caught  1 | legit blocked  5 | precision 0.17 | recall 0.11 | FPR 0.05
Read: the agent earns its cost only if, at a similar legit-blocked count, it catches more fraud — or catches the same fraud while blocking fewer legit applicants. Verify/abstain workload counts against it.

## Decided-case accuracy: 91% on 82 approve/reject verdicts (82% coverage)
Abstain split:
Tool calls/case: mean 4.6; latency/case: mean 14.3s, max 23.9s

## Evidence grounding: 99/100 verdicts fully cited; 1 non-abstain verdicts flagged for manual read

## Failures to read before concluding anything
- app_id=936935 score=0.033 verdict=approve fraud=1: The application exhibits a moderate-to-strong risk signal with a device distinct emails percentile of 0.9846, while other indicators like velocity 4w are very low at 0.0041 and neutral percentiles are present. Since the ML score is ambiguous and tool evidence contains conflicting or moderate signals rather than two independent strong signals, policy dictates a verification step rather than approval or rejection. [Guardrail: score < 0.10 and no strong signal in cited evidence, overridden to approve.]
- app_id=927792 score=0.040 verdict=approve fraud=1: The velocity metrics show unusually low percentiles which are not risk signals, and the tool evidence remains neutral. Since the ML score sits in the ambiguous band and policy requires verification under neutral tool evidence, a verify verdict is warranted. [Guardrail: score < 0.10 and no strong signal in cited evidence, overridden to approve.]
- app_id=958233 score=0.055 verdict=approve fraud=1: The velocity in 24h shows an elevated percentile of 0.9142, while velocity over 4w is at 0.0003. Given the ambiguous ML score and neutral policy guidelines where moderate percentiles require verification, further checks are needed. [Guardrail: score < 0.10 and no strong signal in cited evidence, overridden to approve.]
- app_id=800688 score=0.051 verdict=approve fraud=1: The application exhibits low velocity percentiles and neutral device metrics, while having a high ML score in the ambiguous band. According to the policy, an ML score at or above 0.10 combined with neutral tool evidence mandates a verify decision rather than an approval. [Guardrail: score < 0.10 and no strong signal in cited evidence, overridden to approve.]
- app_id=983765 score=0.067 verdict=approve fraud=1: The velocity and device percentiles are neutral or low, providing no strong risk signals. However, because neutral tool evidence does not erase the ambiguous ML score, the policy mandates verification rather than approval. [Guardrail: score < 0.10 and no strong signal in cited evidence, overridden to approve.]
- app_id=928768 score=0.075 verdict=approve fraud=1: Velocity percentiles are exceptionally low (velocity_24h at 0.0299 and velocity_4w at 0.0082), which are not risk signals. Device fraud count is typical at 0.5000 percentile and similar cases show close resemblance with a distance of 0.0451. As neutral tool evidence is present, the policy requires verification. [Guardrail: score < 0.10 and no strong signal in cited evidence, overridden to approve.]
- app_id=858632 score=0.093 verdict=approve fraud=1: The velocity metrics show unusually low percentiles, which are not risk signals, while device fraud and distinct email percentiles are neutral around 0.50. The nearest similar case has a distance of 0.0479. Given the ambiguous ML score and neutral tool evidence, policy dictates a verdict of verify rather than approval. [Guardrail: score < 0.10 and no strong signal in cited evidence, overridden to approve.]

## Age-group slice (fairness check, counts)
verdict   approve  verify
age_band
<30            31       4
30-50          42      11
50+             9       3
Read: intervention (reject+verify) rates should not concentrate in one age band beyond its fraud share; with n=100 this is a smoke check, not a fairness proof.
