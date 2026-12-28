"""Run the agent over all 100 band cases, saving results incrementally.

This is the eval *collection* step only. It never reads labels:
cases come from data/band_cases.json (app_id + ML score, written by
score_band.py), the agent investigates via the MCP server as
agent_ro, and each verdict is appended to evals/results.jsonl the
moment it finishes. Scoring against labels happens later, in
evaluate.py, on the other side of the label wall.

Resume-safe: if the run crashes or hits a rate limit, just run the
same command again — app_ids already in results.jsonl are skipped
(error rows are retried). Use --force to start over from scratch.

Rate limits: Gemini free tier is roughly 10-15 requests/minute
depending on model, and one case makes several LLM calls (tool loop
+ structured verdict). So: sequential, small delay between cases,
exponential backoff on 429. Expect ~100 cases to take roughly
20-45 minutes on the free tier and cost $0. Local Ollama is slower
per case but has no rate limit (--delay 0).

Run (from repo root, fraud-pg up, GOOGLE_API_KEY exported):
    uv run python src/run_evals.py            # all 100, resumable
    uv run python src/run_evals.py --limit 5  # smoke-check first
"""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # src/, for agent import
from agent import build_agent, investigate_one  # noqa: E402

RESULTS = Path("evals/results.jsonl")  # overridden by --results
CASES = Path("data/band_cases.json")  # overridden by --cases


def model_name() -> str:
    # Mirror agent.make_llm() so every result row names the model
    # that produced it. This matters: the Gemini lite model ignores
    # temperature (fixed sampling), so runs are not deterministic
    # and "which model" is part of the result.
    if os.environ.get("GOOGLE_API_KEY"):
        return "gemini:" + os.environ.get("GEMINI_MODEL",
                                          "gemini-3.5-flash-lite")
    return "ollama:" + os.environ.get("OLLAMA_MODEL", "llama3.1")


def abstain_kind(result: dict) -> str | None:
    """Separate parse failures from honest evidence abstains.

    Counting them together would conflate model formatting with
    judgement — the eval must report them apart.
    """
    if result.get("verdict") != "abstain":
        return None
    reasoning = result.get("reasoning", "")
    if "Parse failure" in reasoning:
        return "parse_failure"
    if "Required evidence missing" in reasoning:
        return "missing_evidence"
    return "evidence"


def load_done() -> set[int]:
    """app_ids with a successful verdict already saved."""
    done = set()
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "error" not in row:
                done.add(row["app_id"])
    return done


def append_result(row: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())  # survive a crash, not just a clean exit


async def investigate_with_retry(agent, case, max_retries=5):
    """One case, backing off on Gemini 429 / RESOURCE_EXHAUSTED."""
    delay = 20
    for attempt in range(max_retries + 1):
        try:
            return await investigate_one(agent, case["app_id"],
                                         case["score"])
        except Exception as e:
            msg = str(e)
            rate_limited = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            if not rate_limited or attempt == max_retries:
                raise
            print(f"  rate limited, waiting {delay}s "
                  f"(retry {attempt + 1}/{max_retries})", flush=True)
            await asyncio.sleep(delay)
            delay *= 2


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only run the first N unfinished cases")
    ap.add_argument("--delay", type=float, default=4.0,
                    help="seconds between cases (free-tier pacing; "
                         "use 0 for local Ollama)")
    ap.add_argument("--cases", default="data/band_cases.json")
    ap.add_argument("--results", default="evals/results.jsonl")
    ap.add_argument("--force", action="store_true",
                    help="delete existing results and start over")
    args = ap.parse_args()
    global RESULTS, CASES
    RESULTS, CASES = Path(args.results), Path(args.cases)

    if args.force and RESULTS.exists():
        RESULTS.unlink()
        print("deleted existing results (--force)")

    cases = json.load(open(CASES))
    done = load_done()
    todo = [c for c in cases if c["app_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(cases)} band cases, {len(done)} already done, "
          f"{len(todo)} to run; model={model_name()}")
    if not todo:
        print("nothing to do — evaluate with src/evaluate.py")
        return

    agent = await build_agent()
    started = time.time()
    for i, case in enumerate(todo, 1):
        t0 = time.time()
        try:
            result = await investigate_with_retry(agent, case)
            row = {**result,
                   "abstain_kind": abstain_kind(result),
                   "model": model_name(),
                   "latency_s": round(time.time() - t0, 1),
                   "timestamp": datetime.now(timezone.utc).isoformat()}
            print(f"[{i}/{len(todo)}] app_id={case['app_id']} "
                  f"score={case['score']:.3f} -> {row['verdict']}"
                  f"{' (' + row['abstain_kind'] + ')' if row['abstain_kind'] else ''} "
                  f"tools={row['tool_calls']} {row['latency_s']}s",
                  flush=True)
        except Exception as e:
            # Save the failure too: a case that errored is a result,
            # and resume will retry it because it has an error key.
            row = {"app_id": case["app_id"], "ml_score": case["score"],
                   "error": f"{type(e).__name__}: {e}",
                   "model": model_name(),
                   "latency_s": round(time.time() - t0, 1),
                   "timestamp": datetime.now(timezone.utc).isoformat()}
            print(f"[{i}/{len(todo)}] app_id={case['app_id']} "
                  f"ERROR {row['error']}", flush=True)
        append_result(row)
        if i < len(todo) and args.delay:
            await asyncio.sleep(args.delay)

    mins = (time.time() - started) / 60
    print(f"\ndone in {mins:.1f} min; results in {RESULTS}")
    print("next: uv run python src/evaluate.py")


if __name__ == "__main__":
    asyncio.run(main())
