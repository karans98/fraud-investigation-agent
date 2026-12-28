"""MCP server for the fraud investigation agent.

Wraps the notebook-3 queries as read-only tools an LLM agent can call.
The server connects as `agent_ro`, the role with SELECT on `applications`
and deliberately NO grant on `labels` — so the label wall holds no matter
what the agent asks. That is enforced by Postgres grants, not by prompts.

Run (stdio transport, the host spawns this as a subprocess):
    uv pip install "mcp>=1.28,<2"   # pin: v2 renamed the FastMCP API
    uv run python src/mcp_server.py

Test without an MCP client first:
    uv run python src/mcp_server.py --smoke-test

Never print() to stdout in server mode: stdout carries the JSON-RPC
protocol stream. Log to stderr only.
"""

import os
import sys

import psycopg
from psycopg.rows import dict_row

# Read-only agent role ONLY. Never point this at the admin DSN:
# the whole point is that this process cannot read labels.
AGENT_DSN = os.environ.get(
    "FRAUD_AGENT_DSN",
    "postgresql://agent_ro:agentro_local@localhost:5544/fraud_agent",
)

# Whitelist: field names go into SQL, so they must never come from the agent.
VELOCITY_FIELDS = [
    "velocity_24h",
    "velocity_4w",
    "device_fraud_count",
    "device_distinct_emails_8w",
]


def _connect():
    return psycopg.connect(AGENT_DSN, row_factory=dict_row)


def get_application(app_id: int) -> dict:
    """Fetch one application's features (label is not reachable)."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT app_id, month, split, features FROM applications "
            "WHERE app_id = %s",
            (app_id,),
        ).fetchone()
    if row is None:
        return {"error": f"no application with app_id={app_id}"}
    return row


def velocity_device_evidence(app_id: int) -> dict:
    """Velocity/device fields as train-cohort percentiles.

    BAF has no raw device/email IDs, so there is no entity to look up.
    A raw value ("velocity_24h = 812") means nothing to an LLM; a
    percentile ("more extreme than 99% of train applications") is
    evidence the agent can cite honestly.
    """
    # Mid-rank percentile, sentinel-aware:
    # - Ties get half credit. With plain "<=", a common value like
    #   device_fraud_count = 0 could read as a high percentile just
    #   because most applications share it — the agent would cite
    #   "extreme" evidence that is actually the norm.
    # - -1 is BAF's missing sentinel (e.g. device_distinct_emails_8w),
    #   not a real low value, so missing rows leave the cohort.
    pct_exprs = ", ".join(
        f"""(SELECT avg(CASE WHEN (features->>'{f}')::float
                              < (a.features->>'{f}')::float THEN 1.0
                             WHEN (features->>'{f}')::float
                              = (a.features->>'{f}')::float THEN 0.5
                             ELSE 0.0 END)
             FROM applications
             WHERE split = 'train'
               AND (features->>'{f}')::float <> -1) AS {f}_pct"""
        for f in VELOCITY_FIELDS
    )
    raw_exprs = ", ".join(f"(a.features->>'{f}')::float AS {f}"
                          for f in VELOCITY_FIELDS)
    with _connect() as conn:
        row = conn.execute(
            f"SELECT {raw_exprs}, {pct_exprs} "
            "FROM applications a WHERE a.app_id = %s",
            (app_id,),
        ).fetchone()
    if row is None:
        return {"error": f"no application with app_id={app_id}"}
    return {
        f: (
            {"value": None, "missing": True, "train_percentile": None}
            if row[f] == -1  # BAF missing sentinel, keep it explicit
            else {"value": row[f],
                  "train_percentile": round(row[f + "_pct"], 4)}
        )
        for f in VELOCITY_FIELDS
    }


HISTORY_FIELDS = [
    "prev_address_months_count",
    "bank_months_count",
    "current_address_months_count",
    "credit_risk_score",
]

# Train-cohort fraud rates by missingness, from EDA (notebook 1).
# DESIGN CHOICE: these are aggregate train statistics, like the
# percentiles — not this case's label, so no label leakage. But
# they hand the agent a pre-computed risk direction, which risks
# double-counting: the ML score already used these fields (sentinel
# kept explicit), so the agent may just re-derive the score.
# Alternative: return missing flags only and let policy text carry
# the direction. We return rates WITH cohort sizes so the agent
# can weigh strength (credit_risk_score missing: 488 rows, 0 fraud
# in full data — too few to call safe) and cite them.
HISTORY_CONTEXT = {
    "prev_address_months_count": {"missing_share": 0.71,
        "fraud_missing": 0.0142, "fraud_present": 0.0031},
    "bank_months_count": {"fraud_missing": 0.0163,
        "fraud_present": 0.0092},
    "current_address_months_count": {"fraud_missing": 0.0033,
        "fraud_present": 0.0111},
    "credit_risk_score": {"fraud_missing": None,
        "note": "only 488 missing rows, 0 fraud — too few to rule on"},
}


def history_evidence(app_id: int) -> dict:
    """Missing-history (sentinel -1) evidence for one application.

    Returns per-field missing flag plus train-cohort fraud-rate
    context. Missingness was the strongest EDA signal family
    (prev_address missing: 1.42% fraud vs 0.31% present) and v1's
    tools could not see it at all.
    """
    exprs = ", ".join(f"(features->>'{f}')::float AS {f}"
                      for f in HISTORY_FIELDS)
    with _connect() as conn:
        row = conn.execute(
            f"SELECT {exprs} FROM applications WHERE app_id = %s",
            (app_id,)).fetchone()
    if row is None:
        return {"error": f"no application with app_id={app_id}"}
    return {f: {"missing": row[f] == -1,
                "value": None if row[f] == -1 else row[f],
                "train_context": HISTORY_CONTEXT[f]}
            for f in HISTORY_FIELDS}


def similar_cases(app_id: int, k: int = 5) -> list:
    """Nearest past applications by scaled numeric profile.

    Train split ONLY: retrieving val/test neighbours would leak the
    future into a verdict. Labels are unreachable, so this returns
    profile similarity, not outcomes — the agent cites resemblance,
    never "similar cases were fraud".
    """
    k = max(1, min(k, 20))  # row limit: tools stay bounded
    with _connect() as conn:
        # Without this, a bad app_id makes every distance NULL and the
        # query returns arbitrary train rows instead of an error.
        exists = conn.execute(
            "SELECT 1 FROM applications WHERE app_id = %s", (app_id,)
        ).fetchone()
        if exists is None:
            return [{"error": f"no application with app_id={app_id}"}]
        rows = conn.execute(
            """SELECT a.app_id, a.month,
                      a.embedding <=> (SELECT embedding FROM applications
                                       WHERE app_id = %s) AS distance
               FROM applications a
               WHERE a.split = 'train' AND a.app_id <> %s
               ORDER BY distance LIMIT %s""",
            (app_id, app_id, k),
        ).fetchall()
    return [{**r, "distance": round(r["distance"], 4)} for r in rows]


def label_wall_check() -> str:
    """Prove the server process cannot read labels. Used in smoke test."""
    with _connect() as conn:
        try:
            conn.execute("SELECT count(*) FROM labels").fetchone()
            return "FAIL: agent_ro can read labels"
        except psycopg.errors.InsufficientPrivilege:
            return "OK: labels unreachable for agent_ro"


def _smoke_test() -> None:
    print(get_application(42)["app_id"], get_application(42)["split"])
    print(velocity_device_evidence(42))
    print(history_evidence(42))
    print(similar_cases(42))
    print(label_wall_check())


def main() -> None:
    if "--smoke-test" in sys.argv:
        _smoke_test()
        return
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("fraud-investigation")
    # Docstrings become the tool descriptions the model sees.
    mcp.tool()(get_application)
    mcp.tool()(velocity_device_evidence)
    mcp.tool()(history_evidence)
    mcp.tool()(similar_cases)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
